"""Find Hacker News posts sharing the most tokens or substrings with a query, without running a neural network.

Pick what the MinHashes are made of, to compare a trained vocabulary with plain hashing:

- `uv run tokens.py --pieces substrings` hashes every 6-byte substring with StringZilla.
- `uv run tokens.py --pieces tokens` looks up random hashes of the tokens in the BERT vocabulary.

Both shrink a post to 128 integers, each being the smallest hash among its pieces.
Two posts agree in a slot with a probability close to the Jaccard similarity of their sets of pieces.
The rest is shared, with each library handing its memory to the next one:

- PyArrow keeps all posts in one contiguous buffer, which StringZilla views without copying and hashes on all cores.
- Numba compiles the comparison of two MinHashes into machine code, as USearch has no such metric.
- USearch views the MinHashes as packed bits and calls that metric by pointer, without entering Python.

Expects `posts.csv` with `id` and `text` columns.

File: text-quotes/tokens.py
Author: Ash Vardanian
Date: May 8, 2023
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Callable
from contextlib import suppress

import numpy as np
import pandas as pd
import pyarrow as pa
import stringzilla as sz
import stringzillas as szs
from numba import carray, cfunc, types
from numpy.typing import NDArray
from transformers import BertTokenizer
from usearch.compiled import MetricKind, MetricSignature
from usearch.index import CompiledMetric, Index


type Hasher = Callable[[pa.Array], NDArray[np.uint32]]
"""Turns texts into a matrix with one MinHash per row."""

SLOTS = 128
"""Number of 32-bit minimal hashes kept per text."""

WINDOW_BYTES = 6
"""Length of the hashed substrings, as narrower ones make unrelated texts look alike."""


@cfunc(types.float32(types.CPointer(types.uint32), types.CPointer(types.uint32)))
def minhash_distance(first_pointer, second_pointer):  # noqa: ANN001, ANN201
    """Estimate the Jaccard distance as the share of slots that disagree."""
    first, second = carray(first_pointer, SLOTS), carray(second_pointer, SLOTS)
    disagreements = 0
    for slot in range(SLOTS):
        disagreements += first[slot] != second[slot]
    return disagreements / SLOTS


def make_substrings_hasher() -> Hasher:
    """Hash all substrings of a fixed length, needing no training or vocabulary."""
    fingerprint = szs.Fingerprints(ndim=SLOTS, window_widths=np.array([WINDOW_BYTES], dtype=np.uint64))
    all_cores = szs.DeviceScope(cpu_cores=0)
    return lambda texts: fingerprint(sz.Strs(texts, view=True), device=all_cores)[0]


def make_tokens_hasher() -> Hasher:
    """Hash the tokens of BERT, giving each vocabulary entry its own random hash per slot."""
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    hashes = np.random.default_rng(seed=42).integers(2**32, size=(len(tokenizer), SLOTS), dtype=np.uint32)
    largest_hash = np.iinfo(np.uint32).max

    def hash_tokens(texts: pa.Array) -> NDArray[np.uint32]:
        batch = tokenizer(texts.to_pylist(), truncation=True, add_special_tokens=False)
        return np.stack([hashes[tokens].min(axis=0, initial=largest_hash) for tokens in batch["input_ids"]])

    return hash_tokens


HASHER_MAKERS = {"substrings": make_substrings_hasher, "tokens": make_tokens_hasher}
"""Ways to split texts into the pieces that MinHashes are made of."""


def main(pieces: str) -> None:
    """Index the posts and answer queries, comparing texts by their sets of `pieces`."""
    minhash = HASHER_MAKERS[pieces]()

    posts = pd.read_csv(
        "posts.csv", usecols=["id", "text"], dtype={"id": "int64", "text": "large_string[pyarrow]"}, nrows=100_000
    )
    posts = posts[posts["text"].str.len() >= WINDOW_BYTES]

    minhashes = minhash(pa.array(posts["text"]))

    metric = CompiledMetric(
        pointer=minhash_distance.address,  # pyright: ignore[reportArgumentType]
        kind=MetricKind.Tanimoto,
        signature=MetricSignature.ArrayArray,
    )
    # USearch 2 cannot store 32-bit integers, so the slots pass through it as packed bits
    index = Index(ndim=SLOTS * 32, metric=metric, dtype="b1")
    index.add(posts.index.to_numpy(), minhashes.view(np.uint8))
    print(f"Indexed {len(index)} posts, {minhashes[0].nbytes} bytes each")

    while True:
        query = input("Please enter a search query: ")
        if len(query) < WINDOW_BYTES:
            continue
        query_minhash = minhash(pa.array([query], type=pa.large_string()))[0]
        for match in index.search(query_minhash.view(np.uint8), 3):
            post = posts.loc[match.key]
            print(f"- {1 - match.distance:.0%} overlap: {post['text'].replace('\n', ' ')}")
            print(f"  https://news.ycombinator.com/item?id={post['id']}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Find misremembered quotes", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--pieces", choices=HASHER_MAKERS, default="substrings", help="what the MinHashes are made of")
    with suppress(EOFError, KeyboardInterrupt):
        main(**vars(parser.parse_args()))
