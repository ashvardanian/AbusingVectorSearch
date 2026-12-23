"""Find Hacker News posts sharing the most BERT tokens with a query, without running BERT.

Every post shrinks to a MinHash signature: 128 hash functions each keep the smallest hash among the post's tokens.
Two posts agree in a slot with a probability equal to the Jaccard similarity of their token sets.
USearch knows nothing about MinHash, so Numba compiles that comparison into a metric the index calls natively.

Expects `posts.csv` with `id` and `text` columns.

File: text-quotes/tokens.py
Author: Ash Vardanian
Date: May 8, 2023
"""

from contextlib import suppress

import numpy as np
import pandas as pd
from numba import carray, cfunc, types
from numpy.typing import NDArray
from tqdm import tqdm
from transformers import BertTokenizer
from usearch.compiled import MetricKind, MetricSignature
from usearch.index import CompiledMetric, Index


SLOTS = 128
SIGNATURE_BITS = SLOTS * 32

random = np.random.default_rng(seed=42)
multipliers = random.integers(2**64, size=SLOTS, dtype=np.uint64) | np.uint64(1)
offsets = random.integers(2**64, size=SLOTS, dtype=np.uint64)


def minhash(tokens: list[int]) -> NDArray[np.uint8]:
    """Keep the smallest hash of any token under each of the hash functions."""
    hashes = np.array(tokens, dtype=np.uint64)[:, None] * multipliers + offsets
    return (hashes >> np.uint64(32)).astype(np.uint32).min(axis=0).view(np.uint8)


@cfunc(types.float32(types.CPointer(types.uint32), types.CPointer(types.uint32)))
def minhash_distance(first_pointer, second_pointer):  # noqa: ANN001, ANN201
    """Estimate the Jaccard distance as the share of slots that disagree."""
    first, second = carray(first_pointer, SLOTS), carray(second_pointer, SLOTS)
    disagreements = 0
    for slot in range(SLOTS):
        disagreements += first[slot] != second[slot]
    return disagreements / SLOTS


def main() -> None:
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    def tokenize(text: str) -> list[int]:
        return tokenizer.encode(text, truncation=True, add_special_tokens=False)

    posts = pd.read_csv("posts.csv", usecols=["text", "id"], dtype={"text": "str", "id": "int"}, nrows=100_000)
    posts["tokens"] = [tokenize(text) for text in tqdm(posts["text"].fillna(""), desc="Tokenizing")]
    posts = posts[posts["tokens"].str.len() > 0]

    metric = CompiledMetric(
        pointer=minhash_distance.address,  # pyright: ignore[reportArgumentType]
        kind=MetricKind.Tanimoto,
        signature=MetricSignature.ArrayArray,
    )
    index = Index(ndim=SIGNATURE_BITS, metric=metric, dtype="b1")
    index.add(posts.index.to_numpy(), np.stack([minhash(tokens) for tokens in posts["tokens"]]))
    print(f"Indexed {len(index)} posts, {SIGNATURE_BITS // 8} bytes each")

    while True:
        tokens = tokenize(input("Please enter a search query: "))
        if not tokens:
            continue
        for match in index.search(minhash(tokens), 3):
            post = posts.loc[match.key]
            print(f"- {1 - match.distance:.0%} overlap: {post['text'].replace('\n', ' ')}")
            print(f"  https://news.ycombinator.com/item?id={post['id']}")


if __name__ == "__main__":
    with suppress(EOFError, KeyboardInterrupt):
        main()
