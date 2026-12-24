"""Find the Hacker News comment you half remember, without running a neural network.

Pick what the texts are compared by, to weigh plain substrings against a trained vocabulary:

- `uv run quotes.py --pieces windows` ranks posts by the share of the quote's 5- and 8-byte windows they lack.
- `uv run quotes.py --pieces tokens` ranks them by the Jaccard distance between their sets of BERT tokens.

The first is asymmetric, so a long post isn't punished for all the words you didn't quote.
Each library does one step:

- PyArrow keeps all posts in one contiguous buffer, whose strings USearch reads without decoding them.
- USearch folds the case, stores the texts, and walks a graph over them, comparing windows or packed bits.
- StringZilla finds every window of the quote in a post in one pass, and Rich colors them to show what matched.

Pick what to do with them:

- `uv run quotes.py --task ask` answers your queries.
- `uv run quotes.py --task score` damages 1,000 known quotes and counts how often their source ranks first.

`--device gpu` searches on an Apple GPU, for which USearch has to be built with its Metal kernels:

    uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all quotes.py --device gpu

USearch can't scan tokens on Apple GPUs yet, so `--pieces tokens --task score` needs the CPU.

Expects `posts.csv` with `id` and `text` columns, like the start of the Apache-licensed dump at
https://huggingface.co/datasets/fast-flash/fast-flash-hackernews-posts

File: text-quotes/quotes.py
Author: Ash Vardanian
Date: May 8, 2023
"""

import html
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Callable
from contextlib import suppress
from functools import partial
from typing import Literal, get_args

import numpy as np
import pandas as pd
import pyarrow as pa
import stringzilla as sz
from numpy.typing import NDArray
from rich.console import Console
from rich.text import Text
from tokenizers import Tokenizer
from usearch import DenseIndex, DenseMetric, Executor, Matches, Scalar, SequenceIndex, SequenceMetric, Traversal
from usearch.keys import keys_to_integers


type Search = Callable[[pa.Array, int, Traversal], Matches]
"""Finds the closest posts for every quote, given how many to return and how to reach them."""

Device = Literal["cpu", "gpu"]
"""Processors that can store and search the posts."""

WINDOW = 5
"""Length of the shortest substrings compared, so shorter texts cannot match anything."""

TOKEN_BITS = 2048
"""Bits per post that its tokens are folded into, close to the memory its text takes."""

CANDIDATES = 1024
"""Posts a graph walk keeps in sight, many as damaged quotes have no close neighbors to guide it."""

SCORED_QUOTES = 1000
"""Number of posts misquoted per kind of damage."""


def index_windows(texts: pa.Array, device: Device, executor: Executor) -> Search:
    """Store the texts themselves, compared by the share of the query's windows they lack."""
    make_index = {"cpu": SequenceIndex.init_ram, "gpu": SequenceIndex.init_vram}[device]
    engine = make_index(SequenceMetric.UTF8_CONTAINMENT).on(executor)
    engine.insert(np.arange(len(texts)), texts, expansion_factor=CANDIDATES)
    return lambda quotes, wanted, traversal: engine.search(
        quotes, wanted, expansion_factor=CANDIDATES, traversal=traversal
    )


def index_tokens(texts: pa.Array, device: Device, executor: Executor) -> Search:
    """Store which BERT tokens every text has as packed bits, compared by their Jaccard distance."""
    tokenizer = Tokenizer.from_pretrained("bert-base-uncased")
    tokenizer.enable_truncation(max_length=512)

    def pack_tokens(texts: pa.Array) -> NDArray[np.uint8]:
        encodings = tokenizer.encode_batch_fast(texts.to_pylist(), add_special_tokens=False)
        packed = np.empty((len(texts), TOKEN_BITS // 8), dtype=np.uint8)
        for row, encoding in zip(packed, encodings, strict=True):
            bits = np.zeros(TOKEN_BITS, dtype=np.bool_)
            bits[np.array(encoding.ids, dtype=np.uint16) % TOKEN_BITS] = True
            row[:] = np.packbits(bits)
        return packed

    make_index = {"cpu": DenseIndex.init_ram, "gpu": DenseIndex.init_vram}[device]
    engine = make_index(TOKEN_BITS, DenseMetric.JACCARD, Scalar.U1X8).on(executor)
    engine.insert(np.arange(len(texts)), pack_tokens(texts), expansion_factor=CANDIDATES, dtype=Scalar.U1X8)
    return lambda quotes, wanted, traversal: engine.search(
        pack_tokens(quotes), wanted, expansion_factor=CANDIDATES, traversal=traversal, dtype=Scalar.U1X8
    )


Pieces = Literal["windows", "tokens"]
"""Ways to compare texts by the pieces they share."""

INDEXERS: dict[Pieces, Callable[..., Search]] = {"windows": index_windows, "tokens": index_tokens}
"""Function that indexes the texts for each kind of pieces."""


def replace_words(words: list[str], posts: list[str], random: np.random.Generator, share: float) -> list[str]:
    """Swap a share of the words for the first words of other posts."""
    for position in random.choice(len(words), int(len(words) * share), replace=False):
        words[position] = posts[random.integers(len(posts))].split()[0]
    return words


def misspell_words(words: list[str], _posts: list[str], random: np.random.Generator, share: float) -> list[str]:
    """Swap two neighboring letters in a share of the words, sparing the shortest."""
    for position in random.choice(len(words), int(len(words) * share), replace=False):
        word = words[position]
        if len(word) <= 3:
            continue
        swap = random.integers(1, len(word) - 1)
        words[position] = word[: swap - 1] + word[swap] + word[swap - 1] + word[swap + 1 :]
    return words


def keep_excerpt(words: list[str], _posts: list[str], random: np.random.Generator, length: int) -> list[str]:
    """Keep only a few consecutive words."""
    start = random.integers(len(words) - length + 1)
    return words[start : start + length]


DAMAGES = {
    "30% of the words replaced": partial(replace_words, share=0.3),
    "60% of the words replaced": partial(replace_words, share=0.6),
    "Half of the words misspelled": partial(misspell_words, share=0.5),
    "Only 6 words quoted": partial(keep_excerpt, length=6),
}
"""Ways to misremember a quote."""


def score(search: Search, posts: pd.DataFrame) -> None:
    """Count how often a walk and an exact scan rank the source of a damaged quote first."""
    texts = posts["text"].to_list()
    random = np.random.default_rng(seed=3)
    quotable = [row for row, text in enumerate(texts) if 80 < len(text) < 300 and text.count(" ") > 12]
    sources = random.choice(quotable, SCORED_QUOTES, replace=False)

    print(f"{'Source ranked first':30} {'Walk':>6} {'Scan':>6}")
    for name, damage in DAMAGES.items():
        quotes = pa.array([" ".join(damage(texts[source].split(), texts, random)) for source in sources])
        walked = keys_to_integers(search(quotes, 1, Traversal.WALK).keys)[:, 0]
        scanned = keys_to_integers(search(quotes, 1, Traversal.SCAN).keys)[:, 0]
        print(f"{name:30} {np.mean(walked == sources):6.1%} {np.mean(scanned == sources):6.1%}")


def highlight(post: str, quote: str) -> Text:
    """Color the parts of the post that share a window with the quote, in any case."""
    windows = sz.Strings({quote[start : start + WINDOW] for start in range(len(quote) - WINDOW + 1)})
    encoded = post.encode()
    matches = np.empty((len(encoded) * 2, 4), dtype=np.uint64)
    offsets = np.empty(2, dtype=np.uint64)
    sz.SubstringsEngine(windows, case_sensitivity="uncased").find(sz.Strings([encoded]), matches, offsets)

    # StringZilla counts bytes and Rich counts characters, which start at non-continuation bytes
    starts_character = (np.frombuffer(encoded, dtype=np.uint8) & 0xC0) != 0x80
    characters_before = np.concatenate(([0], np.cumsum(starts_character)))
    highlighted = Text(post)
    for _, _, start, length in matches[: offsets[-1]]:
        highlighted.stylize("bold green", int(characters_before[start]), int(characters_before[start + length]))
    return highlighted


def ask(search: Search, posts: pd.DataFrame) -> None:
    """Answer queries with the closest posts, showing which parts of them match."""
    console = Console(highlight=False)
    while True:
        quote = input("Please enter a search query: ")
        if len(quote) < WINDOW:
            continue
        # Hacker News stores its posts as escaped HTML
        for key, distance in search(pa.array([html.escape(quote)]), 3, Traversal.WALK)[0]:
            post = posts.iloc[int(key)]
            text = html.unescape(post["text"].replace("<p>", " ").replace("\n", " "))
            console.print(f"- {1 - distance:.0%} match:", highlight(text, quote))
            console.print(f"  https://news.ycombinator.com/item?id={post['id']}")


Task = Literal["ask", "score"]
"""Things to do with searchable posts."""

TASKS: dict[Task, Callable[[Search, pd.DataFrame], None]] = {"ask": ask, "score": score}
"""Function behind each task."""


def load_posts() -> pd.DataFrame:
    """Read the posts long enough to match something."""
    posts = pd.read_csv(
        "posts.csv", usecols=["id", "text"], dtype={"id": "int64", "text": "large_string[pyarrow]"}, nrows=100_000
    )
    return posts.loc[posts["text"].str.len() > WINDOW]


def main(pieces: Pieces, task: Task, device: Device) -> None:
    """Load the posts, index them by their `pieces` on the `device`, and run the `task`."""
    posts = load_posts()
    executor = {"cpu": Executor.for_ram, "gpu": Executor.for_vram}[device]()
    search = INDEXERS[pieces](pa.array(posts["text"]), device, executor)
    print(f"Indexed {len(posts)} posts")
    TASKS[task](search, posts)


if __name__ == "__main__":
    parser = ArgumentParser(description="Find half-remembered comments", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--pieces", choices=get_args(Pieces), default="windows", help="what the texts are compared by")
    parser.add_argument("--task", choices=get_args(Task), default="ask", help="what to do with the posts")
    parser.add_argument("--device", choices=get_args(Device), default="cpu", help="where to index and search")
    with suppress(EOFError, KeyboardInterrupt):
        main(**vars(parser.parse_args()))
