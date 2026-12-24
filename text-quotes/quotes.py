"""Find the Hacker News comment you half remember, without running a neural network.

Pick what the texts are compared by, to weigh plain substrings against words and a trained vocabulary:

- `uv run quotes.py --pieces windows` ranks posts by the share of the quote's 5- and 8-byte windows they lack.
- `uv run quotes.py --pieces tokens` ranks them by the Jaccard distance between their sets of BERT tokens.
- `uv run quotes.py --pieces words` ranks them by BM25, the usual score of search servers, where rare words count more.

The first is asymmetric, so a long post isn't punished for all the words you didn't quote.
The last has no graph to walk, and scores every post on the CPU.
Each library does one step:

- PyArrow keeps all posts in one contiguous buffer, whose strings USearch reads without decoding them.
- USearch folds the case, stores the texts, and walks a graph over them, comparing windows or packed bits.
- StringZilla finds every window of the quote in a post in one pass, and Rich colors them to show what matched.
- StringZilla also scores all posts by the words of a quote, without building an index of words first.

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
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
from math import log1p
from typing import Literal, NamedTuple, get_args

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import stringzilla as sz
from numpy.typing import NDArray
from rich.console import Console
from rich.text import Text
from tokenizers import Tokenizer
from usearch import DenseIndex, DenseMetric, Executor, Matches, Scalar, SequenceIndex, SequenceMetric, Traversal
from usearch.keys import keys_to_integers


class Found(NamedTuple):
    """Rows of the closest posts and their distances, with a line per quote and the closest first."""

    rows: NDArray[np.integer]
    distances: NDArray[np.float32]


class Search(NamedTuple):
    """Finds the closest posts for every quote, given how many to return and how to reach them."""

    find: Callable[[pa.Array, int, Traversal], Found]
    traversals: tuple[Traversal, ...]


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


def read_matches(matches: Matches) -> Found:
    """Turn the keys of USearch back into rows."""
    return Found(keys_to_integers(matches.keys), np.asarray(matches.distances))


def index_windows(texts: pa.Array, device: Device, executor: Executor) -> Search:
    """Store the texts themselves, compared by the share of the query's windows they lack."""
    make_index = {"cpu": SequenceIndex.init_ram, "gpu": SequenceIndex.init_vram}[device]
    engine = make_index(SequenceMetric.UTF8_CONTAINMENT).on(executor)
    engine.insert(np.arange(len(texts)), texts, expansion_factor=CANDIDATES)

    def find(quotes: pa.Array, wanted: int, traversal: Traversal) -> Found:
        return read_matches(engine.search(quotes, wanted, expansion_factor=CANDIDATES, traversal=traversal))

    return Search(find, (Traversal.WALK, Traversal.SCAN))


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

    def find(quotes: pa.Array, wanted: int, traversal: Traversal) -> Found:
        bits = pack_tokens(quotes)
        return read_matches(
            engine.search(bits, wanted, expansion_factor=CANDIDATES, traversal=traversal, dtype=Scalar.U1X8)
        )

    return Search(find, (Traversal.WALK, Traversal.SCAN))


def index_words(texts: pa.Array, device: Device, executor: Executor) -> Search:
    """Count how often each word is used, as BM25 weighs the words of a quote by how rare they are."""
    if device == "gpu":
        raise SystemExit("Words are only scored on the CPU, so drop --device gpu")

    def fold(texts: pa.Array) -> sz.Strings:
        # Arrow puts a space before every word, and StringZilla borrows the result
        spaced = pc.replace_substring_regex(texts, pattern=r"^|\s+", replacement=" ")  # pyright: ignore
        return sz.Strings(spaced).normalize("NFKC_Casefold")

    # StringZilla does all the work, so the threads of USearch may sleep
    executor.drain()
    folded = fold(texts)
    average_length = folded.tape_nbytes / len(folded)
    uses = Counter(word for text in folded for word in text.rsplit_iter(" ", keepseparator=True, skip_empty=True))

    def rank(quote: sz.String, wanted: int) -> Found:
        # Each word keeps the space before it, so "age" doesn't match inside "page"
        words = quote.rsplit(" ", keepseparator=True, skip_empty=True)
        weights = np.array([log1p(len(folded) / (1 + uses[word])) for word in words], dtype=np.float32)
        scores = np.empty(len(folded), dtype=np.float32)
        sz.SubstringsEngine(words).bm25_scores(folded, weights, scores, average_document_length=average_length)
        closest = np.argsort(-scores)[:wanted]
        # A short post can score above the sum of the weights, but nothing beats a full match
        return Found(closest, 1 - np.minimum(scores[closest] / weights.sum(), 1))

    def find(quotes: pa.Array, wanted: int, _traversal: Traversal) -> Found:
        with ThreadPoolExecutor() as pool:
            rows, distances = zip(*pool.map(partial(rank, wanted=wanted), fold(quotes)), strict=True)
        return Found(np.stack(rows), np.stack(distances))

    return Search(find, (Traversal.SCAN,))


Pieces = Literal["windows", "tokens", "words"]
"""Ways to compare texts by the pieces they share."""

INDEXERS: dict[Pieces, Callable[..., Search]] = {
    "windows": index_windows,
    "tokens": index_tokens,
    "words": index_words,
}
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
    "All words misspelled": partial(misspell_words, share=1.0),
}
"""Ways to misremember a quote."""


def score(search: Search, posts: pd.DataFrame) -> None:
    """Count how often a walk and an exact scan rank the source of a damaged quote first."""
    texts = posts["text"].to_list()
    random = np.random.default_rng(seed=3)
    quotable = [row for row, text in enumerate(texts) if 80 < len(text) < 300 and text.count(" ") > 12]
    sources = random.choice(quotable, SCORED_QUOTES, replace=False)

    def share_found(quotes: pa.Array, traversal: Traversal) -> str:
        if traversal not in search.traversals:
            return "…"
        return f"{np.mean(search.find(quotes, 1, traversal).rows[:, 0] == sources):.1%}"

    print(f"{'Source ranked first':30} {'Walk':>6} {'Scan':>6}")
    for name, damage in DAMAGES.items():
        quotes = pa.array([" ".join(damage(texts[source].split(), texts, random)) for source in sources])
        print(f"{name:30} {share_found(quotes, Traversal.WALK):>6} {share_found(quotes, Traversal.SCAN):>6}")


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
        if len(quote.strip()) < WINDOW:
            continue
        # Hacker News stores its posts as escaped HTML
        found = search.find(pa.array([html.escape(quote)]), 3, search.traversals[0])
        for row, distance in zip(found.rows[0], found.distances[0], strict=True):
            post = posts.iloc[int(row)]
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
