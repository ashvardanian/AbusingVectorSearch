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


class ClosestPosts(NamedTuple):
    """Rows of the closest posts and their distances, with a line per quote and the closest first."""

    rows: NDArray[np.integer]
    distances: NDArray[np.float32]


class PostIndex(NamedTuple):
    """Searches for the posts closest to every quote, given how many to return and how to reach them."""

    search: Callable[[pa.Array, int, Traversal], ClosestPosts]
    traversals: tuple[Traversal, ...]


Device = Literal["cpu", "gpu"]
"""Processors that can store and search the posts."""

WINDOW_CHARACTERS = 5
"""Length of the shortest substrings compared, so shorter quotes cannot match anything."""

BITS_PER_POST = 2048
"""Tokens of a post are folded into as many, close to the memory its text takes."""

GRAPH_EXPANSION = 1024
"""Posts a graph walk keeps in sight, many as damaged quotes have no close neighbors to guide it."""

QUOTES_PER_DAMAGE = 1000


def read_closest_posts(matches: Matches) -> ClosestPosts:
    """Turn the keys of USearch back into rows."""
    return ClosestPosts(keys_to_integers(matches.keys), np.asarray(matches.distances))


def index_windows(texts: pa.Array, device: Device, executor: Executor) -> PostIndex:
    """Store the texts themselves, compared by the share of the query's windows they lack."""
    make_index = {"cpu": SequenceIndex.init_ram, "gpu": SequenceIndex.init_vram}[device]
    index = make_index(SequenceMetric.UTF8_CONTAINMENT).on(executor)
    index.insert(np.arange(len(texts)), texts, expansion_factor=GRAPH_EXPANSION)

    def search(quotes: pa.Array, wanted: int, traversal: Traversal) -> ClosestPosts:
        return read_closest_posts(index.search(quotes, wanted, expansion_factor=GRAPH_EXPANSION, traversal=traversal))

    return PostIndex(search, (Traversal.WALK, Traversal.SCAN))


def index_tokens(texts: pa.Array, device: Device, executor: Executor) -> PostIndex:
    """Store which BERT tokens every text has as packed bits, compared by their Jaccard distance."""
    tokenizer = Tokenizer.from_pretrained("bert-base-uncased")
    tokenizer.enable_truncation(max_length=512)

    def pack_tokens(texts: pa.Array) -> NDArray[np.uint8]:
        encodings = tokenizer.encode_batch_fast(texts.to_pylist(), add_special_tokens=False)
        packed = np.empty((len(texts), BITS_PER_POST // 8), dtype=np.uint8)
        for row, encoding in zip(packed, encodings, strict=True):
            bits = np.zeros(BITS_PER_POST, dtype=np.bool_)
            bits[np.array(encoding.ids, dtype=np.uint16) % BITS_PER_POST] = True
            row[:] = np.packbits(bits)
        return packed

    make_index = {"cpu": DenseIndex.init_ram, "gpu": DenseIndex.init_vram}[device]
    index = make_index(BITS_PER_POST, DenseMetric.JACCARD, Scalar.U1X8).on(executor)
    index.insert(np.arange(len(texts)), pack_tokens(texts), expansion_factor=GRAPH_EXPANSION, dtype=Scalar.U1X8)

    def search(quotes: pa.Array, wanted: int, traversal: Traversal) -> ClosestPosts:
        bits = pack_tokens(quotes)
        return read_closest_posts(
            index.search(bits, wanted, expansion_factor=GRAPH_EXPANSION, traversal=traversal, dtype=Scalar.U1X8)
        )

    return PostIndex(search, (Traversal.WALK, Traversal.SCAN))


def index_words(texts: pa.Array, device: Device, executor: Executor) -> PostIndex:
    """Count how often each word is used, as BM25 weighs the words of a quote by how rare they are."""
    if device == "gpu":
        raise SystemExit("Words are only scored on the CPU, so drop --device gpu")

    def fold_case(texts: pa.Array) -> sz.Strings:
        # Arrow puts a space before every word, and StringZilla borrows the result
        spaced = pc.replace_substring_regex(texts, pattern=r"^|\s+", replacement=" ")  # pyright: ignore
        return sz.Strings(spaced).normalize("NFKC_Casefold")

    # StringZilla does all the work, so the threads of USearch may sleep
    executor.drain()
    folded = fold_case(texts)
    average_length = folded.tape_nbytes / len(folded)
    uses = Counter(word for text in folded for word in text.rsplit_iter(" ", keepseparator=True, skip_empty=True))

    def rank_posts(quote: sz.String, wanted: int) -> ClosestPosts:
        # Each word keeps the space before it, so "age" doesn't match inside "page"
        words = quote.rsplit(" ", keepseparator=True, skip_empty=True)
        weights = np.array([log1p(len(folded) / (1 + uses[word])) for word in words], dtype=np.float32)
        scores = np.empty(len(folded), dtype=np.float32)
        sz.SubstringsEngine(words).bm25_scores(folded, weights, scores, average_document_length=average_length)
        closest = np.argsort(-scores)[:wanted]
        # A short post can score above the sum of the weights, but nothing beats a full match
        return ClosestPosts(closest, 1 - np.minimum(scores[closest] / weights.sum(), 1))

    def search(quotes: pa.Array, wanted: int, _traversal: Traversal) -> ClosestPosts:
        with ThreadPoolExecutor() as pool:
            rows, distances = zip(*pool.map(partial(rank_posts, wanted=wanted), fold_case(quotes)), strict=True)
        return ClosestPosts(np.stack(rows), np.stack(distances))

    return PostIndex(search, (Traversal.SCAN,))


Pieces = Literal["windows", "tokens", "words"]
"""Ways to compare texts by the pieces they share."""

INDEXERS_BY_PIECES: dict[Pieces, Callable[..., PostIndex]] = {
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


DAMAGES_BY_NAME = {
    "30% of the words replaced": partial(replace_words, share=0.3),
    "60% of the words replaced": partial(replace_words, share=0.6),
    "Half of the words misspelled": partial(misspell_words, share=0.5),
    "Only 6 words quoted": partial(keep_excerpt, length=6),
    "All words misspelled": partial(misspell_words, share=1.0),
}
"""Ways to misremember a quote."""


def print_recognition_rates(index: PostIndex, posts: pd.DataFrame) -> None:
    """Count how often a walk and an exact scan rank the source of a damaged quote first."""
    texts = posts["text"].to_list()
    random = np.random.default_rng(seed=3)
    quotable = [row for row, text in enumerate(texts) if 80 < len(text) < 300 and text.count(" ") > 12]
    sources = random.choice(quotable, QUOTES_PER_DAMAGE, replace=False)

    def share_found(quotes: pa.Array, traversal: Traversal) -> str:
        if traversal not in index.traversals:
            return "…"
        return f"{np.mean(index.search(quotes, 1, traversal).rows[:, 0] == sources):.1%}"

    print(f"{'Source ranked first':30} {'Walk':>6} {'Scan':>6}")
    for name, damage in DAMAGES_BY_NAME.items():
        quotes = pa.array([" ".join(damage(texts[source].split(), texts, random)) for source in sources])
        print(f"{name:30} {share_found(quotes, Traversal.WALK):>6} {share_found(quotes, Traversal.SCAN):>6}")


def highlight_shared_windows(post: str, quote: str) -> Text:
    """Color the parts of the post that share a window with the quote, in any case."""
    starts = range(len(quote) - WINDOW_CHARACTERS + 1)
    windows = sz.Strings({quote[start : start + WINDOW_CHARACTERS] for start in starts})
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


def answer_quotes(index: PostIndex, posts: pd.DataFrame) -> None:
    """Answer queries with the closest posts, showing which parts of them match."""
    console = Console(highlight=False)
    while True:
        quote = input("Please enter a search query: ")
        if len(quote.strip()) < WINDOW_CHARACTERS:
            continue
        # Hacker News stores its posts as escaped HTML
        found = index.search(pa.array([html.escape(quote)]), 3, index.traversals[0])
        for row, distance in zip(found.rows[0], found.distances[0], strict=True):
            post = posts.iloc[int(row)]
            text = html.unescape(post["text"].replace("<p>", " ").replace("\n", " "))
            console.print(f"- {1 - distance:.0%} match:", highlight_shared_windows(text, quote))
            console.print(f"  https://news.ycombinator.com/item?id={post['id']}")


Task = Literal["ask", "score"]
"""Things to do with searchable posts."""

TASKS_BY_NAME: dict[Task, Callable[[PostIndex, pd.DataFrame], None]] = {
    "ask": answer_quotes,
    "score": print_recognition_rates,
}
"""Function behind each task."""


def load_posts() -> pd.DataFrame:
    """Read the posts long enough to match something."""
    posts = pd.read_csv(
        "posts.csv", usecols=["id", "text"], dtype={"id": "int64", "text": "large_string[pyarrow]"}, nrows=100_000
    )
    return posts.loc[posts["text"].str.len() > WINDOW_CHARACTERS]


def main(pieces: Pieces, task: Task, device: Device) -> None:
    """Load the posts, index them by their `pieces` on the `device`, and run the `task`."""
    posts = load_posts()
    executor = {"cpu": Executor.for_ram, "gpu": Executor.for_vram}[device]()
    index = INDEXERS_BY_PIECES[pieces](pa.array(posts["text"]), device, executor)
    print(f"Indexed {len(posts)} posts")
    TASKS_BY_NAME[task](index, posts)


if __name__ == "__main__":
    parser = ArgumentParser(description="Find half-remembered comments", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--pieces", choices=get_args(Pieces), default="windows", help="what the texts are compared by")
    parser.add_argument("--task", choices=get_args(Task), default="ask", help="what to do with the posts")
    parser.add_argument("--device", choices=get_args(Device), default="cpu", help="where to index and search")
    with suppress(EOFError, KeyboardInterrupt):
        main(**vars(parser.parse_args()))
