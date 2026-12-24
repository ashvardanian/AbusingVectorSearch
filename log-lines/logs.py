"""Group the lines of a server log that say the same thing, and report the ones unlike anything before them.

Numbers, addresses and identifiers differ in every line, so any word with a digit counts as the same word.
Each line is then compared to all lines before it: a close one lends it a group, and a distant one means it's new.
Only lines that differ from all earlier ones are remembered, so memory grows with the variety of a log.

Pick how lines are compared:

- `--method bits-graph` hashes every word to one bit, and USearch walks a graph by the Jaccard distance.
- `--method bits-scan` compares the same bits to all remembered lines with NumKong.
- `--method minhash-scan` compares MinHashes of byte windows from StringZilla, also with NumKong.
- `--method windows-graph` hands USearch the text itself, to find lines with most of the same byte windows.

Pipe a log in, or score all methods against labels:

- `uv run logs.py --skip-fields 3 < /var/log/auth.log`
- `uv run logs.py --labels ~/Data/loghub-2k`

Labels come from the structured CSV samples of LogHub, free for research: https://github.com/logpai/loghub

File: log-lines/logs.py
Author: Ash Vardanian
Date: December 23, 2026
"""

import csv
import sys
import time
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Any, Literal, NamedTuple, Protocol, get_args

import numkong as nk
import numpy as np
import stringzilla as sz
from numpy.typing import NDArray
from usearch import DenseIndex, DenseMetric, Scalar, SequenceIndex, SequenceMetric


WORD_BITS = 1024
"""Bits per line, enough for its few dozen words to rarely share one."""

SKETCH_BYTES = 512
"""MinHashes per line, one byte each, as many as USearch keeps for a text."""

WINDOWS = (5, 8)
"""Lengths of the byte windows in a MinHash, the same that USearch compares texts by."""

RAREST_LINES = 5
"""How many of the 2,000 lines of a system a template may have to count as rare."""

TUNING_SYSTEMS = {
    "BGL": 0.9625,
    "HDFS": 0.9975,
    "Hadoop": 0.9475,
    "HealthApp": 0.78,
    "Linux": 0.69,
    "Mac": 0.7865,
    "Windows": 0.997,
    "Zookeeper": 0.9665,
}
"""Systems the thresholds are picked on, with the accuracy that the authors of Drain published:
https://github.com/logpai/logparser/blob/main/logparser/Drain/README.md"""

REPORTED_SYSTEMS = {
    "Android": 0.911,
    "Apache": 1.0,
    "HPC": 0.887,
    "OpenSSH": 0.7875,
    "OpenStack": 0.7325,
    "Proxifier": 0.5265,
    "Spark": 0.92,
    "Thunderbird": 0.955,
}
"""Systems that no choice was made on, with the same published accuracy."""


class Placements(NamedTuple):
    """The group of every line, negative for a blank one, and its distance to the closest line before it."""

    groups: NDArray[np.int64]
    distances: NDArray[np.float64]


class Memory(Protocol):
    """Remembers lines with their groups, and finds the closest one."""

    def encode(self, lines: sz.Strings) -> Any:  # noqa: ANN401
        """Turn masked lines into what this memory compares."""
        ...

    def closest(self, encoded: Any) -> tuple[int, float]:  # noqa: ANN401
        """Return the group of the closest line and the distance to it, which is one if there is none."""
        ...

    def insert(self, encoded: Any, group: int) -> None:  # noqa: ANN401
        """Remember one more line."""
        ...


class Mask:
    """Regular expressions with what to write in place of their matches, all in one pass over a text."""

    def __init__(self, replacements: dict[str, str]) -> None:
        """Compile the expressions, of which earlier ones win where several match."""
        self.engine = sz.RegexEngine(sz.Strings(replacements))
        self.replacements = sz.Strings(replacements.values())

    def split_lines(self, text: str) -> sz.Strings:
        """Mask a text of many lines, none of which grows, before splitting it."""
        texts = sz.Strings([text])
        masked, ends = np.empty(texts.tape_nbytes, dtype=np.uint8), np.empty(2, dtype=np.uint64)
        self.engine.replace(texts, self.replacements, masked, ends)
        return sz.split(masked[: ends[-1]].data, "\n")


WORD = sz.RegexEngine(sz.Strings([r'[=:,;()\[\]"]|[^\s=:,;()\[\]"]+']))
"""Runs without spaces, and the punctuation around values as words of its own."""

WORD_WITH_DIGITS = r'[^\s=:,;()\[\]"]*[0-9][^\s=:,;()\[\]"]*'
"""What differs between lines that say the same thing."""

WORDS_MASK = Mask({WORD_WITH_DIGITS: "#"})
"""Leaves only what lines that say the same thing share."""


def hash_all(texts: sz.Strings) -> NDArray[np.uint64]:
    """Hash every text."""
    hashes = np.empty(len(texts), dtype=np.uint64)
    texts.hashes(out=hashes)
    return hashes


def encode_words(lines: sz.Strings) -> NDArray[np.uint8]:
    """Set one bit per distinct word of every line."""
    # No word is empty, and the pages of unused rows are never touched
    words, ends = np.empty((lines.tape_nbytes, 4), dtype=np.uint64), np.empty(len(lines) + 1, dtype=np.uint64)
    WORD.find(lines, words, ends)
    words = words[: ends[-1]]
    bits = np.zeros((len(lines), WORD_BITS), dtype=np.bool_)
    bits[words[:, 0], hash_all(lines.matched(words)) % WORD_BITS] = True
    return np.packbits(bits, axis=1, bitorder="little")


class BitsGraph:
    """Word bits in a USearch graph, which many lines of one group enter under the same key."""

    def __init__(self) -> None:
        """Start with an empty index."""
        self.index = DenseIndex.init_ram(WORD_BITS, DenseMetric.JACCARD, Scalar.U1X8)
        self.encode = encode_words

    def closest(self, encoded: NDArray[np.uint8]) -> tuple[int, float]:
        """Walk the graph towards the line."""
        (matches,) = self.index.search(encoded, 1, dtype=Scalar.U1X8)
        for group, distance in matches:
            return int(group), distance
        return 0, 1.0

    def insert(self, encoded: NDArray[np.uint8], group: int) -> None:
        """Link the line to its neighbors."""
        self.index.insert([group], encoded, dtype=Scalar.U1X8)


class WindowsGraph:
    """Texts in a USearch graph, compared by the share of the new line's windows that the old one lacks."""

    def __init__(self) -> None:
        """Start with an empty index."""
        self.index = SequenceIndex.init_ram(SequenceMetric.UTF8_CONTAINMENT)

    def encode(self, lines: sz.Strings) -> list[str]:
        """Compare the texts themselves."""
        return [str(line) for line in lines]

    def closest(self, encoded: list[str]) -> tuple[int, float]:
        """Walk the graph towards the line."""
        (matches,) = self.index.search(encoded, 1)
        for group, distance in matches:
            # Later bits only break ties, and aren't zero for a repeated text with repeated windows
            return int(group), int(distance * 2**15) / 2**15
        return 0, 1.0

    def insert(self, encoded: list[str], group: int) -> None:
        """Link the line to its neighbors."""
        self.index.insert([group], encoded)


class Scan:
    """Rows of a NumKong tensor, all compared to the new line."""

    def __init__(self, metric: Callable[..., object], largest: int, rows: nk.Tensor) -> None:
        """Start with no rows, and a metric that returns at most the largest distance."""
        self.metric, self.largest, self.rows = metric, largest, rows
        self.distances = np.empty(0)
        self.groups: list[int] = []

    def closest(self, encoded: NDArray[np.uint8]) -> tuple[int, float]:
        """Compare the line to all rows."""
        if not self.groups:
            return 0, 1.0
        distances = self.distances[: len(self.groups)]
        self.metric(encoded, self.rows, dtype=self.rows.dtype, out=distances)
        row = np.argmin(distances)
        return self.groups[row], distances[row] / self.largest

    def insert(self, encoded: NDArray[np.uint8], group: int) -> None:
        """Append one row, doubling the tensor when it runs out."""
        self.groups.append(group)
        count, (_, columns) = len(self.groups), self.rows.shape
        if count > len(self.distances):
            self.distances = np.empty(2 * count)
            self.rows.reserve(2 * count * columns)
        self.rows.resize(count, columns)
        np.asarray(self.rows)[-1] = encoded


class BitsScan(Scan):
    """Word bits compared to all others by their Jaccard distance."""

    def __init__(self) -> None:
        """Start with no rows."""
        super().__init__(nk.jaccard, 1, nk.empty((0, WORD_BITS), dtype="uint1"))
        self.encode = encode_words


class MinhashScan(Scan):
    """MinHashes compared to all others by the share of them that differ, close to the Jaccard distance."""

    def __init__(self) -> None:
        """Start with no rows."""
        super().__init__(nk.hamming, SKETCH_BYTES, nk.empty((0, SKETCH_BYTES), dtype="uint8"))
        self.engine = sz.NgramsEngine(sz.Strings([]), WINDOWS)

    def encode(self, lines: sz.Strings) -> NDArray[np.uint8]:
        """Keep the smallest hashes of the byte windows."""
        sketches = np.empty((len(lines), SKETCH_BYTES), dtype=np.uint8)
        self.engine.sketches(lines, sketches)
        return sketches


class Method(NamedTuple):
    """A kind of memory, and the threshold that groups best on the tuning systems."""

    make_memory: Callable[[], Memory]
    threshold: float


MethodName = Literal["bits-graph", "bits-scan", "minhash-scan", "windows-graph"]
"""Ways to compare a line to those before it."""

METHODS: dict[MethodName, Method] = {
    "bits-graph": Method(BitsGraph, 0.21),
    "bits-scan": Method(BitsScan, 0.21),
    "minhash-scan": Method(MinhashScan, 0.01),
    "windows-graph": Method(WindowsGraph, 0.01),
}
"""Memory and threshold behind each method."""


class Grouper:
    """Assigns lines to groups in the order they arrive."""

    def __init__(self, memory: Memory, threshold: float) -> None:
        """Start with no groups, and open one for each line further than the threshold from all before it."""
        self.memory, self.threshold, self.groups = memory, threshold, 0
        self.seen: dict[Any, int] = {sz.hash(""): -1}

    def place(self, lines: sz.Strings) -> Placements:
        """Let every masked line join the group of the closest line so far, or open a new group."""
        hashes, distances = hash_all(lines), np.zeros(len(lines))
        _, first, copies = np.unique(hashes, return_index=True, return_inverse=True)
        unseen = [line for line in np.sort(first) if hashes[line] not in self.seen]
        encoded = self.memory.encode(sz.Strings(lines[int(line)] for line in unseen))
        for row, line in enumerate(unseen):
            group, distance = self.memory.closest(encoded[row : row + 1])
            if distance > self.threshold:
                group = self.groups
                self.groups += 1
            if distance > 0:
                self.memory.insert(encoded[row : row + 1], group)
            self.seen[hashes[line]], distances[line] = group, distance
        groups = np.fromiter((self.seen[text] for text in hashes[first]), dtype=np.int64, count=len(first))
        return Placements(groups[copies], distances)


@dataclass
class Group:
    """Lines that say the same thing, shown by the first of them."""

    line: int
    text: str
    distance: float
    count: int = 0


def read_texts() -> Iterator[str]:
    """Yield the whole lines that have arrived on the standard input, so a live log is grouped while it grows."""
    rest = b""
    with open(sys.stdin.fileno(), "rb") as file:
        while chunk := file.read1():
            whole, newline, rest = (rest + chunk).rpartition(b"\n")
            if newline:
                yield whole.decode(errors="replace")
    if rest:
        yield rest.decode(errors="replace")


def group_input(grouper: Grouper, skip_fields: int, top: int) -> None:
    """Read a log from the standard input, printing new lines as they arrive and a summary at the end."""
    groups: list[Group] = []
    space = r"[^\S\n]"
    # A line without enough columns has nothing to compare
    columns = rf"(?m)^(?:{space}*(?:\S+{space}+){{{skip_fields}}}|.+)" if skip_fields else rf"(?m)^{space}+"
    mask = Mask({columns: "", rf"(?m){space}+$": "", WORD_WITH_DIGITS: "#"})
    lines_before = 1
    for text in read_texts():
        lines = mask.split_lines(text)
        placed = grouper.place(lines)
        for group, line, count in zip(*np.unique(placed.groups, return_index=True, return_counts=True), strict=True):
            if group < 0:
                continue
            if group == len(groups):
                *_, message = str(sz.split(text, "\n")[int(line)]).rstrip().split(maxsplit=skip_fields)
                opened = Group(lines_before + int(line), message, float(placed.distances[line]))
                groups.append(opened)
                print(f"line {opened.line} is new, {opened.distance:.0%} unlike the closest one before: {message}")
            groups[group].count += count
        sys.stdout.flush()
        lines_before += len(lines)

    print(f"\nMost frequent of {len(groups)} groups:")
    for group in sorted(groups, key=lambda group: -group.count)[:top]:
        print(f"{group.count:8}x {group.text}")
    print("\nNever repeated, strangest first:")
    lonely = [group for group in groups if group.count == 1]
    for group in sorted(lonely, key=lambda group: (-group.distance, -group.line))[:top]:
        print(f"{group.distance:8.0%} line {group.line}: {group.text}")


class Sample(NamedTuple):
    """Lines of one system without dates and hosts, and the templates they were printed from."""

    text: str
    templates: Sequence[str]


def load_samples(directory: Path, systems: Iterable[str]) -> list[Sample]:
    """Read the labeled lines of every system."""
    samples = []
    for system in systems:
        path = directory / f"{system}_2k.log_structured.csv"
        with path.open(encoding="utf-8", newline="") as file:
            records = [(record["Content"], record["EventId"]) for record in csv.DictReader(file)]
        lines, templates = zip(*records, strict=True)
        samples.append(Sample("\n".join(lines), templates))
    return samples


@dataclass
class Result:
    """How well one method grouped several samples, and how it did at reporting new lines."""

    accuracies: list[float] = field(default_factory=list)
    rare_found: int = 0
    rare_total: int = 0
    false_alarms: int = 0
    lines: int = 0
    seconds: float = 0.0


def grouping_accuracy(templates: Sequence[str], groups: NDArray[Any]) -> float:
    """Return the share of lines in groups that hold all lines of one template and no others."""
    template_sizes, group_sizes = Counter(templates), Counter(groups)
    pairs = Counter(zip(templates, groups, strict=True)).items()
    correct = sum(size for (template, group), size in pairs if size == template_sizes[template] == group_sizes[group])
    return correct / len(templates)


def count_alarms(result: Result, templates: Sequence[str], groups: NDArray[Any]) -> None:
    """Compare the lines reported as new to the first lines of the templates."""
    sizes, seen, opened = Counter(templates), set(), set()
    for template, group in zip(templates, groups, strict=True):
        is_new = group not in opened
        if template in seen:
            result.false_alarms += is_new
        elif sizes[template] <= RAREST_LINES:
            result.rare_total += 1
            result.rare_found += is_new
        seen.add(template)
        opened.add(group)


def group_equal(mask: Mask, text: str) -> NDArray[np.uint64]:
    """Group only the lines that are equal once masked, as a baseline."""
    return hash_all(mask.split_lines(text))


def group_sample(make_memory: Callable[[], Memory], threshold: float, text: str) -> NDArray[np.int64]:
    """Group lines with an empty memory."""
    return Grouper(make_memory(), threshold).place(WORDS_MASK.split_lines(text)).groups


def measure(place: Callable[[str], NDArray[Any]], samples: list[Sample]) -> Result:
    """Group every sample from scratch, and score it."""
    result = Result()
    for text, templates in samples:
        start = time.perf_counter()
        groups = place(text)
        result.seconds += time.perf_counter() - start
        result.lines += len(groups)
        result.accuracies.append(grouping_accuracy(templates, groups))
        count_alarms(result, templates, groups)
    return result


def pick_threshold(make_memory: Callable[[], Memory], samples: list[Sample]) -> float:
    """Return the first of the most accurate thresholds, none of them a ratio of small counts that rounding decides."""
    thresholds = [percent / 100 for percent in range(1, 62, 5)]
    return max(
        thresholds,
        key=lambda threshold: fmean(measure(partial(group_sample, make_memory, threshold), samples).accuracies),
    )


def print_results(title: str, systems: dict[str, float], results: dict[str, Result]) -> None:
    """Print one column per method, and one row per system and per statistic."""
    print(f"\n{title:<22}" + "".join(f"{name:>15}" for name in results) + f"{'Drain':>15}")
    for row, (system, published) in enumerate(systems.items()):
        cells = [*(result.accuracies[row] for result in results.values()), published]
        print(f"{system:<22}" + "".join(f"{cell:>15.1%}" for cell in cells))
    means = [*(fmean(result.accuracies) for result in results.values()), fmean(systems.values())]
    print(f"{'Mean':<22}" + "".join(f"{mean:>15.1%}" for mean in means))

    counts = [f"{result.rare_found}/{result.rare_total}" for result in results.values()]
    print(f"{'Rare templates caught':<22}" + "".join(f"{count:>15}" for count in counts))
    rates = [1000 * result.false_alarms / result.lines for result in results.values()]
    print(f"{'False alarms per 1000':<22}" + "".join(f"{rate:>15.1f}" for rate in rates))
    speeds = [result.lines / result.seconds for result in results.values()]
    print(f"{'Lines per second':<22}" + "".join(f"{speed:>15,.0f}" for speed in speeds))


def score(directory: Path) -> None:
    """Pick a threshold per method on some systems, and compare the methods on them and on the others."""
    tuning, reported = (load_samples(directory, systems) for systems in (TUNING_SYSTEMS, REPORTED_SYSTEMS))
    placers: dict[str, Callable[[str], NDArray[Any]]] = {
        "digits-masked": partial(group_equal, Mask({r"[0-9]+": "#"})),
        "words-masked": partial(group_equal, WORDS_MASK),
    }
    for name, method in METHODS.items():
        threshold = pick_threshold(method.make_memory, tuning)
        placers[name] = partial(group_sample, method.make_memory, threshold)
        print(f"{name} groups best under the threshold {threshold:.2f}")
    for title, systems, samples in (
        ("Tuned on", TUNING_SYSTEMS, tuning),
        ("Held out", REPORTED_SYSTEMS, reported),
    ):
        print_results(title, systems, {name: measure(place, samples) for name, place in placers.items()})


def main(method: MethodName, threshold: float | None, skip_fields: int, top: int, labels: Path | None) -> None:
    """Score all methods if there are `labels`, or group the lines of the standard input."""
    if labels is not None:
        score(labels)
        return
    chosen = METHODS[method]
    grouper = Grouper(chosen.make_memory(), chosen.threshold if threshold is None else threshold)
    group_input(grouper, skip_fields, top)


if __name__ == "__main__":
    parser = ArgumentParser(description="Find the odd log line", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--method", choices=get_args(MethodName), default="bits-graph", help="how lines are compared")
    parser.add_argument("--threshold", type=float, help="largest distance within a group, instead of the method's own")
    parser.add_argument("--skip-fields", type=int, default=0, help="leading columns to ignore, like the date and host")
    parser.add_argument("--top", type=int, default=10, help="groups and lines to list at the end")
    parser.add_argument("--labels", type=Path, help="score against LogHub's structured CSV files here instead")
    with suppress(KeyboardInterrupt):
        main(**vars(parser.parse_args()))
