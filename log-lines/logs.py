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
import re
import sys
import time
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Any, Literal, NamedTuple, Protocol, get_args
from zlib import crc32

import numkong as nk
import numpy as np
import stringzilla as sz
from numpy.typing import NDArray
from usearch import DenseIndex, DenseMetric, Scalar, SequenceIndex, SequenceMetric


WORD = re.compile(rb'[=:,;()\[\]"]|[^\s=:,;()\[\]"]+')
"""Runs without spaces, and the punctuation around values as words of its own."""

WORD_WITH_DIGITS = re.compile(rb'[^\s=:,;()\[\]"]*[0-9][^\s=:,;()\[\]"]*')
"""What differs between lines that say the same thing."""

DIGITS = re.compile(rb"[0-9]+")
"""What the simplest baseline hides."""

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


class Placement(NamedTuple):
    """The group a line went to, and its distance to the closest line before it."""

    group: int
    distance: float
    is_new: bool


class Memory(Protocol):
    """Remembers lines with their groups, and finds the closest one."""

    def encode(self, line: bytes) -> Any:  # noqa: ANN401
        """Turn a line into what this memory compares."""
        ...

    def closest(self, encoded: Any) -> tuple[int, float]:  # noqa: ANN401
        """Return the group of the closest line and the distance to it, which is one if there is none."""
        ...

    def insert(self, encoded: Any, group: int) -> None:  # noqa: ANN401
        """Remember one more line."""
        ...


def encode_words(line: bytes) -> NDArray[np.uint8]:
    """Set one bit per distinct word, and the same one for all words with digits."""
    bits = np.zeros((1, WORD_BITS), dtype=np.bool_)
    words = (b"" if DIGITS.search(word) else word for word in WORD.findall(line))
    bits[0, [crc32(word) % WORD_BITS for word in words]] = True
    return np.packbits(bits, axis=1, bitorder="little")


class BitsGraph:
    """Word bits in a USearch graph, which many lines of one group enter under the same key."""

    def __init__(self) -> None:
        """Start with an empty index."""
        self.index = DenseIndex.init_ram(WORD_BITS, DenseMetric.JACCARD, Scalar.U1X8)
        self.encode = encode_words

    def closest(self, encoded: NDArray[np.uint8]) -> tuple[int, float]:
        """Walk the graph towards the line."""
        matches = self.index.search(encoded, 1, dtype=Scalar.U1X8)[0]
        return (int(matches[0].key), matches[0].distance) if matches else (0, 1.0)

    def insert(self, encoded: NDArray[np.uint8], group: int) -> None:
        """Link the line to its neighbors."""
        self.index.insert([group], encoded, dtype=Scalar.U1X8)


class WindowsGraph:
    """Texts in a USearch graph, compared by the share of the new line's windows that the old one lacks."""

    def __init__(self) -> None:
        """Start with an empty index."""
        self.index = SequenceIndex.init_ram(SequenceMetric.UTF8_CONTAINMENT)

    def encode(self, line: bytes) -> list[bytes]:
        """Hide the words with digits."""
        return [WORD_WITH_DIGITS.sub(b"#", line)]

    def closest(self, encoded: list[bytes]) -> tuple[int, float]:
        """Walk the graph towards the line."""
        matches = self.index.search(encoded, 1)[0]
        if not matches:
            return 0, 1.0
        # Later bits only break ties, and aren't zero for a repeated text with repeated windows
        return int(matches[0].key), int(matches[0].distance * 2**15) / 2**15

    def insert(self, encoded: list[bytes], group: int) -> None:
        """Link the line to its neighbors."""
        self.index.insert([group], encoded)


class Scan:
    """Rows of bytes that a NumKong kernel compares to the new line one by one."""

    def __init__(self, row_bytes: int) -> None:
        """Start with room for a few rows, doubled when it runs out."""
        self.count = 0
        self.rows = np.empty((1024, row_bytes), dtype=np.uint8)
        self.groups = np.empty(1024, dtype=np.int64)

    def nearest(self, distances: NDArray[np.generic]) -> tuple[int, float]:
        """Pick the smallest of the distances to all rows."""
        row = int(np.argmin(distances))
        return int(self.groups[row]), float(distances[row])

    def insert(self, encoded: NDArray[np.uint8], group: int) -> None:
        """Append one row."""
        if self.count == len(self.rows):
            self.rows = np.concatenate([self.rows, np.empty_like(self.rows)])
            self.groups = np.concatenate([self.groups, np.empty_like(self.groups)])
        self.rows[self.count], self.groups[self.count] = encoded[0], group
        self.count += 1


class BitsScan(Scan):
    """Word bits compared to all others by their Jaccard distance."""

    def __init__(self) -> None:
        """Start with no rows."""
        super().__init__(WORD_BITS // 8)
        self.encode = encode_words

    def closest(self, encoded: NDArray[np.uint8]) -> tuple[int, float]:
        """Compare the line to all rows."""
        if self.count == 0:
            return 0, 1.0
        return self.nearest(np.asarray(nk.jaccard(encoded, self.rows[: self.count], dtype="uint1")))


class MinhashScan(Scan):
    """MinHashes compared to all others by the share of them that differ, close to the Jaccard distance."""

    def __init__(self) -> None:
        """Start with no rows."""
        super().__init__(SKETCH_BYTES)
        self.engine = sz.NgramsEngine(sz.Strings([]), WINDOWS)

    def encode(self, line: bytes) -> NDArray[np.uint8]:
        """Keep the smallest hashes of the byte windows, once the words with digits are hidden."""
        sketch = np.empty((1, SKETCH_BYTES), dtype=np.uint8)
        self.engine.sketches(sz.Strings([WORD_WITH_DIGITS.sub(b"#", line)]), sketch)
        return sketch

    def closest(self, encoded: NDArray[np.uint8]) -> tuple[int, float]:
        """Compare the line to all rows."""
        if self.count == 0:
            return 0, 1.0
        return self.nearest(np.asarray(nk.hamming(encoded, self.rows[: self.count], dtype="uint8")) / SKETCH_BYTES)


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

    def place(self, line: bytes) -> Placement:
        """Join the group of the closest line so far, or open a new group, before remembering the line."""
        encoded = self.memory.encode(line)
        group, distance = self.memory.closest(encoded)
        is_new = distance > self.threshold
        if is_new:
            group = self.groups
            self.groups += 1
        if distance > 0:
            self.memory.insert(encoded, group)
        return Placement(group, distance, is_new)


class MaskGrouper:
    """Groups only the lines that are equal once masked, as a baseline."""

    def __init__(self, mask: re.Pattern[bytes]) -> None:
        """Start with no groups."""
        self.mask = mask
        self.groups: dict[bytes, int] = {}

    def place(self, line: bytes) -> Placement:
        """Look the masked line up."""
        masked = self.mask.sub(b"#", line)
        is_new = masked not in self.groups
        return Placement(self.groups.setdefault(masked, len(self.groups)), float(is_new), is_new)


@dataclass
class Group:
    """Lines that say the same thing, shown by the first of them."""

    line: int
    text: str
    distance: float
    count: int = 0


def group_input(grouper: Grouper, skip_fields: int, top: int) -> None:
    """Read a log from the standard input, printing new lines as they arrive and a summary at the end."""
    groups: list[Group] = []
    for line, record in enumerate(sys.stdin.buffer, start=1):
        fields = record.strip().split(maxsplit=skip_fields)
        if len(fields) <= skip_fields:
            continue
        placement = grouper.place(fields[-1])
        if placement.is_new:
            text = fields[-1].decode(errors="replace")
            groups.append(Group(line, text, placement.distance))
            print(f"line {line} is new, {placement.distance:.0%} unlike the closest one before: {text}", flush=True)
        groups[placement.group].count += 1

    print(f"\nMost frequent of {len(groups)} groups:")
    for group in sorted(groups, key=lambda group: -group.count)[:top]:
        print(f"{group.count:8}x {group.text}")
    print("\nNever repeated, strangest first:")
    lonely = [group for group in groups if group.count == 1]
    for group in sorted(lonely, key=lambda group: (-group.distance, -group.line))[:top]:
        print(f"{group.distance:8.0%} line {group.line}: {group.text}")


class Sample(NamedTuple):
    """Lines of one system without dates and hosts, and the templates they were printed from."""

    lines: list[bytes]
    templates: list[str]


def load_samples(directory: Path, systems: Iterable[str]) -> list[Sample]:
    """Read the labeled lines of every system."""
    samples = []
    for system in systems:
        path = directory / f"{system}_2k.log_structured.csv"
        with path.open(encoding="utf-8", errors="surrogateescape", newline="") as file:
            records = [(record["Content"], record["EventId"]) for record in csv.DictReader(file)]
        lines = [text.encode(errors="surrogateescape") for text, _ in records]
        samples.append(Sample(lines, [template for _, template in records]))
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


def grouping_accuracy(templates: list[str], groups: list[int]) -> float:
    """Return the share of lines in groups that hold all lines of one template and no others."""
    template_sizes, group_sizes = Counter(templates), Counter(groups)
    pairs = Counter(zip(templates, groups, strict=True)).items()
    correct = sum(size for (template, group), size in pairs if size == template_sizes[template] == group_sizes[group])
    return correct / len(templates)


def count_alarms(result: Result, templates: list[str], placements: list[Placement]) -> None:
    """Compare the lines reported as new to the first lines of the templates."""
    sizes, seen = Counter(templates), set()
    for template, placement in zip(templates, placements, strict=True):
        if template in seen:
            result.false_alarms += placement.is_new
        elif sizes[template] <= RAREST_LINES:
            result.rare_total += 1
            result.rare_found += placement.is_new
        seen.add(template)


def measure(make_grouper: Callable[[], Grouper | MaskGrouper], samples: list[Sample]) -> Result:
    """Group every sample from scratch, and score it."""
    result = Result()
    for lines, templates in samples:
        grouper = make_grouper()
        start = time.perf_counter()
        placements = [grouper.place(line) for line in lines]
        result.seconds += time.perf_counter() - start
        result.lines += len(lines)
        result.accuracies.append(grouping_accuracy(templates, [placement.group for placement in placements]))
        count_alarms(result, templates, placements)
    return result


def pick_threshold(make_memory: Callable[[], Memory], samples: list[Sample]) -> float:
    """Return the first of the most accurate thresholds, none of them a ratio of small counts that rounding decides."""
    thresholds = [percent / 100 for percent in range(1, 62, 5)]
    return max(
        thresholds,
        key=lambda threshold: fmean(measure(lambda: Grouper(make_memory(), threshold), samples).accuracies),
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
    makers: dict[str, Callable[[], Grouper | MaskGrouper]] = {
        "digits-masked": lambda: MaskGrouper(DIGITS),
        "words-masked": lambda: MaskGrouper(WORD_WITH_DIGITS),
    }
    for name, method in METHODS.items():
        threshold = pick_threshold(method.make_memory, tuning)
        makers[name] = partial(make_grouper, method, threshold)
        print(f"{name} groups best under the threshold {threshold:.2f}")
    for title, systems, samples in (
        ("Tuned on", TUNING_SYSTEMS, tuning),
        ("Held out", REPORTED_SYSTEMS, reported),
    ):
        print_results(title, systems, {name: measure(maker, samples) for name, maker in makers.items()})


def make_grouper(method: Method, threshold: float) -> Grouper:
    """Start a grouper with an empty memory."""
    return Grouper(method.make_memory(), threshold)


def main(method: MethodName, threshold: float | None, skip_fields: int, top: int, labels: Path | None) -> None:
    """Score all methods if there are `labels`, or group the lines of the standard input."""
    if labels is not None:
        score(labels)
        return
    chosen = METHODS[method]
    group_input(make_grouper(chosen, chosen.threshold if threshold is None else threshold), skip_fields, top)


if __name__ == "__main__":
    parser = ArgumentParser(description="Find the odd log line", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--method", choices=get_args(MethodName), default="bits-graph", help="how lines are compared")
    parser.add_argument("--threshold", type=float, help="largest distance within a group, instead of the method's own")
    parser.add_argument("--skip-fields", type=int, default=0, help="leading columns to ignore, like the date and host")
    parser.add_argument("--top", type=int, default=10, help="groups and lines to list at the end")
    parser.add_argument("--labels", type=Path, help="score against LogHub's structured CSV files here instead")
    with suppress(KeyboardInterrupt):
        main(**vars(parser.parse_args()))
