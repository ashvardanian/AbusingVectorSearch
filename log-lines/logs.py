"""Group the lines of a server log that say the same thing, and report the ones unlike anything before them.

Numbers, addresses and identifiers differ in every line, so any word with a digit counts as the same word.
Each line is then compared to all lines before it: a close one lends it a group, and a distant one means it's new.
Only lines that differ from all earlier ones are remembered, so memory grows with the variety of a log.

Pick what is compared, and how the closest line is found:

- `--features words` hashes every word to one bit, and compares them by the Jaccard distance.
- `--features minhashes` compares MinHashes of byte windows from StringZilla, which are only scanned here.
- `--features windows` hands USearch the text itself, to find lines with most of the same windows, only by a walk.
- `--traversal walk` follows a USearch graph past most lines, and `scan` compares all of them with NumKong.

Every new line must be remembered before the next one searches, so there is no batch to share between threads or GPUs.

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
from heapq import nlargest
from pathlib import Path
from statistics import fmean
from typing import Any, Literal, NamedTuple, Protocol, get_args

import numkong as nk
import numpy as np
import stringzilla as sz
from numpy.typing import NDArray
from usearch import DenseIndex, DenseMetric, Scalar, SequenceIndex, SequenceMetric


BITS_PER_LINE = 1024
"""Enough for the few dozen words of a line to rarely share a bit."""

MINHASHES_PER_LINE = 512
"""As many as USearch keeps for a text, one byte each."""

WINDOW_BYTES = (5, 8)
"""Lengths of the windows in a MinHash, the same that USearch compares texts by."""

MAX_LINES_PER_RARE_TEMPLATE = 5
"""Out of the 2,000 labeled lines of a system."""

DRAIN_ACCURACY_ON_TUNING_SYSTEMS = {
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

DRAIN_ACCURACY_ON_HELD_OUT_SYSTEMS = {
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


class LinePlacements(NamedTuple):
    """The group of every line, negative for a blank one, and its distance to the closest line before it."""

    groups: NDArray[np.int64]
    distances: NDArray[np.float64]


class LineMemory(Protocol):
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


class LineMask:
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


WORD_ENGINE = sz.RegexEngine(sz.Strings([r'[=:,;()\[\]"]|[^\s=:,;()\[\]"]+']))
"""Runs without spaces, and the punctuation around values as words of its own."""

WORD_WITH_DIGITS_PATTERN = r'[^\s=:,;()\[\]"]*[0-9][^\s=:,;()\[\]"]*'
"""What differs between lines that say the same thing."""

WORDS_WITH_DIGITS_MASK = LineMask({WORD_WITH_DIGITS_PATTERN: "#"})
"""Leaves only what lines that say the same thing share."""


def hash_texts(texts: sz.Strings) -> NDArray[np.uint64]:
    """Hash every text."""
    hashes = np.empty(len(texts), dtype=np.uint64)
    texts.hashes(out=hashes)
    return hashes


def encode_words_as_bits(lines: sz.Strings) -> NDArray[np.uint8]:
    """Set one bit per distinct word of every line."""
    # No word is empty, and the pages of unused rows are never touched
    words, ends = np.empty((lines.tape_nbytes, 4), dtype=np.uint64), np.empty(len(lines) + 1, dtype=np.uint64)
    WORD_ENGINE.find(lines, words, ends)
    words = words[: ends[-1]]
    bits = np.zeros((len(lines), BITS_PER_LINE), dtype=np.bool_)
    bits[words[:, 0], hash_texts(lines.matched(words)) % BITS_PER_LINE] = True
    return np.packbits(bits, axis=1, bitorder="little")


class WordBitsGraphWalk:
    """Word bits in a USearch graph, which many lines of one group enter under the same key."""

    def __init__(self) -> None:
        """Start with an empty index."""
        self.index = DenseIndex.init_ram(BITS_PER_LINE, DenseMetric.JACCARD, Scalar.U1X8)
        self.encode = encode_words_as_bits

    def closest(self, encoded: NDArray[np.uint8]) -> tuple[int, float]:
        """Walk the graph towards the line."""
        (matches,) = self.index.search(encoded, 1, dtype=Scalar.U1X8)
        if not matches:
            return 0, 1.0
        group, distance = matches[0]
        return int(group), distance

    def insert(self, encoded: NDArray[np.uint8], group: int) -> None:
        """Link the line to its neighbors."""
        self.index.insert([group], encoded, dtype=Scalar.U1X8)


class ByteWindowsGraphWalk:
    """Texts in a USearch graph, compared by the share of the new line's windows that the old one lacks."""

    def __init__(self) -> None:
        """Start with an empty index."""
        self.index = SequenceIndex.init_ram(SequenceMetric.UTF8_CONTAINMENT)

    def encode(self, lines: sz.Strings) -> sz.Strings:
        """Compare the texts themselves."""
        return lines

    def closest(self, encoded: sz.Strings) -> tuple[int, float]:
        """Walk the graph towards the line."""
        # USearch reads StringZilla's texts in place, but its type hints don't list them
        (matches,) = self.index.search(encoded, 1)  # pyright: ignore[reportArgumentType]
        if not matches:
            return 0, 1.0
        group, distance = matches[0]
        # Later bits only break ties, and aren't zero for a repeated text with repeated windows
        return int(group), int(distance * 2**15) / 2**15

    def insert(self, encoded: sz.Strings, group: int) -> None:
        """Link the line to its neighbors."""
        self.index.insert([group], encoded)  # pyright: ignore[reportArgumentType]


class ExactScan:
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


class WordBitsExactScan(ExactScan):
    """Word bits compared to all others by their Jaccard distance."""

    def __init__(self) -> None:
        """Start with no rows."""
        super().__init__(nk.jaccard, 1, nk.empty((0, BITS_PER_LINE), dtype="uint1"))
        self.encode = encode_words_as_bits


class MinhashExactScan(ExactScan):
    """MinHashes compared to all others by the share of them that differ, close to the Jaccard distance."""

    def __init__(self) -> None:
        """Start with no rows."""
        super().__init__(nk.hamming, MINHASHES_PER_LINE, nk.empty((0, MINHASHES_PER_LINE), dtype="uint8"))
        self.engine = sz.NgramsEngine(sz.Strings([]), WINDOW_BYTES)

    def encode(self, lines: sz.Strings) -> NDArray[np.uint8]:
        """Keep the smallest hashes of the byte windows."""
        sketches = np.empty((len(lines), MINHASHES_PER_LINE), dtype=np.uint8)
        self.engine.sketches(lines, sketches)
        return sketches


class GroupingMethod(NamedTuple):
    """A kind of memory, and the threshold that groups best on the tuning systems."""

    make_memory: Callable[[], LineMemory]
    threshold: float


LineFeatures = Literal["words", "minhashes", "windows"]
"""What two lines may have in common."""

TraversalName = Literal["walk", "scan"]
"""Ways to find the closest line: follow a graph, or compare all of them."""

GROUPING_METHODS: dict[tuple[LineFeatures, TraversalName], GroupingMethod] = {
    ("words", "walk"): GroupingMethod(WordBitsGraphWalk, 0.21),
    ("words", "scan"): GroupingMethod(WordBitsExactScan, 0.21),
    ("minhashes", "scan"): GroupingMethod(MinhashExactScan, 0.01),
    ("windows", "walk"): GroupingMethod(ByteWindowsGraphWalk, 0.01),
}
"""Memory and threshold behind each supported pair."""


class LineGrouper:
    """Assigns lines to groups in the order they arrive."""

    def __init__(self, memory: LineMemory, threshold: float) -> None:
        """Start with no groups, and open one for each line further than the threshold from all before it."""
        self.memory, self.threshold, self.groups = memory, threshold, 0
        self.seen: dict[Any, int] = {sz.hash(""): -1}

    def place(self, lines: sz.Strings) -> LinePlacements:
        """Let every masked line join the group of the closest line so far, or open a new group."""
        hashes, distances = hash_texts(lines), np.zeros(len(lines))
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
        return LinePlacements(groups[copies], distances)


@dataclass
class LineGroup:
    """Lines that say the same thing, shown by the first of them."""

    line: int
    text: str
    distance: float
    count: int = 0


def read_whole_lines() -> Iterator[str]:
    """Yield the whole lines that have arrived on the standard input, so a live log is grouped while it grows."""
    rest = b""
    with open(sys.stdin.fileno(), "rb") as file:
        while chunk := file.read1():
            whole, newline, rest = (rest + chunk).rpartition(b"\n")
            if newline:
                yield whole.decode(errors="replace")
    if rest:
        yield rest.decode(errors="replace")


def group_arriving_lines(grouper: LineGrouper, skip_fields: int, top: int) -> None:
    """Read a log from the standard input, printing new lines as they arrive and a summary at the end."""
    groups: list[LineGroup] = []
    space = r"[^\S\n]"
    # A line without enough columns has nothing to compare
    columns = rf"(?m)^(?:{space}*(?:\S+{space}+){{{skip_fields}}}|.+)" if skip_fields else rf"(?m)^{space}+"
    mask = LineMask({columns: "", rf"(?m){space}+$": "", WORD_WITH_DIGITS_PATTERN: "#"})
    lines_before = 1
    for text in read_whole_lines():
        lines, unmasked = mask.split_lines(text), sz.split(text, "\n")
        placed = grouper.place(lines)
        for group, line, count in zip(*np.unique(placed.groups, return_index=True, return_counts=True), strict=True):
            if group < 0:
                continue
            if group == len(groups):
                # A view would keep the whole chunk in memory for as long as the group
                *_, message = str(unmasked[int(line)]).rstrip().split(maxsplit=skip_fields)
                opened = LineGroup(lines_before + int(line), message, float(placed.distances[line]))
                groups.append(opened)
                print(f"line {opened.line} is new, {opened.distance:.0%} unlike the closest one before: {message}")
            groups[group].count += count
        sys.stdout.flush()
        lines_before += len(lines)

    print(f"\nMost frequent of {len(groups)} groups:")
    for group in nlargest(top, groups, key=lambda group: group.count):
        print(f"{group.count:8}x {group.text}")
    print("\nNever repeated, strangest first:")
    lonely = (group for group in groups if group.count == 1)
    for group in nlargest(top, lonely, key=lambda group: (group.distance, group.line)):
        print(f"{group.distance:8.0%} line {group.line}: {group.text}")


class LabeledLog(NamedTuple):
    """Lines of one system without dates and hosts, and the templates they were printed from."""

    text: str
    templates: Sequence[str]


def load_labeled_log(path: Path) -> LabeledLog:
    """Read the lines of one system with their labels."""
    with path.open(encoding="utf-8", newline="") as file:
        records = [(record["Content"], record["EventId"]) for record in csv.DictReader(file)]
    lines, templates = zip(*records, strict=True)
    return LabeledLog("\n".join(lines), templates)


def load_labeled_logs(directory: Path, systems: Iterable[str]) -> list[LabeledLog]:
    """Read the labeled log of every system."""
    return [load_labeled_log(directory / f"{system}_2k.log_structured.csv") for system in systems]


@dataclass
class GroupingResult:
    """How well one method grouped several logs, and how it did at reporting new lines."""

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


def count_new_line_alarms(result: GroupingResult, templates: Sequence[str], groups: NDArray[Any]) -> None:
    """Compare the lines reported as new to the first lines of the templates."""
    _, template_starts, sizes = np.unique(np.array(templates), return_index=True, return_counts=True)
    _, group_starts = np.unique(groups, return_index=True)
    rare_starts = template_starts[sizes <= MAX_LINES_PER_RARE_TEMPLATE]
    result.rare_total += len(rare_starts)
    result.rare_found += len(np.intersect1d(rare_starts, group_starts, assume_unique=True))
    result.false_alarms += len(np.setdiff1d(group_starts, template_starts, assume_unique=True))


def group_equal_lines(mask: LineMask, text: str) -> NDArray[np.uint64]:
    """Group only the lines that are equal once masked, as a baseline."""
    return hash_texts(mask.split_lines(text))


def group_close_lines(make_memory: Callable[[], LineMemory], threshold: float, text: str) -> NDArray[np.int64]:
    """Group lines with an empty memory."""
    return LineGrouper(make_memory(), threshold).place(WORDS_WITH_DIGITS_MASK.split_lines(text)).groups


def group_and_score_logs(place: Callable[[str], NDArray[Any]], logs: list[LabeledLog]) -> GroupingResult:
    """Group every log from scratch, and compare the groups to its templates."""
    result = GroupingResult()
    for text, templates in logs:
        start = time.perf_counter()
        groups = place(text)
        result.seconds += time.perf_counter() - start
        result.lines += len(groups)
        result.accuracies.append(grouping_accuracy(templates, groups))
        count_new_line_alarms(result, templates, groups)
    return result


def pick_most_accurate_threshold(make_memory: Callable[[], LineMemory], logs: list[LabeledLog]) -> float:
    """Return the first of the most accurate thresholds, none of them a ratio of small counts that rounding decides."""
    thresholds = [percent / 100 for percent in range(1, 62, 5)]

    def mean_accuracy(threshold: float) -> float:
        return fmean(group_and_score_logs(partial(group_close_lines, make_memory, threshold), logs).accuracies)

    return max(thresholds, key=mean_accuracy)


def print_accuracy_by_system(title: str, systems: dict[str, float], results: dict[str, GroupingResult]) -> None:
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


def compare_methods_on_labeled_logs(directory: Path) -> None:
    """Pick a threshold per method on some systems, and compare the methods on them and on the others."""
    tuning = load_labeled_logs(directory, DRAIN_ACCURACY_ON_TUNING_SYSTEMS)
    held_out = load_labeled_logs(directory, DRAIN_ACCURACY_ON_HELD_OUT_SYSTEMS)
    placers: dict[str, Callable[[str], NDArray[Any]]] = {
        "digits-masked": partial(group_equal_lines, LineMask({r"[0-9]+": "#"})),
        "words-masked": partial(group_equal_lines, WORDS_WITH_DIGITS_MASK),
    }
    for pair, method in GROUPING_METHODS.items():
        name = "-".join(pair)
        threshold = pick_most_accurate_threshold(method.make_memory, tuning)
        placers[name] = partial(group_close_lines, method.make_memory, threshold)
        print(f"{name} groups best under the threshold {threshold:.2f}")
    for title, systems, logs in (
        ("Tuned on", DRAIN_ACCURACY_ON_TUNING_SYSTEMS, tuning),
        ("Held out", DRAIN_ACCURACY_ON_HELD_OUT_SYSTEMS, held_out),
    ):
        results = {name: group_and_score_logs(place, logs) for name, place in placers.items()}
        print_accuracy_by_system(title, systems, results)


def main(
    features: LineFeatures,
    traversal: TraversalName,
    threshold: float | None,
    skip_fields: int,
    top: int,
    labels: Path | None,
) -> None:
    """Score all methods if there are `labels`, or group the lines of the standard input."""
    if labels is not None:
        compare_methods_on_labeled_logs(labels)
        return
    method = GROUPING_METHODS.get((features, traversal))
    if method is None:
        raise SystemExit(f"Can't {traversal} {features} here, so change --traversal")
    grouper = LineGrouper(method.make_memory(), method.threshold if threshold is None else threshold)
    group_arriving_lines(grouper, skip_fields, top)


if __name__ == "__main__":
    parser = ArgumentParser(description="Find the odd log line", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--features", choices=get_args(LineFeatures), default="words", help="what to compare")
    parser.add_argument(
        "--traversal", choices=get_args(TraversalName), default="walk", help="how to find the closest line"
    )
    parser.add_argument("--threshold", type=float, help="largest distance within a group, instead of the method's own")
    parser.add_argument("--skip-fields", type=int, default=0, help="leading columns to ignore, like the date and host")
    parser.add_argument("--top", type=int, default=10, help="groups and lines to list at the end")
    parser.add_argument("--labels", type=Path, help="score against LogHub's structured CSV files here instead")
    with suppress(KeyboardInterrupt):
        main(**vars(parser.parse_args()))
