"""Multiply two matrices, computing only the entries of the product that a graph finds worth it.

Scientific measurements often repeat a signal, contaminated with white noise, and pile up into very large matrices.
Comparing all of them means a product `C = A @ B.T`, with M rows in `A`, N in `B`, and K columns in both:

- NumPy and NumKong compute all M x N entries, and return a dense matrix, mostly filled with products of noise.
- USearch walks a graph over `B` for every row of `A`, and returns the entries it visits as a sparse matrix.

The default input is synthetic: measurements of a few hundred orthogonal signals, with as much noise in each.
So the product without noise is known: one for two measurements of the same signal, and zero for all others.
Every way to multiply has two errors, both against NumKong's products of `f64` rows, the most precise ones:

- Without noise, over all entries of `C`, where missing ones count as zeros.
- For the same rows, over the computed entries, which only shows the rounding of their types.

To multiply `f32` rows from your own files in the `fbin` format, pass both `--left` and `--right`.
Nobody knows their product without noise, so the first error is against the product of the same rows, too.

    uv run matmul.py
    uv run matmul.py --left query.10K.fbin --right base.1M.fbin

To use a GPU, build both libraries with its kernels, as the README shows, and add `--devices metal:0` or `cuda:0`.

File: sparse-matmul/matmul.py
Author: Ash Vardanian
Date: December 24, 2026
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from operator import itemgetter
from os import cpu_count
from pathlib import Path
from time import perf_counter
from types import EllipsisType
from typing import Literal, NamedTuple, get_args

import numkong as nk
import numpy as np
from numpy.typing import NDArray
from usearch import DenseIndex, DenseMetric, Error, Executor, Scalar
from usearch.keys import keys_to_integers


InputType = Literal["f16", "bf16"]
"""Narrow types that both inputs can be rounded to."""

INPUT_TYPES: tuple[InputType, ...] = get_args(InputType)
"""The same types, for `--dtype`."""

NUMKONG_GPUS = {
    "cuda": nk.capabilities_enabled_cuda,
    "rocm": nk.capabilities_enabled_rocm,
    "metal": nk.capabilities_enabled_metal,
}
"""Ways to open the GPUs of `--devices` in NumKong."""

SIGNALS = 500
"""Orthogonal signals to measure, at most one per column."""

COLUMNS = 512
"""Samples in every measurement."""

NOISE = 1.0
"""Expected squared length of the noise in every measurement, where a signal has a length of one."""

ROWS_PER_TILE = 50_000
"""Rows of `B` to multiply at once, at most, as a whole dense `C` may not fit in memory."""

TIMING_ROUNDS = 3
"""Times to repeat every multiplication, keeping the fastest."""


class Inputs(NamedTuple):
    """Both matrices, and the product without noise if it's known."""

    a: NDArray[np.float32]
    read_b: Callable[[slice], NDArray[np.float32]]
    multiply_signals: Callable[[slice], NDArray[np.float64]] | None = None


class DeviceSetup(NamedTuple):
    """What runs the walks, and where graphs live to match."""

    threads: int
    executor: Executor
    make_index: Callable[..., DenseIndex]
    gpu: nk.Capability | None = None


Tile = tuple[NDArray, tuple[NDArray[np.intp], NDArray[np.intp]] | EllipsisType, float, float]
"""Computed entries in some columns of `C`, their rows and columns, and the seconds to pack `B` and to multiply."""


@dataclass
class Way:
    """One way to multiply, with totals over all tiles."""

    name: str
    types: str
    """Types of the rows, and of the sums."""
    multiply: Callable[[slice, NDArray[np.float32]], Tile]
    bytes_for_c: int
    preparation_seconds: float = 0.0
    """Time to pack `B` or to build a graph, once for all products."""
    seconds: float = 0.0
    entries: int = 0
    squared_error: float = 0.0
    """Over all entries, where missing ones count as zeros."""
    squared_rounding_error: float = 0.0
    """Over the computed entries, against the product of the same rows."""


def open_devices(devices: str, threads: int) -> DeviceSetup:
    """Start CPU threads, or open a GPU by a name like `cuda:0`."""
    if devices == "cpu":
        return DeviceSetup(threads, Executor.for_ram(threads=threads), DenseIndex.init_ram)
    vendor, _, number = devices.partition(":")
    try:
        ordinals, gpu = [int(number)], NUMKONG_GPUS[vendor](int(number))
        make_index = partial(DenseIndex.init_vram, devices=ordinals)
        return DeviceSetup(threads, Executor.for_vram(devices=ordinals), make_index, gpu)
    except (Error, KeyError, ValueError) as error:
        raise SystemExit(f"--devices must be cpu, or a GPU like metal:0, and can't be {devices}: {error}") from None


def split_into_tiles(rows: int) -> Iterator[slice]:
    """Split the rows of `B`."""
    return (slice(first, min(first + ROWS_PER_TILE, rows)) for first in range(0, rows, ROWS_PER_TILE))


def measure_time[Result](
    function: Callable[[], Result], rounds: int = 1, gpu: nk.Capability | None = None
) -> tuple[Result, float]:
    """Return the result of a function, and the seconds of its fastest call."""

    def call() -> tuple[Result, float]:
        start = perf_counter()
        result = function()
        if gpu:
            nk.synchronize(gpu)
        return result, perf_counter() - start

    return min((call() for _ in range(rounds)), key=itemgetter(1))


def sum_squares(numbers: NDArray) -> float:
    """Add up the squares of all numbers."""
    return float(np.vdot(numbers, numbers))


def multiply_in_f64(a: NDArray, b: NDArray, threads: int) -> NDArray[np.float64]:
    """Compute every entry from `f64` rows, with sums that also track their own rounding errors."""
    wide_a, wide_b = (rows.astype(np.float64, order="C") for rows in (a, b))
    return np.asarray(nk.dots_packed(wide_a, nk.dots_pack(wide_b, threads=threads), threads=threads))


def measure_signals(left_rows: int, right_rows: int, threads: int) -> Inputs:
    """Pick a random signal for every row, and add noise."""
    random = np.random.default_rng(0)
    signals = np.linalg.qr(random.standard_normal((COLUMNS, SIGNALS)))[0].T
    left, right = (random.integers(SIGNALS, size=rows) for rows in (left_rows, right_rows))
    # Signals repeat, and so do their products
    products = multiply_in_f64(signals, signals, threads)

    def add_noise(chosen: NDArray[np.int64], seed: int) -> NDArray[np.float32]:
        noise = np.random.default_rng(seed).standard_normal((len(chosen), COLUMNS), dtype=np.float32)
        return noise * np.float32((NOISE / COLUMNS) ** 0.5) + signals[chosen].astype(np.float32)

    return Inputs(
        a=add_noise(left, seed=1),
        read_b=lambda tile: add_noise(right[tile], seed=2 + tile.start),
        multiply_signals=lambda tile: products[left][:, right[tile]],
    )


def map_fbin_rows(path: Path, rows: int) -> NDArray[np.float32]:
    """View the first rows of an `fbin` file, where two `uint32` sizes precede the `float32` rows."""
    stored_rows, columns = (int(size) for size in np.fromfile(path, dtype=np.uint32, count=2))
    if rows > stored_rows:
        raise SystemExit(f"{path} has only {stored_rows} rows, not {rows}")
    return np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(rows, columns))


def multiply_with_numpy(a: NDArray[np.float32], _: slice, b: NDArray[np.float32]) -> Tile:
    """Compute every entry in `f32`."""
    c, seconds = measure_time(lambda: a @ b.T, TIMING_ROUNDS)
    return c, ..., 0.0, seconds


def multiply_with_numkong(
    a: NDArray[np.float32], dtype: Literal["f32"] | InputType, threads: int, _: slice, b: NDArray[np.float32]
) -> Tile:
    """Compute every entry, in `f64` for `f32` rows, and in `f32` for narrower ones."""
    a_rows, b_rows = nk.astype(a, dtype), nk.astype(b, dtype)
    packed_b, preparation_seconds = measure_time(partial(nk.dots_pack, b_rows, threads=threads))
    c, seconds = measure_time(partial(nk.dots_packed, a_rows, packed_b, threads=threads), TIMING_ROUNDS)
    return np.asarray(c), ..., preparation_seconds, seconds


def multiply_with_numkong_on_gpu(
    a: NDArray[np.float32], dtype: InputType, gpu: nk.Capability, _: slice, b: NDArray[np.float32]
) -> Tile:
    """Compute every entry in `f32` on a GPU, which needs memory of its own for all matrices."""
    a_rows, b_rows = (nk.astype(rows, dtype).copy(capabilities=gpu) for rows in (a, b))
    bytes_for_b = nk.PackedMatrix.pack_size(*b.shape, dtype=dtype, capabilities=gpu)
    storage = nk.empty((bytes_for_b,), dtype="uint8").copy(capabilities=gpu)
    c = nk.empty((len(a), len(b)), dtype="float32").copy(capabilities=gpu)
    pack = partial(nk.dots_pack, b_rows, out=storage, capabilities=gpu)
    packed_b, preparation_seconds = measure_time(pack, gpu=gpu)
    seconds = measure_time(partial(nk.dots_packed, a_rows, packed_b, out=c), TIMING_ROUNDS, gpu)[1]
    return np.asarray(c), ..., preparation_seconds, seconds


def build_graph(inputs: Inputs, right_rows: int, dtype: InputType, setup: DeviceSetup) -> tuple[DenseIndex, float]:
    """Link every row of `B` to others with large products, and return the seconds it took."""
    index = setup.make_index(inputs.a.shape[1], DenseMetric.INNER, Scalar[dtype.upper()])

    def insert(tile: slice) -> float:
        keys, rows = np.arange(tile.start, tile.stop, dtype=np.uint64), nk.astype(inputs.read_b(tile), dtype)
        return measure_time(lambda: index.on(setup.executor).insert(keys, rows))[1]

    return index, sum(map(insert, split_into_tiles(right_rows)))


def walk_graph(a: nk.Tensor, index: DenseIndex, executor: Executor, expansion: int) -> tuple[Callable, int, float]:
    """Compute the entries that walks visit, and return a way to select a tile of them, their bytes, and the seconds."""
    c, seconds = measure_time(lambda: index.on(executor).multiply(a, 0, expansion_factor=expansion), TIMING_ROUNDS)
    # Idle threads would otherwise spin while others work
    executor.drain()
    offsets, columns, values = np.asarray(c.offsets), keys_to_integers(c.keys).astype(np.intp), np.asarray(c.scores)
    rows = np.repeat(np.arange(a.shape[0]), np.diff(offsets.astype(np.intp)))

    def select_tile(tile: slice, _: NDArray[np.float32]) -> Tile:
        inside = (tile.start <= columns) & (columns < tile.stop)
        return values[inside], (rows[inside], columns[inside] - tile.start), 0.0, 0.0

    return select_tile, sum(np.asarray(part).nbytes for part in (c.offsets, c.keys, c.scores)), seconds


def main(
    left: Path | None,
    right: Path | None,
    left_rows: int,
    right_rows: int,
    dtype: list[InputType],
    expansion: str,
    devices: str,
    threads: int,
) -> None:
    """Compare every way to multiply with the right product."""
    threads = threads or cpu_count() or 1
    setup = open_devices(devices, threads)
    if left and right:
        inputs = Inputs(map_fbin_rows(left, left_rows), map_fbin_rows(right, right_rows).__getitem__)
    else:
        inputs = measure_signals(left_rows, right_rows, threads)

    a, entries = inputs.a, left_rows * right_rows
    ways = [
        Way("NumKong", "f32 → f64", partial(multiply_with_numkong, a, "f32", threads), entries * 8),
        Way("NumPy", "f32 → f32", partial(multiply_with_numpy, a), entries * 4),
    ]
    for kind in dtype:
        types = f"{kind} → f32"
        ways.append(Way("NumKong", types, partial(multiply_with_numkong, a, kind, threads), entries * 4))
        if setup.gpu:
            multiply = partial(multiply_with_numkong_on_gpu, a, kind, setup.gpu)
            ways.append(Way(f"NumKong, {devices}", types, multiply, entries * 4))
        index, build_seconds = build_graph(inputs, right_rows, kind, setup)
        for length in map(int, expansion.split(",")):
            select_tile, bytes_for_c, seconds = walk_graph(nk.astype(a, kind), index, setup.executor, length)
            ways.append(Way(f"USearch, walk {length}", types, select_tile, bytes_for_c, build_seconds, seconds))

    squared_length = 0.0
    for tile in split_into_tiles(right_rows):
        b = inputs.read_b(tile)
        exact = multiply_in_f64(a, b, threads)
        right_answer = inputs.multiply_signals(tile) if inputs.multiply_signals else exact
        squared_length += (squared_tile := sum_squares(right_answer))
        for way in ways:
            values, places, preparation_seconds, seconds = way.multiply(tile, b)
            computed = right_answer[places]
            way.preparation_seconds += preparation_seconds
            way.seconds += seconds
            way.entries += values.size
            way.squared_error += squared_tile - sum_squares(computed) + sum_squares(values - computed)
            way.squared_rounding_error += sum_squares(values - exact[places])

    first_error = "Without noise" if inputs.multiply_signals else "All entries"
    print(f"{'Way':<20}{'Types':<11}{'Entries/row':>12}{first_error:>15}{'Same rows':>11}", end="")
    print(f"{'C, MB':>8}{'Prepared, s':>13}{'Rows/s':>9}")
    print(f"{'Only zeros':<31}{0:>12}{(squared_length / entries) ** 0.5:>15.4f}")
    for way in ways:
        error, rounding_error = (way.squared_error / entries) ** 0.5, (way.squared_rounding_error / way.entries) ** 0.5
        print(f"{way.name:<20}{way.types:<11}{way.entries / left_rows:>12,.0f}{error:>15.4f}", end="")
        print(f"{rounding_error:>11.1e}{way.bytes_for_c / 1e6:>8,.0f}", end="")
        print(f"{way.preparation_seconds:>13.2f}{left_rows / way.seconds:>9,.0f}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Multiply through a graph", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--left", type=Path, help="fbin file with rows of A, instead of measured signals")
    parser.add_argument("--right", type=Path, help="fbin file with rows of B, instead of measured signals")
    parser.add_argument("--left-rows", type=int, default=1_000, help="rows of A to use")
    parser.add_argument("--right-rows", type=int, default=1_000_000, help="rows of B to use")
    parser.add_argument("--dtype", nargs="+", choices=INPUT_TYPES, default=INPUT_TYPES, help="narrow types of rows")
    parser.add_argument("--expansion", default="64,256,1024", help="lengths of the walks")
    parser.add_argument("--devices", default="cpu", help="where to multiply: cpu, or a GPU like metal:0 or cuda:0")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads without NumPy's, or 0 for all cores")
    arguments = parser.parse_args()
    if (arguments.left is None) != (arguments.right is None):
        parser.error("--left and --right go together")
    main(**vars(arguments))
