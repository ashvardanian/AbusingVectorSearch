"""Multiply two matrices through a softmax, visiting only the rows that a graph finds worth it.

The product is `softmax(sharpness * A @ B.T) @ B`, the attention inside of every language model.
It averages the rows of `B` closest to every row of `A`, with M rows in `A`, N in `B`, and K columns in both.
The largest matrix is the one in the middle, `C = A @ B.T`, as M x N entries soon outgrow both inputs.
Both inputs are `f16` or `bf16`, `C` is never narrower than `f32`, and no way to multiply keeps all of it:

- Visiting every row takes `B` in tiles, averages each one, and merges the averages by the sums of their weights.
- Walking a graph in USearch computes few entries of `C`, and `multiply` returns them as a sparse matrix.

Expects rows in the `fbin` format, like Yandex Text-to-Image, where texts are `A`, images are `B`, and K is 200.
It has a billion images, so download only the first million and the first 10,000 texts:

    url=https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I
    curl -r 0-800000007 $url/base.1B.fbin -o base.1M.fbin
    curl -r 0-8000007 $url/query.public.100K.fbin -o query.10K.fbin

To use a GPU, build both libraries with its kernels, as the README shows, and add `--devices metal:0` or `cuda:0`.

File: sparse-matmul/matmul.py
Author: Ash Vardanian
Date: December 23, 2026
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, ArgumentTypeError
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from os import cpu_count
from pathlib import Path
from time import perf_counter
from typing import Literal, NamedTuple, get_args

import numkong as nk
import numpy as np
from numpy.typing import NDArray
from usearch import Arena, DenseIndex, DenseMetric, Error, Executor, GPUVendor, Scalar
from usearch.keys import keys_to_integers


InputType = Literal["f16", "bf16"]
"""Types that both inputs can have."""

NUMKONG_INPUT_TYPES: dict[InputType, type[nk.float16 | nk.bfloat16]] = {"f16": nk.float16, "bf16": nk.bfloat16}
"""Input types, as NumKong calls them."""

USEARCH_INPUT_TYPES: dict[InputType, Scalar] = {"f16": Scalar.F16, "bf16": Scalar.BF16}
"""Input types, as USearch calls them."""

GPU_VENDORS_BY_PREFIX = {"cuda": GPUVendor.NVIDIA, "rocm": GPUVendor.AMD, "metal": GPUVendor.APPLE}
"""Prefixes of GPUs in `--devices`."""

NUMKONG_GPUS_BY_PREFIX = {
    "cuda": nk.capabilities_enabled_cuda,
    "rocm": nk.capabilities_enabled_rocm,
    "metal": nk.capabilities_enabled_metal,
}
"""Ways to open those GPUs in NumKong."""

ROWS_PER_TILE = 10_000
"""Rows of `B` that every thread averages at once."""

ROWS_PER_GPU_TILE = 500_000
"""Rows of `B` that one attention call averages on a GPU."""

TIMING_ROUNDS = 3
"""Times to repeat the ways to multiply in turns, keeping the fastest of each."""


class WeightedSums(NamedTuple):
    """Sums of some rows of `B`, for every row of `A`."""

    sums: NDArray
    weights: NDArray
    """Sums of the weights, where the largest weight is one."""
    peaks: NDArray
    """Logarithms of what the weights were divided by."""


class SoftmaxProduct(NamedTuple):
    """Averages of the rows of `B`, and how much of `C` it took."""

    averages: NDArray[np.float64]
    entries_per_row: float
    bytes_for_c: int


class DeviceSetup(NamedTuple):
    """What runs the walks, and where indexes live to match."""

    executor: Executor
    make_index: Callable[..., DenseIndex]
    numkong_gpu: nk.Capability | None = None


def parse_expansions(text: str) -> list[int]:
    """Read whole numbers above zero, separated by commas."""
    numbers = text.split(",")
    if not all(number.isdecimal() and int(number) for number in numbers):
        raise ArgumentTypeError(f"expected whole numbers above zero, separated by commas, not {text!r}")
    return [int(number) for number in numbers]


def open_devices(devices: str, threads: int) -> DeviceSetup:
    """Start CPU threads, or open GPUs of one vendor by names like `cuda:0,cuda:1`."""
    if devices == "cpu":
        return DeviceSetup(Executor.for_ram(threads=threads), DenseIndex.init_ram)
    prefixes, _, numbers = zip(*(name.partition(":") for name in devices.split(",")), strict=True)
    vendor = GPU_VENDORS_BY_PREFIX.get(prefixes[0])
    if vendor is None or len(set(prefixes)) > 1 or not all((number or "0").isdecimal() for number in numbers):
        raise SystemExit("--devices must be cpu, or GPUs of one vendor like metal:0 or cuda:0,cuda:1")
    ordinals = [int(number or 0) for number in numbers]
    try:
        executor = Executor.for_vram(devices=ordinals)
    except Error as error:
        raise SystemExit(f"USearch can't open {devices}: {error}") from None
    if Arena(executor).describe().vendor != vendor:
        raise SystemExit(f"USearch wasn't built for {devices}")
    try:
        numkong_gpu = NUMKONG_GPUS_BY_PREFIX[prefixes[0]](ordinals[0])
    except ValueError as error:
        raise SystemExit(f"NumKong can't open {devices}: {error}") from None
    return DeviceSetup(executor, partial(DenseIndex.init_vram, devices=ordinals), numkong_gpu)


def map_fbin_rows(path: Path, rows: int) -> NDArray[np.float32]:
    """View the first rows of an `fbin` file, where two `uint32` sizes precede the `float32` rows."""
    stored_rows, columns = (int(size) for size in np.fromfile(path, dtype=np.uint32, count=2))
    if not 0 < rows <= stored_rows:
        raise SystemExit(f"{path} can provide 1 to {stored_rows} rows, not {rows}")
    return np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(rows, columns))


def widen(rows: nk.Tensor) -> NDArray[np.float32]:
    """Convert rows to `float32`, which represents both narrower types exactly."""
    return np.asarray(nk.astype(rows, "float32"))


def sum_weighted_rows(products: NDArray, rows: NDArray, sharpness: float) -> WeightedSums:
    """Turn products into softmax weights that peak at one, in place, and sum the rows with them."""
    products *= sharpness
    peaks = products.max(axis=1)
    products -= peaks[:, None]
    np.exp(products, out=products)
    return WeightedSums(products @ rows, products.sum(axis=1), peaks)


def sum_tile_with_numpy(a: nk.Tensor, tile: nk.Tensor, sharpness: float, dtype: type[np.floating]) -> WeightedSums:
    """Compute `C` and the sums in one wide type."""
    wide = widen(tile).astype(dtype, copy=False)
    return sum_weighted_rows(widen(a).astype(dtype, copy=False) @ wide.T, wide, sharpness)


def sum_tile_with_numkong(a: nk.Tensor, tile: nk.Tensor, sharpness: float) -> WeightedSums:
    """Compute `C` in `float32` straight from narrow rows, and the sums with NumPy."""
    return sum_weighted_rows(np.asarray(nk.dots_packed(a, nk.dots_pack(tile))), widen(tile), sharpness)


def merge_tiles(tiles: Iterable[WeightedSums]) -> NDArray[np.float64]:
    """Average the rows of all tiles, rescaling the sums whenever a larger product turns up."""
    sums, weights, peaks = 0.0, 0.0, -np.inf
    for tile in tiles:
        tile_peaks = tile.peaks.astype(np.float64)
        grown = np.maximum(peaks, tile_peaks)
        kept, added = np.exp(peaks - grown), np.exp(tile_peaks - grown)
        sums = sums * kept[:, None] + tile.sums * added[:, None]
        weights, peaks = weights * kept + tile.weights * added, grown
    return sums / np.asarray(weights)[:, None]


def visit_every_row(
    a: nk.Tensor, b: nk.Tensor, sum_tile: Callable[..., WeightedSums], bytes_per_product: int, threads: int
) -> SoftmaxProduct:
    """Average all rows of `B`, with a tile of `C` on every thread."""
    tiles = (b[first : first + ROWS_PER_TILE] for first in range(0, b.shape[0], ROWS_PER_TILE))
    with ThreadPoolExecutor(threads) as pool:
        averages = merge_tiles(pool.map(partial(sum_tile, a), tiles))
    bytes_for_tiles = threads * a.shape[0] * min(ROWS_PER_TILE, b.shape[0]) * bytes_per_product
    return SoftmaxProduct(averages, b.shape[0], bytes_for_tiles)


def prepare_gpu_attention(
    a: nk.Tensor, b: nk.Tensor, numkong_type: type[nk.float16 | nk.bfloat16], sharpness: float, gpu: nk.Capability
) -> Callable[[], SoftmaxProduct]:
    """Pack `B` on a GPU, to visit all its rows with calls that never store `C`, but round its weights like `B`."""
    rows, columns = a.shape
    place = partial(nk.Tensor.copy, capabilities=gpu)
    queries, query_offsets = place(a), place(nk.Tensor(np.array([0, rows], dtype=np.uint32)))
    tiles = []
    for first in range(0, b.shape[0], ROWS_PER_GPU_TILE):
        tile = place(b[first : first + ROWS_PER_GPU_TILE])
        size = nk.AttentionPackedMatrix.pack_size(1, columns, tile.shape[0], 1, dtype=numkong_type, capabilities=gpu)
        storage = place(nk.empty((size,), dtype="uint8"))
        key_offsets = place(nk.Tensor(np.array([0, tile.shape[0]], dtype=np.uint32)))
        packed = nk.attention_pack(tile, tile, key_offsets=key_offsets, depth=columns, out=storage, capabilities=gpu)
        nk.synchronize(gpu)
        averages, peaks = (place(nk.empty((rows, width), dtype="float32")) for width in (columns, 1))
        tiles.append((packed, storage, averages, peaks))

    def multiply() -> SoftmaxProduct:
        for packed, _, averages, peaks in tiles:
            nk.attention_packed(
                queries,
                packed,
                query_offsets=query_offsets,
                scale=sharpness,
                out=averages,
                log_sum_exp=peaks,
                capabilities=gpu,
            )
        nk.synchronize(gpu)
        sums = (WeightedSums(np.asarray(tile[2]), np.ones(rows), np.asarray(tile[3])[:, 0]) for tile in tiles)
        return SoftmaxProduct(merge_tiles(sums), b.shape[0], 0)

    return multiply


def walk_graph(
    a: nk.Tensor, b: nk.Tensor, index: DenseIndex, executor: Executor, expansion: int, sharpness: float, threads: int
) -> SoftmaxProduct:
    """Compute a sparse `C`, and average the rows of `B` that it has entries for."""
    c = index.on(executor).multiply(a, 0, expansion_factor=expansion)
    executor.drain()
    offsets, columns = np.asarray(c.offsets).astype(np.intp), keys_to_integers(c.keys).astype(np.intp)
    products = np.asarray(c.scores)
    # NumPy has no `bfloat16`, but can select its rows as integers of the same size
    stored = np.frombuffer(b, dtype=np.uint16).reshape(b.shape)

    def average_visited(row: int) -> NDArray[np.float64]:
        entries = slice(offsets[row], offsets[row + 1])
        visited = widen(nk.Tensor(stored[columns[entries]], dtype=b.dtype)).astype(np.float64)
        return merge_tiles([sum_weighted_rows(products[None, entries].copy(), visited, sharpness)])[0]

    with ThreadPoolExecutor(threads) as pool:
        averages = np.fromiter(pool.map(average_visited, range(a.shape[0])), dtype=(np.float64, a.shape[1]))
    bytes_for_c = sum(np.asarray(part).nbytes for part in (c.offsets, c.keys, c.scores))
    return SoftmaxProduct(averages, len(columns) / a.shape[0], bytes_for_c)


def build_graph(b: nk.Tensor, scalar: Scalar, setup: DeviceSetup) -> DenseIndex:
    """Link every row of `B` to others with large products."""
    index = setup.make_index(b.shape[1], DenseMetric.INNER, scalar)
    start = perf_counter()
    index.on(setup.executor).insert(np.arange(b.shape[0], dtype=np.uint64), b)
    seconds = perf_counter() - start
    # Idle threads would otherwise spin while NumPy and NumKong work
    setup.executor.drain()
    print(f"Built the graph in {seconds:.0f} s, and it takes {index.memory_usage / 1e9:.1f} GB with a copy of B")
    return index


def compare_ways_to_multiply(ways: dict[str, Callable[[], SoftmaxProduct]], reference: NDArray[np.float64]) -> None:
    """Print how far every way is from the reference, how fast it is, and how much of `C` it needs."""
    seconds, products = dict.fromkeys(ways, np.inf), {}
    for _ in range(TIMING_ROUNDS):
        for name, multiply in ways.items():
            start = perf_counter()
            products[name] = multiply()
            seconds[name] = min(seconds[name], perf_counter() - start)

    print(f"{'Way':<20}{'Median':>9}{'Worst 10%':>11}{'Worst 1%':>10}{'Rows/s':>8}{'Entries/row':>13}{'C, GB':>7}")
    for name, (averages, entries_per_row, bytes_for_c) in products.items():
        errors = np.linalg.norm(averages - reference, axis=1) / np.linalg.norm(reference, axis=1)
        median, worst_tenth, worst_hundredth = np.percentile(errors, [50, 90, 99])
        print(f"{name:<20}{median:>9.1e}{worst_tenth:>11.1e}{worst_hundredth:>10.1e}", end="")
        print(f"{len(reference) / seconds[name]:>8.0f}{entries_per_row:>13,.0f}{bytes_for_c / 1e9:>7.2f}")


def main(
    left: Path,
    right: Path,
    left_rows: int,
    right_rows: int,
    sharpness: float,
    dtype: InputType,
    expansion: list[int],
    devices: str,
    threads: int,
) -> None:
    """Compare every way to multiply with NumPy in `float64`."""
    threads = threads or cpu_count() or 1
    setup = open_devices(devices, threads)
    files = (left, left_rows), (right, right_rows)
    a, b = (nk.astype(map_fbin_rows(path, rows), NUMKONG_INPUT_TYPES[dtype]) for path, rows in files)
    if a.shape[1] != b.shape[1]:
        raise SystemExit("Matrices must have equally many columns")
    print(
        f"B takes {b.nbytes / 1e9:.1f} GB in {b.dtype}, and C would take {len(a) * len(b) * 4 / 1e9:.1f} GB in float32"
    )

    index = build_graph(b, USEARCH_INPUT_TYPES[dtype], setup)
    sum_tile_exactly = partial(sum_tile_with_numpy, sharpness=sharpness, dtype=np.float64)
    sum_tile_faster = partial(sum_tile_with_numpy, sharpness=sharpness, dtype=np.float32)
    sum_tile_of_narrow_rows = partial(sum_tile_with_numkong, sharpness=sharpness)
    reference = visit_every_row(a, b, sum_tile_exactly, 8, threads).averages
    ways: dict[str, Callable[[], SoftmaxProduct]] = {
        "NumPy, every row": partial(visit_every_row, a, b, sum_tile_faster, 4, threads),
        "NumKong, every row": partial(visit_every_row, a, b, sum_tile_of_narrow_rows, 4, threads),
    }
    if setup.numkong_gpu:
        ways["NumKong, attention"] = prepare_gpu_attention(
            a, b, NUMKONG_INPUT_TYPES[dtype], sharpness, setup.numkong_gpu
        )
    for candidates in expansion:
        ways[f"USearch, walk {candidates}"] = partial(
            walk_graph, a, b, index, setup.executor, candidates, sharpness, threads
        )
    compare_ways_to_multiply(ways, reference)


if __name__ == "__main__":
    parser = ArgumentParser(description="Multiply through a graph", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--left", type=Path, default=Path("query.10K.fbin"), help="rows of A")
    parser.add_argument("--right", type=Path, default=Path("base.1M.fbin"), help="rows of B")
    parser.add_argument("--left-rows", type=int, default=1_000, help="rows of A to use")
    parser.add_argument("--right-rows", type=int, default=1_000_000, help="rows of B to use")
    parser.add_argument("--sharpness", type=float, default=100, help="factor inside the softmax, like in CLIP")
    parser.add_argument("--dtype", choices=get_args(InputType), default="f16", help="type of both inputs")
    parser.add_argument(
        "--expansion", type=parse_expansions, default="256,1024,4096", help="candidates that walks keep in sight"
    )
    parser.add_argument("--devices", default="cpu", help="where to multiply: cpu, or GPUs like metal:0 or cuda:0")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, or 0 for all cores")
    main(**vars(parser.parse_args()))
