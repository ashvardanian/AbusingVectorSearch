"""Multiplies two matrices, computing only the entries of the product that a graph finds worth it.

Scientific measurements often repeat a signal, contaminated with white noise, and pile up into very large matrices.
Comparing all of them means a product `C = A @ B.T`, with M rows in `A`, N in `B`, and K columns in both:

- MAX computes all M x N entries, and returns a dense matrix, mostly filled with products of noise.
- USearch walks a graph over `B` for every row of `A`, and returns the entries it visits as a sparse matrix.

The input is synthetic: measurements of a few hundred orthogonal signals, with as much noise in each.
So the product without noise is known: one for two measurements of the same signal, and zero for all others.
Every way to multiply is compared with it over all entries of `C`, where missing ones count as zeros.

The README shows how to build it with Pixi and CMake:

    build_release/matmul_mojo --right-rows 200000 --dtype f16

File: sparse-matmul/matmul.mojo
Author: Ash Vardanian
Date: December 24, 2026
"""

from std.math import sqrt
from std.random import NormalRandom, random_ui64, seed
from std.sys import argv, exit, size_of, stderr
from std.time import perf_counter

from layout import TileTensor, row_major
from linalg.matmul import matmul
from max.gpu.host import DeviceContext
from usearch import (
    Arena,
    DenseIndex,
    DenseMetric,
    DenseMultiplyConfig,
    DenseOptions,
    Executor,
    Key,
    Library,
    RowsView,
    ScalarKind,
)

comptime SIGNALS = 500
"""Orthogonal signals to measure, at most one per column."""

comptime COLUMNS = 512
"""Samples in every measurement."""

comptime NOISE = 1.0
"""Expected squared length of the noise in every measurement, where a signal has a length of one."""

comptime ROWS_PER_TILE = 50_000
"""Rows of `B` to multiply at once, at most, as a whole dense `C` may not fit in memory."""

comptime TIMING_ROUNDS = 3
"""Times to repeat every multiplication, keeping the fastest."""

comptime USAGE = """Usage: matmul [OPTIONS]

  --left-rows M     Rows of A to use (default: 1000)
  --right-rows N    Rows of B to use (default: 1000000)
  --dtype TYPES     Narrow types of rows (default: f16 bf16)
  --expansion LIST  Lengths of the walks (default: 64,256,1024)
  --threads T       CPU threads without MAX's, or 0 for all cores (default: 0)
  --help            Print this help"""
"""What `--help` prints."""


@fieldwise_init
struct Tile(Copyable, Movable):
    """Some rows of `B`, and the same columns of `C`."""

    var start: Int
    var stop: Int


struct Inputs(Movable):
    """Both matrices, and the signals behind their rows."""

    var a: List[Float32]
    var left: List[Int]
    var right: List[Int]

    def __init__(out self, left_rows: Int, right_rows: Int):
        """Picks a random signal for every row."""
        seed(0)
        self.left = [Int(random_ui64(0, SIGNALS - 1)) for _ in range(left_rows)]
        self.right = [Int(random_ui64(0, SIGNALS - 1)) for _ in range(right_rows)]
        self.a = add_noise(self.left, 1)

    def read_b(self, tile: Tile) -> List[Float32]:
        """Measures some rows of `B`, the same ones every time."""
        return add_noise(Span(self.right)[tile.start : tile.stop], 2 + tile.start)

    def multiply_signals(self, row: Int, column: Int) -> Float64:
        """Computes one entry of `C` without noise."""
        return Float64(self.left[row] == self.right[column])

    def sum_squares(self) -> Float64:
        """Adds up the squares of all entries of `C` without noise."""
        var measurements = List[Int](length=SIGNALS, fill=0)
        for signal in self.right:
            measurements[signal] += 1
        var sum = 0
        for signal in self.left:
            sum += measurements[signal]
        return Float64(sum)


@fieldwise_init
struct Way(Copyable, Movable):
    """One way to multiply, and what is known about its product."""

    var name: String
    var types: String
    """Types of the rows, and of the sums."""
    var entries: Int
    var squared_error: Float64
    """Over all entries, where missing ones count as zeros."""
    var bytes_for_c: Int
    var preparation_seconds: Float64
    """Time to build a graph, once for all products."""
    var seconds: Float64


def split_into_tiles(rows: Int) -> List[Tile]:
    """Splits the rows of `B`."""
    return [Tile(first, min(first + ROWS_PER_TILE, rows)) for first in range(0, rows, ROWS_PER_TILE)]


def add_noise(signals: Span[Int, _], seed: Int) -> List[Float32]:
    """Measures the signals, where number `i` is a one in column `i`, as the noise is the same in all directions."""
    var measurements = List[Float32](unsafe_uninit_length=len(signals) * COLUMNS)
    var random = NormalRandom(seed=UInt64(seed))
    for place in range(0, len(measurements), 8):
        var noise = random.step_normal(mean=0, stddev=Float32(sqrt(NOISE / COLUMNS)))
        measurements.unsafe_ptr().unsafe_offset(place).unsafe_store(noise)
    for row in range(len(signals)):
        measurements[row * COLUMNS + signals[row]] += 1
    return measurements^


def narrow[dtype: DType](rows: List[Float32]) -> List[Scalar[dtype]]:
    """Rounds rows to 16 bits."""
    return [number.cast[dtype]() for number in rows]


def multiply_with_max(inputs: Inputs) raises -> Way:
    """Computes every entry in `f32`."""
    var context = DeviceContext.cpu()
    var rows = len(inputs.left)
    var a = TileTensor(Span(inputs.a), row_major(rows, COLUMNS))
    var squared_error, seconds = Float64(0), Float64(0)
    for tile in split_into_tiles(len(inputs.right)):
        var columns = tile.stop - tile.start
        var b = inputs.read_b(tile)
        var c = List[Float32](unsafe_uninit_length=rows * columns)
        var fastest = Float64.max
        for _ in range(TIMING_ROUNDS):
            var start = perf_counter()
            matmul[transpose_b=True](
                TileTensor(Span(c), row_major(rows, columns)),
                a,
                TileTensor(Span(b), row_major(columns, COLUMNS)),
                context,
            )
            context.synchronize()
            fastest = min(fastest, perf_counter() - start)
        seconds += fastest
        for row in range(rows):
            for column in range(columns):
                var clean = inputs.multiply_signals(row, tile.start + column)
                squared_error += (Float64(c[row * columns + column]) - clean) ** 2
    var entries = rows * len(inputs.right)
    return Way("MAX", "f32 → f32", entries, squared_error, entries * size_of[Float32](), 0, seconds)


def build_graph[
    dtype: DType
](inputs: Inputs, library: Library, executor: Executor) raises -> Tuple[DenseIndex, Float64]:
    """Links every row of `B` to others with large products, and returns the seconds it took."""
    var index = DenseIndex.init_ram(library, DenseOptions(COLUMNS, DenseMetric.INNER, ScalarKind.of[dtype]()))
    var seconds = Float64(0)
    for tile in split_into_tiles(len(inputs.right)):
        var keys = [Key(integer=UInt64(row)) for row in range(tile.start, tile.stop)]
        var rows = narrow[dtype](inputs.read_b(tile))
        var start = perf_counter()
        index.on(executor).insert(keys, RowsView.of(rows, COLUMNS))
        seconds += perf_counter() - start
    return index^, seconds


def walk_graph[
    dtype: DType
](inputs: Inputs, index: DenseIndex, build_seconds: Float64, expansion: Int, executor: Executor) raises -> Way:
    """Computes the entries that walks visit, in `f32`, though USearch returns them in `f64`."""
    var a = narrow[dtype](inputs.a)
    var arena = Arena(executor)
    var config = DenseMultiplyConfig(expansion_factor=expansion)
    var seconds = Float64.max
    for _ in range(TIMING_ROUNDS - 1):
        var start = perf_counter()
        _ = index.on(executor).multiply(RowsView.of(a, COLUMNS), arena, config)
        seconds = min(seconds, perf_counter() - start)
    var start = perf_counter()
    var c = index.on(executor).multiply(RowsView.of(a, COLUMNS), arena, config)
    seconds = min(seconds, perf_counter() - start)

    var offsets = c.offsets()
    var columns = c.keys()
    var values = c.scores()
    var squared_error = inputs.sum_squares()
    for row in range(len(inputs.left)):
        for entry in range(Int(offsets[row]), Int(offsets[row + 1])):
            var clean = inputs.multiply_signals(row, Int(columns[entry].as_integer().value()))
            squared_error += (values[entry] - clean) ** 2 - clean**2
    var bytes_for_c = len(offsets) * size_of[UInt64]() + len(columns) * (size_of[Key]() + size_of[Float64]())
    var types = String(t"{'f16' if dtype == DType.float16 else 'bf16'} → f32")
    return Way(
        String(t"USearch, walk {expansion}"), types, len(columns), squared_error, bytes_for_c, build_seconds, seconds
    )


def build_and_walk_graph[
    dtype: DType
](inputs: Inputs, expansions: List[Int], library: Library, executor: Executor, mut ways: List[Way]) raises:
    """Adds walks of all lengths over one graph."""
    var index, seconds = build_graph[dtype](inputs, library, executor)
    for expansion in expansions:
        ways.append(walk_graph[dtype](inputs, index, seconds, expansion, executor))


def parse_whole(flag: String, value: String, least: Int = 1) raises -> Int:
    """Reads a whole number that isn't below `least`."""
    if not value.is_ascii_digit() or Int(value) < least:
        raise Error(t"{flag} needs whole numbers from {least}, not '{value}'")
    return Int(value)


def compare_ways(arguments: List[String]) raises:
    """Compares every way to multiply with the right product."""
    var left_rows, right_rows, threads = 1_000, 1_000_000, 0
    var dtypes: List[String] = ["f16", "bf16"]
    var expansions: List[Int] = [64, 256, 1024]
    var position = 0
    while position < len(arguments):
        var flag = arguments[position]
        var values = List[String]()
        position += 1
        while position < len(arguments) and not arguments[position].startswith("--"):
            values.append(arguments[position])
            position += 1
        var value = String(" ").join(values)
        if flag == "--left-rows":
            left_rows = parse_whole(flag, value)
        elif flag == "--right-rows":
            right_rows = parse_whole(flag, value)
        elif flag == "--dtype":
            dtypes = values^
        elif flag == "--expansion":
            expansions = [parse_whole(flag, String(length)) for length in value.split(",")]
        elif flag == "--threads":
            threads = parse_whole(flag, value, least=0)
        else:
            raise Error(t"Unknown option: {flag}")
    for dtype in dtypes:
        if dtype != "f16" and dtype != "bf16":
            raise Error(t"--dtype must be f16 or bf16, not '{dtype}'")

    var inputs = Inputs(left_rows, right_rows)
    var ways: List[Way] = [multiply_with_max(inputs)]
    var library = Library()
    var executor = Executor.for_ram(library, threads=threads)
    for dtype in dtypes:
        if dtype == "f16":
            build_and_walk_graph[DType.float16](inputs, expansions, library, executor, ways)
        else:
            build_and_walk_graph[DType.bfloat16](inputs, expansions, library, executor, ways)

    var entries = Float64(left_rows * right_rows)
    print("Way                 Types       Entries/row  Without noise   C, MB  Prepared, s   Rows/s")
    print("Only zeros", String(round(sqrt(inputs.sum_squares() / entries), 4)).ascii_rjust(47))
    for way in ways:
        print(
            way.name.ascii_ljust(20),
            way.types,
            String(way.entries // left_rows).ascii_rjust(23 - way.types.count_codepoints()),
            String(round(sqrt(way.squared_error / entries), 4)).ascii_rjust(15),
            String(way.bytes_for_c // 1_000_000).ascii_rjust(8),
            String(round(way.preparation_seconds, 2)).ascii_rjust(13),
            String(Int(Float64(left_rows) / way.seconds)).ascii_rjust(9),
            sep="",
        )


def main():
    var arguments = [String(argument) for argument in argv()[1:]]
    if "--help" in arguments:
        print(USAGE)
        return
    try:
        compare_ways(arguments)
    except error:
        print(error, file=stderr)
        exit(1)
