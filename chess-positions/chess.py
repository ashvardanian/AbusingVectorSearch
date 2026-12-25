"""Find chess puzzles that need the same tactic as a given position.

A position becomes 768 bits, one per square for each of the 12 kinds of pieces, turned so that the side to move plays
up the board. A color-flipped position is then the same position, and the libraries split the work:

- Pandas reads the puzzles, a whole column at a time.
- Numba compiles bit tricks that turn FEN into bits, play the opening mistake and find all attacked squares at once.
- NumKong holds the bits in tensors, which Numba fills and USearch reads without copies.
- USearch walks a graph over the bits by the Jaccard distance, or scans them all.

Two sets of bits compete, neither seeing the themes that Lichess gave the puzzles:

- Piece overlap, the baseline: the squares the pieces stand on.
- Attack overlap: the squares the pieces attack or defend.

Expects the CC0 puzzles of Lichess, about 1.2 GB once unpacked with `zstd -d`: https://database.lichess.org/#puzzles

    uv run chess.py
    uv run chess.py --metric attack-overlap --count 200000

File: chess-positions/chess.py
Author: Ash Vardanian
Date: December 23, 2026
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from enum import Enum, IntEnum
from time import perf_counter
from typing import NamedTuple, cast

import numba as nb
import numkong as nk
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from usearch import DenseIndex, DenseMetric, Executor, Scalar, Traversal
from usearch.keys import keys_to_integers


class Metric(Enum):
    """Which bits the Jaccard distance compares: the squares that pieces stand on, or those they attack or defend."""

    PIECE_OVERLAP = "piece-overlap"
    ATTACK_OVERLAP = "attack-overlap"


class Side(IntEnum):
    """Whose move it was, as Numba needs integers."""

    WHITE = 0
    BLACK = 1


type Bitboards = NDArray[np.uint64]
"""A row per position and a column per entry of `PIECE_LETTERS`, with A1 in the lowest bit and H8 in the highest."""

PIECE_LETTERS = "PNBRQKpnbrqk"
"""Pieces of the side to move, then of its opponent, as FEN spells them."""

NOT_FILE_A, NOT_FILE_H = np.uint64(0xFEFEFEFEFEFEFEFE), np.uint64(0x7F7F7F7F7F7F7F7F)
"""Squares where a step to the right or to the left can end."""

NOT_FILES_AB, NOT_FILES_GH = np.uint64(0xFCFCFCFCFCFCFCFC), np.uint64(0x3F3F3F3F3F3F3F3F)
"""Squares where a step over two files to the right or to the left can end."""

NOT_RANK_1, NOT_RANK_8 = np.uint64(0xFFFFFFFFFFFFFF00), np.uint64(0x00FFFFFFFFFFFFFF)
"""Squares where a step up or down can end."""

ROOK_STEPS = np.array([(8, NOT_RANK_1), (56, NOT_RANK_8), (1, NOT_FILE_A), (63, NOT_FILE_H)], dtype=np.uint64)
"""Steps of a rook, as bits to rotate a board by, and squares where they can end."""

BISHOP_STEPS = np.array(
    [
        (9, NOT_RANK_1 & NOT_FILE_A),
        (7, NOT_RANK_1 & NOT_FILE_H),
        (57, NOT_RANK_8 & NOT_FILE_A),
        (55, NOT_RANK_8 & NOT_FILE_H),
    ],
    dtype=np.uint64,
)
"""Steps of a bishop."""

LOWEST_BIT = np.uint64(1)
"""A bit to shift, as Python's own integers are signed in Numba."""

NON_TACTICAL_THEMES = [
    *("oneMove", "short", "long", "veryLong", "advantage", "crushing", "equality", "opening", "middlegame", "endgame"),
    *("pawnEndgame", "knightEndgame", "bishopEndgame", "rookEndgame", "queenEndgame", "queenRookEndgame"),
    *("mate", "mateIn1", "mateIn2", "mateIn3", "mateIn4", "mateIn5", "master", "superGM", "masterVsMaster"),
]
"""Themes describing the length, phase, outcome or origin of a puzzle, rather than its tactic."""

NEIGHBORS_PER_QUERY = 10
"""How many neighbors of every query are scored."""

GRAPH_CONNECTIVITY = 32
"""How many neighbors the graph links every board to."""

GRAPH_EXPANSION = 128
"""How many candidates the graph picks those neighbors from."""


class Puzzles(NamedTuple):
    """Puzzles as columns, with a row per puzzle in each."""

    table: pd.DataFrame
    pieces: nk.Tensor
    attacks: nk.Tensor
    tactics: NDArray[np.bool_]
    games: NDArray[np.bytes_]


class Ranking(NamedTuple):
    """One way to pick the neighbors of every query."""

    name: str
    neighbors: NDArray[np.intp]
    recall: float
    search_seconds: float


COLUMN_BY_LETTER = np.array([max(PIECE_LETTERS.find(chr(letter)), 0) for letter in range(256)])
"""Column of a bitboard for every letter of FEN."""

PIECES_BY_LETTER = np.array([chr(letter) in PIECE_LETTERS for letter in range(256)], dtype=np.uint64)
"""One for the letters of FEN that put a piece on the board, and zero for the others."""

SQUARES_BY_LETTER = np.array(
    [int(chr(letter)) if chr(letter) in "12345678" else chr(letter) in PIECE_LETTERS for letter in range(256)]
)
"""Squares that every letter of FEN moves on by."""


@nb.njit
def place_pieces(fen: NDArray[np.uint8], board: Bitboards) -> None:
    """Put the pieces on an empty board in the order of FEN, from A8 to H1, so with the ranks reversed."""
    square = 0
    for letter in fen:
        if letter == ord(" "):
            break
        board[COLUMN_BY_LETTER[letter]] |= PIECES_BY_LETTER[letter] << square
        square += SQUARES_BY_LETTER[letter]


@nb.njit
def play_move(move: NDArray[np.int64], board: Bitboards) -> Side:
    """Play a move like `e7e8q` on a board with reversed ranks, and tell whose move it was."""
    origin, target = (ord("8") - move[1]) * 8 + move[0] - ord("a"), (ord("8") - move[3]) * 8 + move[2] - ord("a")
    files, lifted, landed = move[2] - move[0], LOWEST_BIT << origin, LOWEST_BIT << target
    mover, captured = 0, False
    for column in range(len(board)):
        if board[column] & lifted:
            mover = column
        captured |= board[column] & landed != 0
        board[column] &= ~(lifted | landed)

    # A pawn changes files onto an empty square only by taking en passant
    if mover % 6 == PIECE_LETTERS.index("P") and files != 0 and not captured:
        board[(mover + 6) % 12] &= ~(LOWEST_BIT << (origin + files))
    if mover % 6 == PIECE_LETTERS.index("K") and abs(files) == 2:
        board[mover - 2] ^= LOWEST_BIT << (origin + (3 if files > 0 else -4)) | LOWEST_BIT << (origin + files // 2)
    board[mover + COLUMN_BY_LETTER[move[4]] - 6 if move[4] > ord(" ") else mover] |= landed
    return Side.WHITE if mover < 6 else Side.BLACK


@nb.njit
def rotate_board(squares: np.uint64, bits: np.uint64) -> np.uint64:
    """Shift a bitboard up, bringing what leaves the 8th rank back at the 1st."""
    return squares << bits | squares >> (np.uint64(64) - bits)


@nb.njit
def reverse_ranks(squares: np.uint64) -> np.uint64:
    """Swap neighboring ranks, one byte each, then pairs of them, then halves of the board.

    See https://www.chessprogramming.org/Flipping_Mirroring_and_Rotating
    """
    odd, low = np.uint64(0x00FF00FF00FF00FF), np.uint64(0x0000FFFF0000FFFF)
    squares = squares >> 8 & odd | (squares & odd) << 8
    squares = squares >> 16 & low | (squares & low) << 16
    return squares >> 32 | squares << 32


@nb.njit
def slide_pieces(sliders: np.uint64, free: np.uint64, shift: np.uint64, landings: np.uint64) -> np.uint64:
    """Mark all squares on the way of all sliders, up to the first piece, by moving 1, 2 and 4 squares at once.

    See https://www.chessprogramming.org/Kogge-Stone_Algorithm
    """
    free &= landings
    for doubling in range(3):
        bits = shift << doubling & np.uint64(63)
        sliders |= free & rotate_board(sliders, bits)
        free &= rotate_board(free, bits)
    return rotate_board(sliders, shift) & landings


@nb.njit
def mark_attacks(board: Bitboards, attacks: Bitboards) -> None:
    """Add every square that each kind of piece attacks or defends to empty bitboards.

    See https://www.chessprogramming.org/Knight_Pattern
    """
    occupied = np.uint64(0)
    for squares in board:
        occupied |= squares
    attacks[0] = board[0] << 9 & NOT_FILE_A | board[0] << 7 & NOT_FILE_H
    attacks[6] = board[6] >> 7 & NOT_FILE_A | board[6] >> 9 & NOT_FILE_H
    for side in (0, 6):
        knights, kings = board[side + 1], board[side + 5]
        near = knights << 1 & NOT_FILE_A | knights >> 1 & NOT_FILE_H
        far = knights << 2 & NOT_FILES_AB | knights >> 2 & NOT_FILES_GH
        attacks[side + 1] = near << 16 | near >> 16 | far << 8 | far >> 8
        beside = kings << 1 & NOT_FILE_A | kings >> 1 & NOT_FILE_H
        attacks[side + 5] = beside | (beside | kings) << 8 | (beside | kings) >> 8
        for slider, steps in ((3, ROOK_STEPS), (2, BISHOP_STEPS)):
            for shift, landings in steps:
                for column in (side + slider, side + 4):
                    attacks[column] |= slide_pieces(board[column], ~occupied, shift, landings)


@nb.njit(parallel=True, cache=True)
def decode_positions(fens: NDArray[np.uint8], moves: NDArray[np.uint8], boards: Bitboards, attacks: Bitboards) -> None:
    """Fill empty boards with the positions after a move, turned to the side to move, and with what they attack."""
    for row in nb.prange(len(fens)):
        board = boards[row]
        place_pieces(fens[row], board)
        if play_move(moves[row].astype(np.int64), board) == Side.WHITE:
            # Black already plays up, and only has to come first
            for column in range(6):
                board[column], board[column + 6] = board[column + 6], board[column]
        else:
            for column in range(12):
                board[column] = reverse_ranks(board[column])
        mark_attacks(board, attacks[row])


def bitboards_of(bits: nk.Tensor) -> Bitboards:
    """View the memory of a tensor as 64-bit integers."""
    return np.asarray(bits).view(np.uint64)


def bytes_of(texts: ArrayLike) -> NDArray[np.uint8]:
    """Return a row of characters per text, with zeros after the shorter ones."""
    packed = np.array(texts, dtype="S")
    return packed.view(np.uint8).reshape(len(packed), -1)


def load_puzzles(path: str, count: int) -> Puzzles:
    """Read the first puzzles of the file, which random identifiers keep in a random order."""
    table = pd.read_csv(path, nrows=count, usecols=["PuzzleId", "FEN", "Moves", "Themes", "GameUrl"])
    pieces, attacks = (nk.zeros((len(table), len(PIECE_LETTERS) * 64), dtype="uint1") for _ in range(2))
    decode_positions(
        bytes_of(table["FEN"]), bytes_of(table["Moves"].str[:5]), bitboards_of(pieces), bitboards_of(attacks)
    )

    combinations, themes = pd.factorize(table["Themes"].fillna(""))
    flags = pd.Series(themes).str.get_dummies(" ").drop(columns=NON_TACTICAL_THEMES, errors="ignore")
    # Older links have no folder in front of the game
    games = table["GameUrl"].str.extract(r"lichess\.org/(?:game/)?(\w{8})", expand=False)
    return Puzzles(table, pieces, attacks, flags.to_numpy(np.bool_)[combinations], games.to_numpy().astype("S8"))


def copy_puzzles(puzzles: Puzzles, rows: NDArray[np.intp]) -> Puzzles:
    """Copy some of the puzzles."""
    pieces, attacks = (
        nk.empty((len(rows), bits.shape[1]), dtype="uint1") for bits in (puzzles.pieces, puzzles.attacks)
    )
    for bits, taken in ((puzzles.pieces, pieces), (puzzles.attacks, attacks)):
        np.take(bitboards_of(bits), rows, axis=0, out=bitboards_of(taken))
    return Puzzles(puzzles.table.iloc[rows], pieces, attacks, puzzles.tactics[rows], puzzles.games[rows])


def split_queries_from_puzzles(puzzles: Puzzles, count: int, queries: int) -> tuple[Puzzles, Puzzles]:
    """Separate the indexed puzzles from the queries, the first ones after them that need a tactic."""
    rows = count + np.flatnonzero(puzzles.tactics[count:].any(axis=1))[:queries]
    if len(rows) != queries:
        raise SystemExit("The file has too few puzzles")
    pieces, attacks = (cast("nk.Tensor", bits[:count]) for bits in (puzzles.pieces, puzzles.attacks))
    indexed = Puzzles(puzzles.table.iloc[:count], pieces, attacks, puzzles.tactics[:count], puzzles.games[:count])
    return indexed, copy_puzzles(puzzles, rows)


def places_from_other_games(puzzles: Puzzles, queries: Puzzles, rows: NDArray[np.intp]) -> NDArray[np.intp]:
    """Return the places of the first neighbors in every row that come from other games than the query."""
    same = puzzles.games[rows] == queries.games[:, None]
    if (~same).sum(axis=1).min() < NEIGHBORS_PER_QUERY:
        raise SystemExit("Too many puzzles come from the game of a query")
    return np.argsort(same, axis=1, stable=True)[:, :NEIGHBORS_PER_QUERY]


def rank_puzzles_by_overlap(
    metric: Metric, puzzles: Puzzles, queries: Puzzles, expansion: int, executor: Executor
) -> list[Ranking]:
    """Index all puzzles, and rank them for every query by a scan and by the graph."""
    boards, wanted = (part.pieces if metric == Metric.PIECE_OVERLAP else part.attacks for part in (puzzles, queries))
    index = DenseIndex.init_ram(
        dimensions=boards.shape[1],
        metric=DenseMetric.JACCARD,
        quantization=Scalar.U1X8,
        connectivity=GRAPH_CONNECTIVITY,
    )
    start = perf_counter()
    index.reserve(len(boards))
    index.on(executor).insert(np.arange(len(boards)), boards, dtype=Scalar.U1X8, expansion_factor=GRAPH_EXPANSION)
    name = metric.value.replace("-", " ")
    print(f"{name}: linked all puzzles in {perf_counter() - start:.1f} s")

    def search_other_games(traversal: Traversal) -> tuple[NDArray[np.intp], NDArray[np.float32], float]:
        start = perf_counter()
        matches = index.on(executor).search(
            wanted, expansion, dtype=Scalar.U1X8, expansion_factor=expansion, traversal=traversal
        )
        seconds = perf_counter() - start
        if np.asarray(matches.counts).min() < expansion:
            raise SystemExit(f"The {traversal.name.lower()} found too few puzzles")
        rows = keys_to_integers(matches.keys).astype(np.intp)
        places = places_from_other_games(puzzles, queries, rows)
        distances = np.take_along_axis(np.asarray(matches.distances), places, axis=1)
        return np.take_along_axis(rows, places, axis=1), distances, seconds

    exact, exact_distances, scan_seconds = search_other_games(Traversal.SCAN)
    walked, walked_distances, walk_seconds = search_other_games(Traversal.WALK)
    # Many puzzles are equally far, so any one as close as the last exact neighbor counts
    recall = float((walked_distances <= exact_distances[:, -1:]).mean())
    return [
        Ranking(f"{name}, exact scan", exact, 1.0, scan_seconds),
        Ranking(f"{name}, graph walk", walked, recall, walk_seconds),
    ]


def rank_puzzles_randomly(puzzles: Puzzles, queries: Puzzles) -> Ranking:
    """Draw puzzles from other games for every query."""
    rows = np.random.default_rng(0).integers(len(puzzles.table), size=(len(queries.table), 2 * NEIGHBORS_PER_QUERY))
    places = places_from_other_games(puzzles, queries, rows)
    return Ranking("random pairs", np.take_along_axis(rows, places, axis=1), 0.0, 0.0)


def shares_of_same_tactic(puzzles: Puzzles, queries: Puzzles, neighbors: NDArray[np.intp]) -> NDArray[np.float64]:
    """Return the share of the neighbors of every query having a tactic in common with it."""
    return (puzzles.tactics[neighbors] & queries.tactics[:, None]).any(axis=2).mean(axis=1)


def print_tactic_scores(puzzles: Puzzles, queries: Puzzles, rankings: list[Ranking]) -> None:
    """Print how often neighbors share a tactic, and the gain over the first metric, query by query."""
    baseline = shares_of_same_tactic(puzzles, queries, rankings[0].neighbors)
    print(f"\n{'10 nearest':<26} {'Same tactic':>13} {'Over baseline':>16} {'Recall@10':>10} {'Search':>8}")
    for name, neighbors, recall, seconds in [rank_puzzles_randomly(puzzles, queries), *rankings]:
        shares = shares_of_same_tactic(puzzles, queries, neighbors)
        gains = shares - baseline
        share_error, gain_error = (values.std() / len(values) ** 0.5 for values in (shares, gains))
        print(
            f"{name:<26} {shares.mean():6.1%} ± {share_error * 100:.1f} "
            f"{gains.mean() * 100:+10.1f} ± {gain_error * 100:.1f} {recall:10.1%} {seconds:6.2f} s"
        )


def spell_board_rank(board: Bitboards, rank: int) -> str:
    """Spell one rank of a board, with the pieces of the side to move in capitals."""
    squares = range(rank * 8, rank * 8 + 8)
    return " ".join(
        next((piece for piece, bits in zip(PIECE_LETTERS, board, strict=True) if int(bits) >> square & 1), ".")
        for square in squares
    )


def print_example(puzzles: Puzzles, queries: Puzzles, last: Ranking) -> None:
    """Print a query next to its nearest puzzle, the first pair sharing a tactic."""
    nearest = last.neighbors[:, 0]
    row = int((puzzles.tactics[nearest] & queries.tactics).any(axis=1).argmax())
    match = int(nearest[row])
    print(f"\nThe first query sharing a tactic with its nearest puzzle by {last.name}.")
    print(f"Capitals are to move, up the board:\n\n    {'Query':<22}Nearest")
    asked, found = bitboards_of(queries.pieces)[row], bitboards_of(puzzles.pieces)[match]
    for rank in reversed(range(8)):
        print(f"  {rank + 1} {spell_board_rank(asked, rank)}     {rank + 1} {spell_board_rank(found, rank)}")
    print("    a b c d e f g h       a b c d e f g h\n")
    for puzzle in (queries.table.iloc[row], puzzles.table.iloc[match]):
        print(f"  https://lichess.org/training/{puzzle['PuzzleId']}: {puzzle['Themes']}")


def parse_metrics(names: str) -> list[Metric]:
    """Read the names of metrics, separated by commas."""
    return [Metric(name) for name in names.split(",")]


def main() -> None:
    """Compare the metrics on puzzles that aren't indexed."""
    parser = ArgumentParser(
        description="Find chess puzzles that need the same tactic", formatter_class=ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--puzzles", default="lichess_db_puzzle.csv", help="CSV file with Lichess puzzles")
    parser.add_argument("--count", type=int, default=1_000_000, help="Puzzles to index")
    parser.add_argument(
        "--queries", type=int, default=2_000, help="Held-out puzzles to search for, following the indexed ones"
    )
    parser.add_argument(
        "--metric",
        type=parse_metrics,
        default="piece-overlap,attack-overlap",
        help="Metrics, baseline first: piece-overlap, attack-overlap",
    )
    parser.add_argument("--expansion", type=int, default=512, help="Puzzles a search keeps in sight per query")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, or 0 for all cores")
    arguments = parser.parse_args()
    if not NEIGHBORS_PER_QUERY <= arguments.expansion <= arguments.count:
        parser.error(f"--expansion must be at least {NEIGHBORS_PER_QUERY}, and at most --count")
    if arguments.queries < 1 or arguments.threads < 0:
        parser.error("Expected at least one query and no negative threads")

    if arguments.threads:
        nb.set_num_threads(arguments.threads)
    # Some puzzles after the indexed ones have no tactic, so read more than needed
    everything = load_puzzles(arguments.puzzles, arguments.count + 4 * arguments.queries)
    puzzles, queries = split_queries_from_puzzles(everything, arguments.count, arguments.queries)
    print(f"Searching {len(puzzles.table)} puzzles for {len(queries.table)} held-out ones")
    with Executor.for_ram(threads=arguments.threads) as executor:
        rankings = [
            ranking
            for metric in arguments.metric
            for ranking in rank_puzzles_by_overlap(metric, puzzles, queries, arguments.expansion, executor)
        ]
    print_tactic_scores(puzzles, queries, rankings)
    print_example(puzzles, queries, rankings[-2])


if __name__ == "__main__":
    main()
