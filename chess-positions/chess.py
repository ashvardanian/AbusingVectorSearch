"""Find chess puzzles that need the same tactic as a given position.

A position becomes 768 bits, one per square for each of the 12 kinds of pieces, turned so that the side to move plays
up the board. A color-flipped position is then the same position, and the libraries split the work:

- Pandas and NumPy read the puzzles, play the opening mistake and pack the boards, a whole column at a time.
- USearch walks a graph over the bits by the Jaccard distance, or scans them all.

Two sets of bits compete, neither seeing the themes that Lichess gave the puzzles:

- `jaccard`, the baseline: the squares the pieces stand on.
- `attacks`: the squares the pieces attack or defend.

Expects the CC0 puzzles of Lichess, about 1.2 GB once unpacked with `zstd -d`: https://database.lichess.org/#puzzles

File: chess-positions/chess.py
Author: Ash Vardanian
Date: December 23, 2026
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from time import perf_counter
from typing import Literal, NamedTuple, get_args

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from usearch import DenseIndex, DenseMetric, Executor, Scalar, Traversal
from usearch.keys import keys_to_integers


Metric = Literal["jaccard", "attacks"]
"""Which bits the Jaccard distance compares: the occupied squares or the attacked ones."""

type Bitboards = NDArray[np.uint64]
"""A row per position and a column per entry of `PIECES`, with square A1 in the lowest bit and H8 in the highest."""

PIECES = "PNBRQKpnbrqk"
"""Pieces of the side to move, then of its opponent, as FEN spells them."""

EMPTY = ord(".")
"""Marks the squares without pieces."""

UPPER, LOWER = 0xDF, 0x20
"""Bits that every capital letter has, and the one that only small letters do."""

STRAIGHT = [(1, 0), (-1, 0), (0, 1), (0, -1)]
"""Steps of a rook, as ranks and files."""

DIAGONAL = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
"""Steps of a bishop, the first two being the captures of a pawn that moves up."""

JUMPS = [(1, 2), (1, -2), (-1, 2), (-1, -2), (2, 1), (2, -1), (-2, 1), (-2, -1)]
"""Steps of a knight."""

MOVES = {
    "P": (DIAGONAL[:2], 1),
    "p": (DIAGONAL[2:], 1),
    "n": (JUMPS, 1),
    "b": (DIAGONAL, 7),
    "r": (STRAIGHT, 7),
    "q": (STRAIGHT + DIAGONAL, 7),
    "k": (STRAIGHT + DIAGONAL, 1),
}
"""Steps of every piece, and how many times it can repeat them."""

IGNORED_THEMES = [
    *("oneMove", "short", "long", "veryLong", "advantage", "crushing", "equality", "opening", "middlegame", "endgame"),
    *("pawnEndgame", "knightEndgame", "bishopEndgame", "rookEndgame", "queenEndgame", "queenRookEndgame"),
    *("mate", "mateIn1", "mateIn2", "mateIn3", "mateIn4", "mateIn5", "master", "superGM", "masterVsMaster"),
]
"""Themes describing the length, phase, outcome or origin of a puzzle, rather than its tactic."""

NEIGHBORS = 10
"""How many neighbors of every query are scored."""

CANDIDATES = 128
"""How many candidates a search keeps, sparing some for the puzzles from the game of the query."""


class Puzzles(NamedTuple):
    """Puzzles as columns, with a row per puzzle in each."""

    table: pd.DataFrame
    pieces: Bitboards
    attacks: Bitboards
    tactics: NDArray[np.bool_]
    games: NDArray[np.bytes_]

    def take(self, rows: slice | NDArray[np.intp]) -> "Puzzles":
        """Return some of the puzzles."""
        return Puzzles(
            self.table.iloc[rows], self.pieces[rows], self.attacks[rows], self.tactics[rows], self.games[rows]
        )


class Ranking(NamedTuple):
    """One way to pick the neighbors of every query."""

    name: str
    neighbors: NDArray[np.intp]
    recall: float


def letters_of(texts: pd.Series) -> NDArray[np.uint8]:
    """Return a row of characters per text, all being equally long."""
    return np.frombuffer(bytearray("".join(texts), "ascii"), dtype=np.uint8).reshape(len(texts), -1)


def play(squares: NDArray[np.uint8], moves: pd.Series) -> None:
    """Play a move like `e7e8q` on every board."""
    letters = letters_of(moves.str[:4]).astype(np.intp)
    origins = (letters[:, 1] - ord("1")) * 8 + letters[:, 0] - ord("a")
    targets = (letters[:, 3] - ord("1")) * 8 + letters[:, 2] - ord("a")
    files, boards = letters[:, 2] - letters[:, 0], np.arange(len(squares))
    movers = squares[boards, origins]
    types = movers & UPPER

    # A pawn changes files onto an empty square only by taking en passant
    passing = np.flatnonzero((types == ord("P")) & (files != 0) & (squares[boards, targets] == EMPTY))
    squares[passing, (origins + files)[passing]] = EMPTY
    castling = np.flatnonzero((types == ord("K")) & (np.abs(files) == 2))
    rooks = (origins + np.where(files > 0, 3, -4))[castling]
    squares[castling, (origins + files // 2)[castling]] = squares[castling, rooks]
    squares[castling, rooks] = EMPTY

    promoting = np.flatnonzero(moves.str.len() == 5)
    if len(promoting):
        promoted = letters_of(moves.iloc[promoting].str[4])[:, 0]
        movers[promoting] = promoted & UPPER | movers[promoting] & LOWER
    squares[boards, origins] = EMPTY
    squares[boards, targets] = movers


def turn(squares: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Swap the colors and turn the boards around, so that Black plays up."""
    turned = squares.reshape(-1, 8, 8)[:, ::-1].reshape(-1, 64)
    return np.where(turned == EMPTY, turned, turned ^ LOWER)


def bitboards_of(squares: NDArray[np.uint8]) -> Bitboards:
    """Pack the squares of every kind of piece."""
    boards = np.empty((len(squares), len(PIECES)), dtype=np.uint64)
    for column, piece in enumerate(PIECES):
        boards[:, column] = np.packbits(squares == ord(piece), axis=1, bitorder="little").view("<u8")[:, 0]
    return boards


def attacks_of(boards: Bitboards) -> Bitboards:
    """Mark every square that each kind of piece attacks or defends, up to the first piece in the way."""
    empty = ~np.bitwise_or.reduce(boards, axis=1)
    attacks = np.zeros_like(boards)
    for column, piece in enumerate(PIECES):
        steps, repeats = MOVES.get(piece) or MOVES[piece.lower()]
        for ranks, files in steps:
            # Steps to the side must not wrap around the edge of the board
            landing = np.uint64(sum(0x0101010101010101 << file for file in range(8) if 0 <= file - files < 8))
            shift = ranks * 8 + files
            front = boards[:, column]
            for _ in range(repeats):
                front = (front << shift if shift > 0 else front >> -shift) & landing
                attacks[:, column] |= front
                front &= empty
    return attacks


def load_puzzles(path: str, count: int) -> Puzzles:
    """Read the first puzzles of the file, which random identifiers keep in a random order."""
    table = pd.read_csv(path, nrows=count, usecols=["PuzzleId", "FEN", "Moves", "Themes", "GameUrl"])
    positions = table["FEN"].str.split(" ", n=2, expand=True)
    moves = table["Moves"].str.split(" ", n=2, expand=True)

    # FEN starts from the 8th rank and counts empty squares
    spelled = str.maketrans({"/": ""} | {str(count): "." * count for count in range(1, 9)})
    squares = letters_of(positions[0].str.translate(spelled)).reshape(-1, 8, 8)[:, ::-1].reshape(-1, 64)
    # The position precedes the mistake of the opponent, so the solver is the other side
    play(squares, moves[0])
    turned = (positions[1] == "w").to_numpy()
    squares[turned] = turn(squares[turned])
    pieces = bitboards_of(squares)

    combinations, themes = pd.factorize(table["Themes"].fillna(""))
    flags = pd.Series(themes).str.get_dummies(" ").drop(columns=IGNORED_THEMES, errors="ignore")
    # Older links have no folder in front of the game
    games = table["GameUrl"].str.extract(r"lichess\.org/(?:game/)?(\w{8})", expand=False)
    return Puzzles(
        table, pieces, attacks_of(pieces), flags.to_numpy(np.bool_)[combinations], games.to_numpy().astype("S8")
    )


def split(puzzles: Puzzles, count: int, queries: int) -> tuple[Puzzles, Puzzles]:
    """Separate the indexed puzzles from the queries, the first ones after them that need a tactic."""
    rest = puzzles.take(slice(count, None))
    rows = np.flatnonzero(rest.tactics.any(axis=1))[:queries]
    if len(rows) != queries:
        raise SystemExit("The file has too few puzzles")
    return puzzles.take(slice(count)), rest.take(rows)


def from_other_games(puzzles: Puzzles, queries: Puzzles, rows: NDArray[np.intp]) -> NDArray[np.intp]:
    """Return the places of the first neighbors in every row that come from other games than the query."""
    same = puzzles.games[rows] == queries.games[:, None]
    if (~same).sum(axis=1).min() < NEIGHBORS:
        raise SystemExit("Too many puzzles come from the game of a query")
    return np.argsort(same, axis=1, stable=True)[:, :NEIGHBORS]


def rank_by(metric: Metric, puzzles: Puzzles, queries: Puzzles, executor: Executor) -> list[Ranking]:
    """Index all puzzles, and rank them for every query by a scan and by the graph."""
    boards, wanted = (part.pieces if metric == "jaccard" else part.attacks for part in (puzzles, queries))
    index = DenseIndex.init_ram(
        dimensions=boards.shape[1] * 64, metric=DenseMetric.JACCARD, quantization=Scalar.U1X8, connectivity=32
    )
    print(f"{metric}:")
    start = perf_counter()
    index.reserve(len(boards))
    index.on(executor).insert(
        np.arange(len(boards)), boards.view(np.uint8), dtype=Scalar.U1X8, expansion_factor=CANDIDATES
    )
    print(f"- Built a graph in {perf_counter() - start:.1f} s")

    rankings = []
    farthest = np.empty(0)
    for name, traversal in (("exact scan", Traversal.SCAN), ("graph", Traversal.WALK)):
        start = perf_counter()
        matches = index.on(executor).search(
            wanted.view(np.uint8), CANDIDATES, dtype=Scalar.U1X8, expansion_factor=CANDIDATES, traversal=traversal
        )
        print(f"- Finished the {name} for all queries in {perf_counter() - start:.2f} s")
        if np.asarray(matches.counts).min() < CANDIDATES:
            raise SystemExit(f"The {name} found too few puzzles")
        rows = keys_to_integers(matches.keys).astype(np.intp)
        places = from_other_games(puzzles, queries, rows)
        distances = np.take_along_axis(np.asarray(matches.distances), places, axis=1)
        if traversal == Traversal.SCAN:
            farthest = distances[:, -1:]
        # Many puzzles are equally far, so any one as close as the last exact neighbor counts
        recall = float((distances <= farthest).mean())
        rankings.append(Ranking(f"{metric}, {name}", np.take_along_axis(rows, places, axis=1), recall))
    return rankings


def rank_randomly(puzzles: Puzzles, queries: Puzzles) -> Ranking:
    """Draw puzzles from other games for every query."""
    rows = np.random.default_rng(0).integers(len(puzzles.table), size=(len(queries.table), CANDIDATES))
    places = from_other_games(puzzles, queries, rows)
    return Ranking("random pairs", np.take_along_axis(rows, places, axis=1), 0.0)


def shared_tactics(puzzles: Puzzles, queries: Puzzles, neighbors: NDArray[np.intp]) -> NDArray[np.float64]:
    """Return the share of the neighbors of every query having a tactic in common with it."""
    return (puzzles.tactics[neighbors] & queries.tactics[:, None]).any(axis=2).mean(axis=1)


def print_scores(puzzles: Puzzles, queries: Puzzles, rankings: list[Ranking]) -> None:
    """Print how often neighbors share a tactic, and the gain over the first metric, query by query."""
    baseline = shared_tactics(puzzles, queries, rankings[0].neighbors)
    print(f"\n{'10 nearest':<22} {'Same tactic':>13} {'Over baseline':>16} {'Recall@10':>10}")
    for name, neighbors, recall in [rank_randomly(puzzles, queries), *rankings]:
        shares = shared_tactics(puzzles, queries, neighbors)
        gains = shares - baseline
        share_error, gain_error = (values.std() / len(values) ** 0.5 for values in (shares, gains))
        print(
            f"{name:<22} {shares.mean():6.1%} ± {share_error * 100:.1f} "
            f"{gains.mean() * 100:+10.1f} ± {gain_error * 100:.1f} {recall:10.1%}"
        )


def rank_of(board: Bitboards, rank: int) -> str:
    """Spell one rank of a board, with the pieces of the side to move in capitals."""
    squares = range(rank * 8, rank * 8 + 8)
    return " ".join(
        next((piece for piece, bits in zip(PIECES, board, strict=True) if int(bits) >> square & 1), ".")
        for square in squares
    )


def print_example(puzzles: Puzzles, queries: Puzzles, last: Ranking) -> None:
    """Print a query next to its nearest puzzle, the first pair sharing a tactic."""
    nearest = last.neighbors[:, 0]
    row = int((puzzles.tactics[nearest] & queries.tactics).any(axis=1).argmax())
    match = int(nearest[row])
    print(f"\nThe first query sharing a tactic with its nearest puzzle by {last.name}.")
    print(f"Capitals are to move, up the board:\n\n    {'Query':<22}Nearest")
    for rank in reversed(range(8)):
        print(
            f"  {rank + 1} {rank_of(queries.pieces[row], rank)}     {rank + 1} {rank_of(puzzles.pieces[match], rank)}"
        )
    print("    a b c d e f g h       a b c d e f g h\n")
    for puzzle in (queries.table.iloc[row], puzzles.table.iloc[match]):
        print(f"  https://lichess.org/training/{puzzle['PuzzleId']}: {puzzle['Themes']}")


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
        nargs="+",
        choices=get_args(Metric),
        default=get_args(Metric),
        help="Metrics to compare, the first being the baseline",
    )
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, or 0 for all cores")
    arguments = parser.parse_args()
    if arguments.count < CANDIDATES or arguments.queries < 1 or arguments.threads < 0:
        parser.error(f"Expected at least {CANDIDATES} puzzles, one query and no negative threads")

    # Some puzzles after the indexed ones have no tactic, so read more than needed
    everything = load_puzzles(arguments.puzzles, arguments.count + 4 * arguments.queries)
    puzzles, queries = split(everything, arguments.count, arguments.queries)
    print(f"Searching {len(puzzles.table)} puzzles for {len(queries.table)} held-out ones")
    with Executor.for_ram(threads=arguments.threads) as executor:
        rankings = [ranking for metric in arguments.metric for ranking in rank_by(metric, puzzles, queries, executor)]
    print_scores(puzzles, queries, rankings)
    print_example(puzzles, queries, rankings[-2])


if __name__ == "__main__":
    main()
