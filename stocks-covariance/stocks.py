"""Expose the holdings of a portfolio that move as one, and the outside stocks that each of them shadows.

Covariance of raw prices favors expensive stocks, so four views of the same year compete on one score,
the share of the 10 closest stocks that come from the same industry:

- Centered prices, where an inner product is proportional to covariance.
- Centered daily returns of unit length, where an inner product is exactly correlation.
- The same returns without the average of all stocks, as on most days the whole market moves together.
- The ranks of those returns, from -128 on the worst day to 127 on the best, so a few wild days can't outweigh the rest.

One inner product serves them all. Both libraries store its inputs as `bfloat16`, and the 256 ranks exactly as `int8`:

- USearch walks a graph over the rows, scoring only a few of them per query.
- NumKong scores all pairs as one matrix product, which is the ground truth for USearch.
- NumPy partially sorts that product without copying it.

Some pairs match by luck, so the same pairs are measured again in the following year.
Stocks that move on the same day keep much of their correlation, while those that seem to follow others
1 to 5 days later lose it all, so treat delayed matches as noise.

Funds are left out, as a fund holding Apple tracks Apple by design, and similar funds would inflate the score.

Expects a `stocks` directory with one CSV of prices per ticker, and `equities.csv` with an industry per ticker:

- https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset
- https://github.com/JerBouma/FinanceDatabase/raw/main/compression/equities.bz2, unpacked with `bunzip2`

To walk the graph on an Apple GPU, build USearch with its Metal kernels:

    uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all stocks.py --device metal

File: stocks-covariance/stocks.py
Author: Ash Vardanian
Date: May 8, 2023
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numkong as nk
import numpy as np
import pandas as pd
import stringzilla as sz
from numpy.typing import NDArray
from usearch import Arena, DenseIndex, DenseMetric, Executor, Scalar
from usearch.keys import keys_to_integers


Device = Literal["cpu", "metal"]
"""Where USearch keeps and walks its graph."""

DAYS = 256
"""Trading days per window, about a year."""

MAX_DELAY = 5
"""Longest delay, in trading days, between a leader and its follower."""

LISTED_DAYS = 2 * DAYS + MAX_DELAY + 1
"""Trading days a company must be listed for, enough for returns over two delayed windows."""

COLUMNS = 7
"""Fields per line of a CSV: the date, 4 prices with the closing one last, the adjusted one and the volume."""

CALENDAR_TICKER = "AAPL"
"""Company whose trading days all others must share."""

FUND_NAME = r"\bFunds?\b"
"""Names of funds, which hold other companies."""

FUND_SUMMARY = r"\bis an? [^.]*(?:[Cc]losed?[- ][Ee]nd|[Mm]utual [Ff]und)"
"""Summaries of funds, like "is a closed-end management investment company"."""

NEIGHBORS = 10
"""Number of matches scored per ticker."""

SHADOWS = 4
"""Number of outside stocks named per holding."""

CONNECTIVITY = 64
"""Links per company in the graph, twice the default, to miss fewer neighbors."""

EXPANSION = 256
"""Candidates kept while walking the graph, also to miss fewer neighbors."""

BLOCK_ROWS = 256
"""Number of rows multiplied by all others at once, to never store all pairs."""


@dataclass
class Market:
    """Companies with an industry number each, and their closing prices as rows of one matrix."""

    companies: pd.Series
    dates: sz.Strings
    prices: NDArray[np.float32]


def count_matches(texts: pd.Series, pattern: str) -> NDArray[np.uintp]:
    """Count the matches of a pattern in every text."""
    counts = np.empty(len(texts), dtype=np.uintp)
    sz.RegexEngine(sz.Strings([pattern])).counts(sz.Strings(texts.tolist()), counts)
    return counts


def load_companies(equities: Path, stocks: Path) -> pd.Series:
    """Read the industry of every company with prices, leaving out funds and unlabeled securities."""
    if equities.suffix == ".bz2":
        raise ValueError(f"Unpack the table first: bunzip2 -c {equities} > equities.csv")
    columns = ["symbol", "name", "summary", "industry"]
    table = pd.read_csv(equities, usecols=columns, index_col="symbol", keep_default_na=False)
    table = table.loc[table.index.isin([path.stem for path in stocks.glob("*.csv")])].sort_index()
    is_fund = count_matches(table["name"], FUND_NAME) + count_matches(table["summary"], FUND_SUMMARY) > 0
    table = table.loc[~is_fund & table["industry"].ne("")]
    return pd.Series(pd.factorize(table["industry"])[0], index=table.index)


def read_closes(path: Path) -> tuple[sz.Strings, sz.Strings]:
    """Map a CSV into memory, and split its last dates and closing prices from the end."""
    text = sz.String(sz.File(str(path))).rstrip("\n")
    fields = text.rsplit_byteset(",\n", maxsplit=COLUMNS * LISTED_DAYS)[-COLUMNS * LISTED_DAYS :]
    return fields[::COLUMNS], fields[4::COLUMNS]


def load_market(stocks: Path, companies: pd.Series) -> Market:
    """Fill one matrix with the prices of all companies that traded on every listed day."""
    calendar, _ = read_closes(stocks / f"{CALENDAR_TICKER}.csv")
    prices = np.empty((len(companies), LISTED_DAYS), dtype=np.float32)
    is_listed = np.zeros(len(companies), dtype=np.bool_)
    count = 0
    for company, ticker in enumerate(companies.index):
        dates, closes = read_closes(stocks / f"{ticker}.csv")
        if not dates == calendar:  # noqa: SIM201
            continue
        row = prices[count]
        row[:] = np.fromiter(closes, dtype=np.float32, count=LISTED_DAYS)
        # A constant price has no correlation, and USearch can't rank the NaN it leads to
        is_listed[company] = (row > 0).all() and np.count_nonzero(row[1:] != row[:-1]) > LISTED_DAYS // 2
        count += is_listed[company]
    return Market(companies.loc[is_listed], calendar, prices[:count])


def center(rows: NDArray[np.float32]) -> None:
    """Subtract the mean of every row."""
    rows -= rows.mean(axis=1, keepdims=True)


def normalize(rows: NDArray[np.float32]) -> None:
    """Center every row and scale it to unit length, so that inner products become correlations."""
    center(rows)
    rows /= np.sqrt(np.einsum("ij,ij->i", rows, rows))[:, None]


def center_prices(prices: NDArray[np.float32], end: int, rows: NDArray[np.float32]) -> None:
    """Fill rows with the prices of the days before `end`, so that inner products follow covariance."""
    rows[:] = prices[:, end - DAYS : end]
    center(rows)


def normalize_returns(prices: NDArray[np.float32], end: int, rows: NDArray[np.float32]) -> None:
    """Fill rows with the daily returns before `end`, so that inner products are correlations."""
    np.divide(prices[:, end - DAYS : end], prices[:, end - DAYS - 1 : end - 1], out=rows)
    rows -= 1
    normalize(rows)


def remove_market(prices: NDArray[np.float32], end: int, rows: NDArray[np.float32]) -> None:
    """Fill rows with normalized returns, less what the average stock did on each day."""
    normalize_returns(prices, end, rows)
    rows -= rows.mean(axis=0)
    normalize(rows)


def narrow(rows: NDArray[np.float32]) -> nk.Tensor:
    """Round every number to `bfloat16`."""
    return nk.astype(rows, nk.bfloat16)


def rank(rows: NDArray[np.float32]) -> nk.Tensor:
    """Number the days of every row from its worst to its best, so that inner products follow rank correlation."""
    ranks = nk.empty(rows.shape, dtype="int8")
    days = np.argsort(rows, axis=1, stable=True)
    np.put_along_axis(np.asarray(ranks), days, np.arange(-128, 128, dtype=np.int8)[None], axis=1)
    return ranks


VIEWS: dict[str, tuple[Callable[..., None], Callable[[NDArray[np.float32]], nk.Tensor]]] = {
    "Covariance of prices": (center_prices, narrow),
    "Correlation of returns": (normalize_returns, narrow),
    "Correlation without the market": (remove_market, narrow),
    "Ranks without the market": (remove_market, rank),
}
"""Ways to turn the same year of prices into rows and to store them, with names for the table of scores."""


def create_index(device: Device, scalar: Scalar) -> DenseIndex:
    """Create an empty index of inner products in the memory of a device."""
    if device == "metal":
        return DenseIndex.init_vram(DAYS, DenseMetric.INNER, scalar, connectivity=CONNECTIVITY, devices=[0])
    return DenseIndex.init_ram(DAYS, DenseMetric.INNER, scalar, connectivity=CONNECTIVITY)


def build_index(rows: nk.Tensor, device: Device, executor: Executor) -> DenseIndex:
    """Index rows under their row numbers."""
    index = create_index(device, Scalar.I8 if rows.dtype == "int8" else Scalar.BF16)
    index.on(executor).insert(np.arange(len(rows)), rows)
    return index


def drop_self(neighbors: NDArray[np.intp]) -> NDArray[np.intp]:
    """Drop the row itself from the matches of every row, or the last match where it isn't among them."""
    is_self = neighbors == np.arange(len(neighbors))[:, None]
    return np.take_along_axis(neighbors, np.argsort(is_self, axis=1, stable=True)[:, :NEIGHBORS], axis=1)


def find_neighbors(index: DenseIndex, executor: Executor, arena: Arena, queries: nk.Tensor) -> NDArray[np.intp]:
    """Find the closest rows to every query, except for the row with the same number."""
    matches = index.on(executor).search(queries, NEIGHBORS + 1, arena, expansion_factor=EXPANSION)
    return drop_self(keys_to_integers(matches.keys).astype(np.intp))


def find_exact_neighbors(rows: nk.Tensor, queries: nk.Tensor) -> NDArray[np.intp]:
    """Find the closest rows to every query, except for the row with the same number, by multiplying all pairs."""
    packed = nk.dots_pack(rows)
    neighbors = np.empty((len(queries), NEIGHBORS + 1), dtype=np.intp)
    for begin in range(0, len(queries), BLOCK_ROWS):
        products = nk.dots_packed(queries[begin : begin + BLOCK_ROWS], packed, threads=0)
        closest = np.argpartition(products, -NEIGHBORS - 1, axis=1)[:, -NEIGHBORS - 1 :]
        # The partition puts the weakest match first, but `drop_self` expects it last
        neighbors[begin : begin + BLOCK_ROWS] = closest[:, ::-1]
    return drop_self(neighbors)


def same_industry_share(neighbors: NDArray[np.intp], industries: NDArray[np.intp]) -> float:
    """Measure how often neighbors come from the same industry."""
    return (industries[neighbors] == industries[:, None]).mean()


def average_correlation(leaders: nk.Tensor, followers: nk.Tensor, neighbors: NDArray[np.intp]) -> float:
    """Average the rank correlation of every leader with the followers matched to it."""
    distances = np.empty((NEIGHBORS, len(leaders)), dtype=np.float64)
    for place, matched in enumerate(neighbors.T):
        nk.angular(leaders, np.take(followers, matched, axis=0), out=distances[place])
    return 1 - float(np.mean(distances))


def compare_views(market: Market, device: Device, executor: Executor) -> tuple[nk.Tensor, DenseIndex]:
    """Print how often neighbors share an industry in every view, and keep the last one, of ranks, with its index."""
    industries = market.companies.to_numpy()
    count = len(industries)
    sizes = np.bincount(industries)
    chance = (sizes * (sizes - 1)).sum() / (count * (count - 1))
    print(f"{'Same industry among 10 neighbors':<34}{'NumKong':>10}{'USearch':>10}{'Recall':>10}")
    print(f"{'Random pairs':<34}{chance:>10.1%}{chance:>10.1%}")
    rows = np.empty((count, DAYS), dtype=np.float32)
    arena = Arena(executor)
    stored, index = nk.empty((0, DAYS), dtype="int8"), create_index(device, Scalar.I8)
    for name, (fill, store) in VIEWS.items():
        fill(market.prices, LISTED_DAYS, rows)
        stored = store(rows)
        index = build_index(stored, device, executor)
        approximate = find_neighbors(index, executor, arena, stored)
        # Idle threads would otherwise spin
        executor.drain()
        exact = find_exact_neighbors(stored, stored)
        recall = (approximate[:, :, None] == exact[:, None, :]).any(axis=2).mean()
        exact_share = same_industry_share(exact, industries)
        approximate_share = same_industry_share(approximate, industries)
        print(f"{name:<34}{exact_share:>10.1%}{approximate_share:>10.1%}{recall:>10.1%}")
    return stored, index


def compare_delays(prices: NDArray[np.float32], next_followers: nk.Tensor) -> None:
    """Print how correlated the best leaders and followers of one year remain in the next one."""
    next_end, end = LISTED_DAYS, LISTED_DAYS - DAYS
    rows = np.empty((len(prices), DAYS), dtype=np.float32)
    remove_market(prices, end, rows)
    followers = rank(rows)
    # Without a delay, both years are already ranked
    leaders, next_leaders = followers, next_followers
    print(f"\n{'Rank correlation of 10 best matches':<36}{'That year':>10}{'Next year':>10}")
    for delay in range(MAX_DELAY + 1):
        if delay:
            remove_market(prices, end - delay, rows)
            leaders = rank(rows)
            remove_market(prices, next_end - delay, rows)
            next_leaders = rank(rows)
        neighbors = find_exact_neighbors(followers, leaders)
        found = average_correlation(leaders, followers, neighbors)
        kept = average_correlation(next_leaders, next_followers, neighbors)
        print(f"{f'Delay in trading days: {delay}':<36}{found:>10.3f}{kept:>10.3f}")


def read_portfolio(tickers: pd.Index) -> NDArray[np.intp]:
    """Ask for tickers until at least two different ones are known, and return their row numbers."""
    while True:
        portfolio = input("\nType your tickers, like AAPL MSFT JPM BAC XOM CVX KO PEP: ").upper().split()
        held = tickers.get_indexer(pd.Index(portfolio).unique())
        if (held < 0).any():
            print(f"Missing {', '.join(ticker for ticker in portfolio if ticker not in tickers)}, try again")
        elif len(held) < 2:
            print("Type at least two tickers")
        else:
            return held


def compare_diversity(held: NDArray[np.intp], prices: NDArray[np.float32], industries: NDArray[np.intp]) -> None:
    """Print how many unrelated stocks would swing as much as the average of all holdings."""
    returns = np.empty((len(held), DAYS), dtype=np.float32)
    normalize_returns(prices[held], LISTED_DAYS, returns)
    # Averaging N unrelated rows of unit length leaves a vector with a squared length of 1 / N
    unrelated = 1 / np.square(returns.mean(axis=0)).sum()
    print(f"{len(held)} holdings in {len(np.unique(industries[held]))} industries", end=" ")
    print(f"swing like {unrelated:.1f} unrelated stocks\n")


def compare_holdings(held: NDArray[np.intp], ranks: nk.Tensor, tickers: pd.Index, index: DenseIndex) -> None:
    """Print the closest other holding and the closest outside stocks for every holding."""
    queries = np.take(ranks, held, axis=0)
    outside = index.search(queries, SHADOWS, predicate=lambda key: int(key) not in held)
    shadows = keys_to_integers(outside.keys).astype(np.intp)
    correlations = 1 - np.asarray(nk.cdist(queries, ranks, "angular"))
    among_held = correlations[:, held]
    np.fill_diagonal(among_held, -np.inf)
    twins = held[among_held.argmax(axis=1)]
    print(f"{'Holding':<10}{'Closest holding':<18}Closest outside stocks, by rank correlation without the market")
    for row, twin, others, scores in zip(held, twins, shadows, correlations, strict=True):
        twin_text, *other_texts = (f"{tickers[match]} {scores[match]:.2f}" for match in (twin, *others))
        print(f"{tickers[row]:<10}{twin_text:<18}{', '.join(other_texts)}")


def main(stocks: Path, equities: Path, device: Device) -> None:
    """Score the views and the delays, then compare the holdings of a portfolio with each other and the rest."""
    market = load_market(stocks, load_companies(equities, stocks))
    print(f"Comparing {len(market.companies)} companies", end=" ")
    print(f"from {market.dates[-DAYS]} to {market.dates[-1]}\n")

    executor = Executor.for_vram(devices=[0]) if device == "metal" else Executor.for_ram()
    ranks, index = compare_views(market, device, executor)
    compare_delays(market.prices, ranks)
    if device == "metal":
        # Metal walks take no Python predicates
        index = build_index(ranks, "cpu", Executor.for_ram())
    while True:
        held = read_portfolio(market.companies.index)
        compare_diversity(held, market.prices, market.companies.to_numpy())
        compare_holdings(held, ranks, market.companies.index, index)


if __name__ == "__main__":
    parser = ArgumentParser(description="Expose twin holdings", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--stocks", type=Path, default=Path("stocks"), help="directory with a CSV of prices per ticker")
    parser.add_argument("--equities", type=Path, default=Path("equities.csv"), help="table with industries of tickers")
    parser.add_argument("--device", choices=get_args(Device), default="cpu", help="where USearch runs")
    with suppress(EOFError, KeyboardInterrupt):
        main(**vars(parser.parse_args()))
