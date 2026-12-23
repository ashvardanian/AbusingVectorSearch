"""Expose the holdings of a portfolio that move as one, and the outside stocks that each of them shadows.

Covariance of raw prices favors expensive stocks, so three views of the same year compete on one score,
the share of the 10 closest stocks that come from the same industry:

- Centered prices, where an inner product is proportional to covariance.
- Centered daily returns of unit length, where an inner product is exactly correlation.
- The same returns without the average of all stocks, as on most days the whole market moves together.

One inner product serves them all, and both libraries store its inputs as `bfloat16`:

- USearch walks a graph over the rows, scoring only a few of them per query.
- NumKong scores all pairs as one matrix product, which is the ground truth for USearch.
- NumPy views that product without copying and partially sorts it.

Some pairs match by luck, so the same pairs are measured again in the following year.
Stocks that move on the same day keep much of their correlation, while those that seem to follow others
1 to 5 days later lose it all, so treat delayed matches as noise.

Funds are left out, as a fund holding Apple tracks Apple by design, and similar funds would inflate the score.

Expects a `stocks` directory with one CSV of prices per ticker, and `equities.bz2` with an industry per ticker:

- https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset
- https://github.com/JerBouma/FinanceDatabase/raw/main/compression/equities.bz2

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

CALENDAR_TICKER = "AAPL"
"""Company whose trading days all others must share."""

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
    dates: NDArray[np.str_]
    prices: NDArray[np.float32]


def load_companies(equities: Path, stocks: Path) -> pd.Series:
    """Read the industry of every company with prices, leaving out funds and unlabeled securities."""
    columns = ["symbol", "name", "summary", "industry"]
    table = pd.read_csv(equities, usecols=columns, index_col="symbol", keep_default_na=False)
    table = table.loc[table.index.isin([path.stem for path in stocks.glob("*.csv")])].sort_index()
    is_fund = table["name"].str.contains(r"\bFunds?\b")
    is_fund |= table["summary"].str.contains(r"\bis an? [^.]{0,40}(?:closed?[- ]end|mutual fund)", case=False)
    table = table.loc[~is_fund & table["industry"].ne("")]
    return pd.Series(pd.factorize(table["industry"])[0], index=table.index)


def read_closes(path: Path) -> pd.DataFrame:
    """Read the last dates and closing prices of a company."""
    return pd.read_csv(path, usecols=["Date", "Close"], dtype={"Close": np.float32}).iloc[-LISTED_DAYS:]


def load_market(stocks: Path, companies: pd.Series) -> Market:
    """Fill one matrix with the prices of all companies that traded on every listed day."""
    dates = read_closes(stocks / f"{CALENDAR_TICKER}.csv")["Date"].to_numpy(dtype=np.str_)
    prices = np.empty((len(companies), LISTED_DAYS), dtype=np.float32)
    is_listed = np.zeros(len(companies), dtype=np.bool_)
    count = 0
    for company, ticker in enumerate(companies.index):
        table = read_closes(stocks / f"{ticker}.csv")
        if not np.array_equal(table["Date"], dates):
            continue
        row = prices[count]
        row[:] = table["Close"]
        # A constant price has no correlation, and USearch can't rank the NaN it leads to
        is_listed[company] = (row > 0).all() and np.count_nonzero(row[1:] != row[:-1]) > LISTED_DAYS // 2
        count += is_listed[company]
    return Market(companies.loc[is_listed], dates, prices[:count])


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


VIEWS: dict[str, Callable[[NDArray[np.float32], int, NDArray[np.float32]], None]] = {
    "Covariance of prices": center_prices,
    "Correlation of returns": normalize_returns,
    "Correlation without the market": remove_market,
}
"""Ways to turn the same year of prices into rows, with names for the table of scores."""


def create_index(device: Device) -> DenseIndex:
    """Create an empty index of inner products in the memory of a device."""
    if device == "metal":
        return DenseIndex.init_vram(DAYS, DenseMetric.INNER, Scalar.BF16, connectivity=CONNECTIVITY, devices=[0])
    return DenseIndex.init_ram(DAYS, DenseMetric.INNER, Scalar.BF16, connectivity=CONNECTIVITY)


def build_index(rows: NDArray[np.float32], device: Device, executor: Executor) -> DenseIndex:
    """Index rows under their row numbers."""
    index = create_index(device)
    index.on(executor).insert(np.arange(len(rows)), rows)
    return index


def find_neighbors(
    index: DenseIndex, executor: Executor, arena: Arena, queries: NDArray[np.float32]
) -> NDArray[np.intp]:
    """Find the closest rows to every query, except for the row with the same number."""
    matches = index.on(executor).search(queries, NEIGHBORS + 1, arena, expansion_factor=EXPANSION)
    rows = keys_to_integers(matches.keys).astype(np.intp)
    is_self = rows == np.arange(len(queries))[:, None]
    return np.take_along_axis(rows, np.argsort(is_self, axis=1, stable=True)[:, :NEIGHBORS], axis=1)


def find_exact_neighbors(rows: NDArray[np.float32], stored: nk.Tensor, products: nk.Tensor) -> NDArray[np.intp]:
    """Find the closest other rows to every row by multiplying all pairs, one block of rows at a time."""
    nk.astype(rows, "bfloat16", out=stored)
    packed = nk.dots_pack(stored)
    neighbors = np.empty((len(rows), NEIGHBORS), dtype=np.intp)
    for begin in range(0, len(rows), BLOCK_ROWS):
        end = min(begin + BLOCK_ROWS, len(rows))
        nk.dots_packed(stored[begin:end], packed, out=products[: end - begin], threads=0)
        block = np.asarray(products)[: end - begin]
        block[np.arange(end - begin), np.arange(begin, end)] = -np.inf
        neighbors[begin:end] = np.argpartition(block, -NEIGHBORS, axis=1)[:, -NEIGHBORS:]
    return neighbors


def same_industry_share(neighbors: NDArray[np.intp], industries: NDArray[np.intp]) -> float:
    """Measure how often neighbors come from the same industry."""
    return (industries[neighbors] == industries[:, None]).mean()


def average_correlation(
    leaders: NDArray[np.float32],
    followers: NDArray[np.float32],
    neighbors: NDArray[np.intp],
    matched: NDArray[np.float32],
) -> float:
    """Average the correlation of every leader with the followers matched to it."""
    total = 0.0
    for rank in range(NEIGHBORS):
        np.take(followers, neighbors[:, rank], axis=0, out=matched, mode="clip")
        total += np.einsum("ij,ij->i", leaders, matched).mean()
    return total / NEIGHBORS


def compare_views(market: Market, device: Device, executor: Executor) -> None:
    """Print how often neighbors share an industry, and how many of the exact neighbors USearch finds."""
    industries = market.companies.to_numpy()
    count = len(industries)
    sizes = np.bincount(industries)
    chance = (sizes * (sizes - 1)).sum() / (count * (count - 1))
    print(f"{'Same industry among 10 neighbors':<34}{'NumKong':>10}{'USearch':>10}{'Recall':>10}")
    print(f"{'Random pairs':<34}{chance:>10.1%}{chance:>10.1%}")
    rows = np.empty((count, DAYS), dtype=np.float32)
    stored = nk.empty((count, DAYS), dtype="bfloat16")
    products = nk.empty((BLOCK_ROWS, count), dtype="float32")
    arena = Arena(executor)
    for name, fill in VIEWS.items():
        fill(market.prices, LISTED_DAYS, rows)
        approximate = find_neighbors(build_index(rows, device, executor), executor, arena, rows)
        exact = find_exact_neighbors(rows, stored, products)
        recall = (approximate[:, :, None] == exact[:, None, :]).any(axis=2).mean()
        exact_share = same_industry_share(exact, industries)
        approximate_share = same_industry_share(approximate, industries)
        print(f"{name:<34}{exact_share:>10.1%}{approximate_share:>10.1%}{recall:>10.1%}")


def compare_delays(prices: NDArray[np.float32], device: Device, executor: Executor) -> None:
    """Print how correlated the best leaders and followers of one year remain in the next one."""
    next_end, end = LISTED_DAYS, LISTED_DAYS - DAYS
    followers, next_followers, leaders, matched = np.empty((4, len(prices), DAYS), dtype=np.float32)
    remove_market(prices, end, followers)
    remove_market(prices, next_end, next_followers)
    index = build_index(followers, device, executor)
    arena = Arena(executor)
    print(f"\n{'Correlation of 10 best matches':<34}{'That year':>10}{'Next year':>10}")
    for delay in range(MAX_DELAY + 1):
        remove_market(prices, end - delay, leaders)
        neighbors = find_neighbors(index, executor, arena, leaders)
        found = average_correlation(leaders, followers, neighbors, matched)
        remove_market(prices, next_end - delay, leaders)
        kept = average_correlation(leaders, next_followers, neighbors, matched)
        print(f"{f'Delay in trading days: {delay}':<34}{found:>10.3f}{kept:>10.3f}")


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


def compare_diversity(held: NDArray[np.intp], returns: NDArray[np.float32], industries: NDArray[np.intp]) -> None:
    """Print how many unrelated stocks would swing as much as the average of all holdings."""
    # Averaging N unrelated rows of unit length leaves a vector with a squared length of 1 / N
    unrelated = 1 / np.square(returns[held].mean(axis=0)).sum()
    print(f"{len(held)} holdings in {len(np.unique(industries[held]))} industries", end=" ")
    print(f"swing like {unrelated:.1f} unrelated stocks\n")


def compare_holdings(
    held: NDArray[np.intp],
    rows: NDArray[np.float32],
    tickers: pd.Index,
    index: DenseIndex,
    packed_rows: nk.PackedMatrix,
) -> None:
    """Print the closest other holding and the closest outside stocks for every holding."""
    outside = index.search(rows[held], SHADOWS, predicate=lambda key: int(key) not in held)
    shadows = keys_to_integers(outside.keys).astype(np.intp)
    correlations = np.asarray(nk.dots_packed(nk.astype(rows[held], "bfloat16"), packed_rows))
    among_held = correlations[:, held]
    np.fill_diagonal(among_held, -np.inf)
    twins = held[among_held.argmax(axis=1)]
    print(f"{'Holding':<10}{'Closest holding':<18}Closest outside stocks, by correlation without the market")
    for row, twin, others, scores in zip(held, twins, shadows, correlations, strict=True):
        twin_text, *other_texts = (f"{tickers[match]} {scores[match]:.2f}" for match in (twin, *others))
        print(f"{tickers[row]:<10}{twin_text:<18}{', '.join(other_texts)}")


def main(stocks: Path, equities: Path, device: Device) -> None:
    """Score the views and the delays, then compare the holdings of a portfolio with each other and the rest."""
    market = load_market(stocks, load_companies(equities, stocks))
    print(f"Comparing {len(market.companies)} companies", end=" ")
    print(f"from {market.dates[-DAYS]} to {market.dates[-1]}\n")

    executor = Executor.for_vram(devices=[0]) if device == "metal" else Executor.for_ram()
    compare_views(market, device, executor)
    compare_delays(market.prices, device, executor)

    returns, rows = np.empty((2, len(market.prices), DAYS), dtype=np.float32)
    normalize_returns(market.prices, LISTED_DAYS, returns)
    remove_market(market.prices, LISTED_DAYS, rows)
    # Few queries need no thread pool, and Metal walks take no Python predicates
    index = create_index("cpu")
    index.insert(np.arange(len(rows)), rows)
    packed_rows = nk.dots_pack(nk.astype(rows, "bfloat16"))
    while True:
        held = read_portfolio(market.companies.index)
        compare_diversity(held, returns, market.companies.to_numpy())
        compare_holdings(held, rows, market.companies.index, index, packed_rows)


if __name__ == "__main__":
    parser = ArgumentParser(description="Expose twin holdings", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--stocks", type=Path, default=Path("stocks"), help="directory with a CSV of prices per ticker")
    parser.add_argument("--equities", type=Path, default=Path("equities.bz2"), help="table with industries of tickers")
    parser.add_argument("--device", choices=get_args(Device), default="cpu", help="where USearch runs")
    with suppress(EOFError, KeyboardInterrupt):
        main(**vars(parser.parse_args()))
