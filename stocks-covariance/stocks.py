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

    uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all stocks.py --devices metal:0

File: stocks-covariance/stocks.py
Author: Ash Vardanian
Date: May 8, 2023
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, ArgumentTypeError
from collections.abc import Callable
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Literal, NamedTuple

import numkong as nk
import numpy as np
import pandas as pd
import stringzilla as sz
from numpy.typing import NDArray
from usearch import Arena, DenseIndex, DenseMetric, Error, Executor, GPUVendor, Scalar, Traversal
from usearch.keys import keys_to_integers


TraversalName = Literal["walk", "scan"]
"""Follow the links of a graph past most rows, or compare a query to all of them."""

TRAVERSALS_BY_NAME = {"walk": Traversal.WALK, "scan": Traversal.SCAN}
"""Ways to visit the rows, as USearch calls them."""

GPU_VENDORS_BY_PREFIX = {"cuda": GPUVendor.NVIDIA, "rocm": GPUVendor.AMD, "metal": GPUVendor.APPLE}
"""Prefixes of GPUs in `--devices`."""

WINDOW_DAYS = 256
"""About a year of trading."""

CSV_FIELDS_PER_LINE = 7
"""The date, 4 prices with the closing one last, the adjusted one and the volume."""

CSV_CLOSE_FIELD = 4
"""Position of the closing price in a line, after the date and three other prices."""

CALENDAR_TICKER = "AAPL"
"""Company whose trading days all others must share."""

FUND_NAME_PATTERN = r"\bFunds?\b"
"""Funds hold other companies."""

FUND_SUMMARY_PATTERN = r"\bis an? [^.]*(?:[Cc]losed?[- ][Ee]nd|[Mm]utual [Ff]und)"
"""Matches "is a closed-end management investment company"."""

NEIGHBORS_PER_QUERY = 10
"""Most similar companies to look for, besides the query itself."""

OUTSIDERS_PER_HOLDING = 4
"""Similar companies to suggest for each one you hold."""

GRAPH_CONNECTIVITY = 64
"""Links per company, twice the default, to miss fewer neighbors."""

GRAPH_EXPANSION = 256
"""Candidates kept during a walk, also to miss fewer neighbors."""

QUERIES_PER_BLOCK = 256
"""Queries multiplied by all rows at once, to never store all pairs."""


class PriceHistory(NamedTuple):
    """Companies with an industry number each, and their closing prices as rows of one matrix."""

    companies: pd.Series
    dates: sz.Strings
    prices: NDArray[np.float32]


def count_pattern_matches(texts: pd.Series, pattern: str) -> NDArray[np.uintp]:
    """Count the matches of a pattern in every text."""
    counts = np.empty(len(texts), dtype=np.uintp)
    sz.RegexEngine(sz.Strings([pattern])).counts(sz.Strings(texts.to_numpy()), counts)
    return counts


def load_companies(equities: Path, stocks: Path) -> pd.Series:
    """Read the industry of every company with prices, leaving out funds and unlabeled securities."""
    if equities.suffix == ".bz2":
        raise ValueError(f"Unpack the table first: bunzip2 -c {equities} > equities.csv")
    columns = ["symbol", "name", "summary", "industry"]
    table = pd.read_csv(equities, usecols=columns, index_col="symbol", keep_default_na=False)
    table = table.loc[table.index.isin([path.stem for path in stocks.glob("*.csv")])].sort_index()
    matches = count_pattern_matches(table["name"], FUND_NAME_PATTERN)
    matches += count_pattern_matches(table["summary"], FUND_SUMMARY_PATTERN)
    table = table.loc[(matches == 0) & table["industry"].ne("")]
    return pd.Series(pd.factorize(table["industry"])[0], index=table.index)


def read_dates_and_closes(path: Path, days: int) -> tuple[sz.Strings, sz.Strings]:
    """Map a CSV into memory, and split its last dates and closing prices from the end."""
    text = sz.String(sz.File(str(path))).rstrip("\n")
    count = CSV_FIELDS_PER_LINE * days
    fields = text.rsplit_byteset(",\n", maxsplit=count)[-count:]
    return fields[::CSV_FIELDS_PER_LINE], fields[CSV_CLOSE_FIELD::CSV_FIELDS_PER_LINE]


def load_price_history(stocks: Path, companies: pd.Series, days: int) -> PriceHistory:
    """Fill one matrix with the prices of all companies that traded on every one of the last days."""
    # One day more than needed, as the oldest may be the header
    calendar, _ = read_dates_and_closes(stocks / f"{CALENDAR_TICKER}.csv", days + 1)
    if len(calendar) <= days:
        raise SystemExit(f"{CALENDAR_TICKER} has fewer than {days} days of prices, so lower --max-delay-days")
    calendar = calendar[1:]
    prices = np.empty((len(companies), days), dtype=np.float32)
    is_listed = np.zeros(len(companies), dtype=np.bool_)
    count = 0
    for company, ticker in enumerate(companies.index):
        dates, closes = read_dates_and_closes(stocks / f"{ticker}.csv", days)
        if not dates == calendar:  # noqa: SIM201
            continue
        row = prices[count]
        row[:] = np.fromiter(closes, dtype=np.float32, count=days)
        # A constant price has no correlation, and USearch can't rank the NaN it leads to
        is_listed[company] = (row > 0).all() and np.count_nonzero(row[1:] != row[:-1]) > days // 2
        count += is_listed[company]
    return PriceHistory(companies.loc[is_listed], calendar, prices[:count])


def center_rows(rows: NDArray[np.float32]) -> None:
    """Subtract the mean of every row."""
    rows -= rows.mean(axis=1, keepdims=True)


def normalize_rows(rows: NDArray[np.float32]) -> None:
    """Center every row and scale it to unit length, so that inner products become correlations."""
    center_rows(rows)
    rows /= np.sqrt(np.einsum("ij,ij->i", rows, rows))[:, None]


def fill_centered_prices(prices: NDArray[np.float32], end: int, rows: NDArray[np.float32]) -> None:
    """Fill rows with the prices of the days before `end`, so that inner products follow covariance."""
    rows[:] = prices[:, end - WINDOW_DAYS : end]
    center_rows(rows)


def fill_normalized_returns(prices: NDArray[np.float32], end: int, rows: NDArray[np.float32]) -> None:
    """Fill rows with the daily returns before `end`, so that inner products are correlations."""
    np.divide(prices[:, end - WINDOW_DAYS : end], prices[:, end - WINDOW_DAYS - 1 : end - 1], out=rows)
    rows -= 1
    normalize_rows(rows)


def fill_returns_without_market(prices: NDArray[np.float32], end: int, rows: NDArray[np.float32]) -> None:
    """Fill rows with normalized returns, less what the average stock did on each day."""
    fill_normalized_returns(prices, end, rows)
    rows -= rows.mean(axis=0)
    normalize_rows(rows)


def round_to_bf16(rows: NDArray[np.float32], rounded: nk.Tensor) -> nk.Tensor:
    """Round every number to `bfloat16`."""
    return nk.astype(rows, nk.bfloat16, out=rounded)


def rank_days_by_return(rows: NDArray[np.float32], ranks: nk.Tensor) -> nk.Tensor:
    """Number the days of every row from its worst to its best, so that inner products follow rank correlation."""
    days = np.argsort(rows, axis=1, stable=True)
    np.put_along_axis(np.asarray(ranks), days, np.arange(-128, 128, dtype=np.int8)[None], axis=1)
    return ranks


PRICE_VIEWS: dict[str, tuple[Callable[..., None], Callable[[NDArray[np.float32], nk.Tensor], nk.Tensor], Scalar]] = {
    "Covariance of prices": (fill_centered_prices, round_to_bf16, Scalar.BF16),
    "Correlation of returns": (fill_normalized_returns, round_to_bf16, Scalar.BF16),
    "Correlation without the market": (fill_returns_without_market, round_to_bf16, Scalar.BF16),
    "Ranks without the market": (fill_returns_without_market, rank_days_by_return, Scalar.I8),
}
"""Ways to turn the same year of prices into rows and to store them, with names for the table of scores."""


class DeviceSetup(NamedTuple):
    """What runs the searches, how to make an index they can use, and how a query visits its rows."""

    executor: Executor
    make_index: Callable[..., DenseIndex]
    traversal: Traversal
    threads: int


def open_devices(devices: str, traversal: TraversalName, threads: int) -> DeviceSetup:
    """Start CPU threads, or open GPUs of one vendor by names like `cuda:0,cuda:1`."""
    if devices == "cpu":
        executor = Executor.for_ram(threads=threads)
        # Idle threads would otherwise spin while the files load
        executor.drain()
        make_index = partial(DenseIndex.init_ram, WINDOW_DAYS, DenseMetric.INNER)
        return DeviceSetup(executor, make_index, TRAVERSALS_BY_NAME[traversal], threads)
    prefixes, _, numbers = zip(*(name.partition(":") for name in devices.split(",")), strict=True)
    vendor = GPU_VENDORS_BY_PREFIX.get(prefixes[0])
    if vendor is None or len(set(prefixes)) > 1 or not all((number or "0").isdecimal() for number in numbers):
        raise SystemExit("--devices must be cpu, or GPUs of one vendor like metal:0 or cuda:0,cuda:1")
    if vendor != GPUVendor.NVIDIA and traversal == "scan":
        raise SystemExit(f"USearch can't scan on {devices} yet, so add --traversal walk")
    ordinals = [int(number or 0) for number in numbers]
    try:
        executor = Executor.for_vram(devices=ordinals)
    except Error as error:
        raise SystemExit(f"USearch can't open {devices}: {error}") from None
    if Arena(executor).describe().vendor != vendor:
        raise SystemExit(f"USearch wasn't built for {devices}")
    make_index = partial(DenseIndex.init_vram, WINDOW_DAYS, DenseMetric.INNER, devices=ordinals)
    return DeviceSetup(executor, make_index, TRAVERSALS_BY_NAME[traversal], threads)


def index_stocks(rows: nk.Tensor, scalar: Scalar, setup: DeviceSetup) -> DenseIndex:
    """Index rows under their row numbers."""
    index = setup.make_index(scalar, connectivity=GRAPH_CONNECTIVITY)
    index.on(setup.executor).insert(np.arange(len(rows)), rows)
    return index


def drop_query_itself(neighbors: NDArray[np.intp]) -> NDArray[np.intp]:
    """Drop the row itself from the matches of every row, or the last match where it isn't among them."""
    is_self = neighbors == np.arange(len(neighbors))[:, None]
    return np.take_along_axis(neighbors, np.argsort(is_self, axis=1, stable=True)[:, :NEIGHBORS_PER_QUERY], axis=1)


def find_neighbors_with_usearch(
    index: DenseIndex, setup: DeviceSetup, arena: Arena, queries: nk.Tensor
) -> NDArray[np.intp]:
    """Find the closest rows to every query, except for the row with the same number."""
    searcher, wanted = index.on(setup.executor), NEIGHBORS_PER_QUERY + 1
    matches = searcher.search(queries, wanted, arena, traversal=setup.traversal, expansion_factor=GRAPH_EXPANSION)
    return drop_query_itself(keys_to_integers(matches.keys).astype(np.intp))


def find_neighbors_with_numkong(rows: nk.Tensor, queries: nk.Tensor, threads: int) -> NDArray[np.intp]:
    """Find the closest rows to every query, except for the row with the same number, by multiplying all pairs."""
    packed = nk.dots_pack(rows)
    products = nk.empty((QUERIES_PER_BLOCK, len(rows)), dtype="int32" if rows.dtype == "int8" else "float32")
    neighbors = np.empty((len(queries), NEIGHBORS_PER_QUERY + 1), dtype=np.intp)
    for begin in range(0, len(queries), QUERIES_PER_BLOCK):
        block = queries[begin : begin + QUERIES_PER_BLOCK]
        products.resize(len(block), len(rows))
        nk.dots_packed(block, packed, threads=threads, out=products)
        closest = np.argpartition(products, -NEIGHBORS_PER_QUERY - 1, axis=1)[:, -NEIGHBORS_PER_QUERY - 1 :]
        # The partition puts the weakest match first, but `drop_query_itself` expects it last
        neighbors[begin : begin + QUERIES_PER_BLOCK] = closest[:, ::-1]
    return drop_query_itself(neighbors)


def same_industry_share(neighbors: NDArray[np.intp], industries: NDArray[np.intp]) -> float:
    """Measure how often neighbors come from the same industry."""
    return (industries[neighbors] == industries[:, None]).mean()


def average_rank_correlation(leaders: nk.Tensor, followers: nk.Tensor, neighbors: NDArray[np.intp]) -> float:
    """Average the rank correlation of every leader with the followers matched to it."""
    distances = np.empty((NEIGHBORS_PER_QUERY, len(leaders)), dtype=np.float64)
    for matched, row in zip(neighbors.T, distances, strict=True):
        nk.angular(leaders, np.take(followers, matched, axis=0), out=row)
    return 1 - float(np.mean(distances))


def compare_price_views(history: PriceHistory, setup: DeviceSetup) -> tuple[nk.Tensor, DenseIndex]:
    """Print how often neighbors share an industry in every view, and keep the last one, of ranks, with its index."""
    industries = history.companies.to_numpy()
    count = len(industries)
    sizes = np.bincount(industries)
    chance = (sizes * (sizes - 1)).sum() / (count * (count - 1))
    print(f"{'Same industry among 10 neighbors':<34}{'NumKong':>10}{'USearch':>10}{'Recall':>10}")
    print(f"{'Random pairs':<34}{chance:>10.1%}{chance:>10.1%}")
    rows = np.empty((count, WINDOW_DAYS), dtype=np.float32)
    arena = Arena(setup.executor)
    matrices = {Scalar.BF16: nk.empty(rows.shape, dtype="bfloat16"), Scalar.I8: nk.empty(rows.shape, dtype="int8")}
    stored, index = matrices[Scalar.I8], setup.make_index(Scalar.I8)
    for name, (fill, store, scalar) in PRICE_VIEWS.items():
        fill(history.prices, history.prices.shape[1], rows)
        stored = store(rows, matrices[scalar])
        index = index_stocks(stored, scalar, setup)
        approximate = find_neighbors_with_usearch(index, setup, arena, stored)
        # Idle threads would otherwise spin
        setup.executor.drain()
        exact = find_neighbors_with_numkong(stored, stored, setup.threads)
        recall = (approximate[:, :, None] == exact[:, None, :]).any(axis=2).mean()
        exact_share = same_industry_share(exact, industries)
        approximate_share = same_industry_share(approximate, industries)
        print(f"{name:<34}{exact_share:>10.1%}{approximate_share:>10.1%}{recall:>10.1%}")
    return stored, index


def compare_trading_delays(
    prices: NDArray[np.float32], next_followers: nk.Tensor, max_delay_days: int, threads: int
) -> None:
    """Print how correlated the best leaders and followers of one year remain in the next one."""
    next_end, end = prices.shape[1], prices.shape[1] - WINDOW_DAYS
    rows = np.empty((len(prices), WINDOW_DAYS), dtype=np.float32)
    fill_returns_without_market(prices, end, rows)
    followers, ranks, next_ranks = (nk.empty(rows.shape, dtype="int8") for _ in range(3))
    rank_days_by_return(rows, followers)
    # Without a delay, both years are already ranked
    leaders, next_leaders = followers, next_followers
    print(f"\n{'Rank correlation of 10 best matches':<36}{'That year':>10}{'Next year':>10}")
    for delay in range(max_delay_days + 1):
        if delay:
            fill_returns_without_market(prices, end - delay, rows)
            leaders = rank_days_by_return(rows, ranks)
            fill_returns_without_market(prices, next_end - delay, rows)
            next_leaders = rank_days_by_return(rows, next_ranks)
        neighbors = find_neighbors_with_numkong(followers, leaders, threads)
        found = average_rank_correlation(leaders, followers, neighbors)
        kept = average_rank_correlation(next_leaders, next_followers, neighbors)
        print(f"{f'Delay in trading days: {delay}':<36}{found:>10.3f}{kept:>10.3f}")


def ask_for_portfolio(tickers: pd.Index) -> NDArray[np.intp]:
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


def print_portfolio_diversity(
    held: NDArray[np.intp], prices: NDArray[np.float32], industries: NDArray[np.intp]
) -> None:
    """Print how many unrelated stocks would swing as much as the average of all holdings."""
    returns = np.empty((len(held), WINDOW_DAYS), dtype=np.float32)
    fill_normalized_returns(prices[held], prices.shape[1], returns)
    # Averaging N unrelated rows of unit length leaves a vector with a squared length of 1 / N
    unrelated = 1 / np.square(returns.mean(axis=0)).sum()
    print(f"{len(held)} holdings in {len(np.unique(industries[held]))} industries", end=" ")
    print(f"swing like {unrelated:.1f} unrelated stocks\n")


def print_closest_stocks(
    held: NDArray[np.intp], ranks: nk.Tensor, tickers: pd.Index, index: DenseIndex, traversal: Traversal
) -> None:
    """Print the closest other holding and the closest outside stocks for every holding."""
    queries = np.take(ranks, held, axis=0)
    outside = index.search(
        queries, OUTSIDERS_PER_HOLDING, traversal=traversal, predicate=lambda key: int(key) not in held
    )
    outsiders = keys_to_integers(outside.keys).astype(np.intp)
    correlations = 1 - np.asarray(nk.cdist(queries, ranks, "angular"))
    among_held = correlations[:, held]
    np.fill_diagonal(among_held, -np.inf)
    twins = held[among_held.argmax(axis=1)]
    print(f"{'Holding':<10}{'Closest holding':<18}Closest outside stocks, by rank correlation without the market")
    for row, twin, others, scores in zip(held, twins, outsiders, correlations, strict=True):
        twin_text, *other_texts = (f"{tickers[match]} {scores[match]:.2f}" for match in (twin, *others))
        print(f"{tickers[row]:<10}{twin_text:<18}{', '.join(other_texts)}")


def main(
    stocks: Path, equities: Path, max_delay_days: int, devices: str, traversal: TraversalName, threads: int
) -> None:
    """Score the price views and the delays, then compare the holdings of a portfolio with each other and the rest."""
    setup = open_devices(devices, traversal, threads)
    # Enough for the returns of two windows, and for the longest delay before them
    history = load_price_history(stocks, load_companies(equities, stocks), 2 * WINDOW_DAYS + max_delay_days + 1)
    print(f"Comparing {len(history.companies)} companies", end=" ")
    print(f"from {history.dates[-WINDOW_DAYS]} to {history.dates[-1]}\n")

    ranks, index = compare_price_views(history, setup)
    compare_trading_delays(history.prices, ranks, max_delay_days, setup.threads)
    # Filters run on the CPU, so copy the index from wherever it was built
    index = DenseIndex.load_ram_buffer(index.on(setup.executor).save_buffer())
    while True:
        held = ask_for_portfolio(history.companies.index)
        print_portfolio_diversity(held, history.prices, history.companies.to_numpy())
        print_closest_stocks(held, ranks, history.companies.index, index, setup.traversal)


def parse_delay_days(text: str) -> int:
    """Read a delay from the command line, no longer than the window it shifts."""
    if not text.isdecimal() or not 0 < int(text) <= WINDOW_DAYS:
        raise ArgumentTypeError(f"needs a whole number of days from 1 to {WINDOW_DAYS}, not {text}")
    return int(text)


if __name__ == "__main__":
    parser = ArgumentParser(description="Expose twin holdings", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--stocks", type=Path, default=Path("stocks"), help="directory with a CSV of prices per ticker")
    parser.add_argument("--equities", type=Path, default=Path("equities.csv"), help="table with industries of tickers")
    parser.add_argument(
        "--max-delay-days", type=parse_delay_days, default=5, help="longest delay between a leader and its follower"
    )
    parser.add_argument("--devices", default="cpu", help="where to search: cpu, or GPUs like metal:0 or cuda:0,cuda:1")
    parser.add_argument("--traversal", choices=TRAVERSALS_BY_NAME, default="walk", help="how USearch finds neighbors")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, or 0 for all cores")
    with suppress(EOFError, KeyboardInterrupt):
        main(**vars(parser.parse_args()))
