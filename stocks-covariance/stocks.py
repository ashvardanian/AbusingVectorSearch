"""Find the 10 tickers whose last 30 closing prices covary most with a given one.

Centering every row once turns covariance into a plain inner product, which both searches then share:

- USearch walks a graph over the centered rows, storing them in the chosen precision and scoring only a few.
- NumKong scores all rows as one matrix product, summing in a wider type than the inputs to stay accurate.
- NumPy views that buffer without copying and partially sorts it, as a full sort would outlast the product.

Both default to `bfloat16`, halving the memory of `float32` while keeping its range.
Compare it with other types by running `uv run stocks.py --dtype float16`.

Expects a `stocks` directory with one CSV of prices per ticker, and skips tickers missing recent prices.

File: stocks-covariance/stocks.py
Author: Ash Vardanian
Date: May 8, 2023
"""

import time
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from contextlib import suppress
from pathlib import Path
from typing import Literal, get_args

import numkong as nk
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from usearch.index import Index


Precision = Literal["bfloat16", "float16", "float32"]
"""Number types that both USearch and NumKong can store prices in."""

LAST_DAYS = 30
"""Number of most recent closing prices compared per ticker."""


def load_centered_prices(directory: Path) -> tuple[list[str], NDArray[np.float32]]:
    """Read the last closing prices of every ticker, padding short histories with zeros, and center each row."""
    paths = sorted(directory.glob("*.csv"))
    prices = np.zeros((len(paths), LAST_DAYS), dtype=np.float32)
    for row, path in zip(prices, paths, strict=True):
        closes = pd.read_csv(path, usecols=["Close"], dtype=np.float32)["Close"].to_numpy()[-LAST_DAYS:]
        row[LAST_DAYS - len(closes) :] = closes
    # A NaN compares false with every distance, which traps `Index.add` in an endless loop
    complete = ~np.isnan(prices).any(axis=1)
    prices = prices[complete]
    prices -= prices.mean(axis=1, keepdims=True)
    return [path.stem for path, is_complete in zip(paths, complete, strict=True) if is_complete], prices


def main(dtype: Precision) -> None:
    """Answer ticker queries with an approximate and an exact search over prices stored as `dtype`."""
    tickers, prices = load_centered_prices(Path("stocks"))
    ticker_to_row = {ticker: row for row, ticker in enumerate(tickers)}

    # Inner products of centered prices are proportional to their covariances
    index = Index(ndim=LAST_DAYS, metric="ip", dtype=dtype)
    index.add(np.arange(len(prices)), prices)
    packed_prices = nk.dots_pack(nk.astype(prices, dtype))
    products = nk.dots_packed(nk.astype(prices[:1], dtype), packed_prices)

    while True:
        selected_ticker = input("Type a ticker from NASDAQ, like AAPL: ")
        if selected_ticker not in ticker_to_row:
            print(f"Missing {selected_ticker}, try again")
            continue
        row = ticker_to_row[selected_ticker]

        start = time.perf_counter()
        approximate_rows = index.search(prices[row], 10).keys
        elapsed = time.perf_counter() - start
        print("Approximate matches:", ",".join(tickers[match] for match in approximate_rows))
        print(f"- Measurement took {elapsed * 1e6:.0f} microseconds")

        start = time.perf_counter()
        nk.dots_packed(nk.astype(prices[row : row + 1], dtype), packed_prices, out=products)
        covariances = np.asarray(products)[0]
        exact_rows = np.argpartition(covariances, -10)[-10:]
        exact_rows = exact_rows[np.argsort(-covariances[exact_rows])]
        elapsed = time.perf_counter() - start
        print("Exact matches:", ",".join(tickers[match] for match in exact_rows))
        print(f"- Measurement took {elapsed * 1e6:.0f} microseconds")


if __name__ == "__main__":
    parser = ArgumentParser(description="Find covarying stocks", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dtype", choices=get_args(Precision), default="bfloat16", help="type of the stored prices")
    with suppress(EOFError, KeyboardInterrupt):
        main(**vars(parser.parse_args()))
