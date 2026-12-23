"""Find the 10 tickers whose last 30 closing prices covary most with a given one.

Expects a `stocks` directory with one CSV of prices per ticker, and skips tickers missing recent prices.

File: stocks-covariance/stocks.py
Author: Ash Vardanian
Date: May 8, 2023
"""

import time
from contextlib import suppress
from pathlib import Path
from statistics import covariance

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from usearch.index import Index


LAST_DAYS = 30


def load_prices(directory: Path) -> dict[str, NDArray[np.float32]]:
    """Read the last closing prices of every ticker, padding short histories with zeros."""
    ticker_to_prices: dict[str, NDArray[np.float32]] = {}
    for path in sorted(directory.glob("*.csv")):
        closes = pd.read_csv(path, usecols=["Close"])["Close"].to_numpy(dtype=np.float32)[-LAST_DAYS:]
        # A NaN compares false with every distance, which traps `Index.add` in an endless loop
        if np.isnan(closes).any():
            continue
        prices = np.zeros(LAST_DAYS, dtype=np.float32)
        prices[LAST_DAYS - len(closes) :] = closes
        ticker_to_prices[path.stem] = prices
    return ticker_to_prices


def build_index(ticker_to_prices: dict[str, NDArray[np.float32]]) -> Index:
    """Index centered prices, whose inner products are proportional to covariances."""
    index = Index(ndim=LAST_DAYS, metric="ip", dtype="f32")
    prices = np.stack(list(ticker_to_prices.values()))
    index.add(np.arange(len(prices)), prices - prices.mean(axis=1, keepdims=True))
    return index


def search_and_print(index: Index, ticker_to_prices: dict[str, NDArray[np.float32]], selected_ticker: str) -> None:
    """Print the closest tickers by index and by exact scan, with the time each took."""
    tickers = list(ticker_to_prices)
    selected_prices = ticker_to_prices[selected_ticker]

    start = time.perf_counter()
    matches = index.search(selected_prices - selected_prices.mean(), 10)
    approximate_tickers = [tickers[key] for key in matches.keys]
    print("Approximate matches:", ",".join(approximate_tickers))
    print(f"- Measurement took {time.perf_counter() - start:0.4f} seconds")

    start = time.perf_counter()
    covariances = {
        ticker: covariance(selected_prices.tolist(), prices.tolist()) for ticker, prices in ticker_to_prices.items()
    }
    exact_tickers = sorted(tickers, key=covariances.__getitem__, reverse=True)[:10]
    print("Exact matches:", ",".join(exact_tickers))
    print(f"- Measurement took {time.perf_counter() - start:0.4f} seconds")


def main() -> None:
    ticker_to_prices = load_prices(Path("stocks"))
    index = build_index(ticker_to_prices)
    while True:
        selected_ticker = input("Type a ticker from NASDAQ, like AAPL: ")
        if selected_ticker not in ticker_to_prices:
            print(f"Missing {selected_ticker}, try again")
            continue
        search_and_print(index, ticker_to_prices, selected_ticker)


if __name__ == "__main__":
    with suppress(EOFError, KeyboardInterrupt):
        main()
