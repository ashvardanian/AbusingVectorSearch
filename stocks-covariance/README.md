# Fake Diversity Detector

Eight famous companies from five industries look like a diverse portfolio, until you compare how their prices move.
This demo abuses vector search to name the holdings that are secretly one bet, and the outside companies that each of them shadows.
It describes past prices only, and says nothing about what to buy or sell.

Look at the first line, then at how every holding has a twin in the same portfolio:

```text
8 holdings in 5 industries swing like 1.3 unrelated stocks

Holding   Closest holding   Closest outside stocks, by correlation without the market
AAPL      MSFT 0.62         AMP 0.57, GLW 0.57, TROW 0.56, APH 0.54
MSFT      AAPL 0.62         ADBE 0.73, ANSS 0.72, VRSN 0.68, PYPL 0.68
JPM       BAC 0.86          PNC 0.81, C 0.78, GS 0.76, MS 0.76
BAC       JPM 0.86          PNC 0.82, AMP 0.82, MS 0.80, C 0.77
XOM       CVX 0.53          EQNR 0.64, EMR 0.55, COP 0.53, BP 0.52
CVX       XOM 0.53          AGO 0.64, KMI 0.63, COP 0.61, MNR 0.58
KO        PEP 0.64          CMS 0.67, LNT 0.67, AWK 0.66, DUK 0.65
PEP       KO 0.64           XEL 0.79, POR 0.79, IDA 0.77, CMS 0.76
```

## How It Works

Each company is a vector of 256 numbers, one per trading day, and the distance is a plain dot product.
All the work is in choosing the numbers:

- __Covariance__ says if two prices rise and fall together, and by how much.
  Subtract the mean from each row of prices, and it is their dot product, up to a constant factor.
  It grows with the price itself, so expensive stocks win.
- __Correlation__ is the same product after scaling each centered row to unit length, so only the direction counts, from −1 to 1.
  This demo applies it to returns, the relative changes from day to day.
- __Correlation without the market__ also removes what the average company did each day, as on most days all stocks move together.

The last one takes three lines, where `normalize` centers every row and scales it to unit length:

```python
normalize_returns(prices, end, rows)
rows -= rows.mean(axis=0)
normalize(rows)
```

[USearch](https://github.com/unum-cloud/USearch) links similar vectors into a graph and walks it, so a query meets only a part of all companies.
Its filter keeps the walk going through your own holdings, but leaves them out of the answer.
[NumKong](https://github.com/ashvardanian/NumKong) multiplies all pairs of vectors, which gives the exact answer to compare with.
Both store the numbers as `bf16`, a 16-bit float with the range of a 32-bit one.

## Results

If two companies move together, they should often share an industry.
This is how often the 10 closest companies do:

| Compared by                    | Same industry | Found by USearch |
| :----------------------------- | ------------: | ---------------: |
| Random pairs                   |          3.5% |                … |
| Covariance of prices           |          3.0% |           100.0% |
| Correlation of returns         |         23.6% |            99.6% |
| Correlation without the market |         26.9% |           100.0% |

> 4,017 companies over 256 trading days, up to April 1, 2020.
> "Found by USearch" is the share of the exact 10 closest companies that the graph walk also returns.

- __Raw prices fail.__
  The 2023 version of this demo compared them, and did worse than random pairs, as a few expensive stocks became everyone's neighbors.
- __Links on the same day last.__
  The closest companies of one year keep more than half of their correlation in the following one.
- __Delayed links don't.__
  Matching a company with others a few days later also finds correlations, but they vanish a year later, so nobody reliably followed anybody.
- __The crash makes it look worse.__
  The year includes March 2020, when almost everything fell at once.

| Correlation of the 10 closest | That year | Next year |
| :---------------------------- | --------: | --------: |
| On the same day               |      0.37 |      0.21 |
| 1 to 5 days later             |      0.22 |      0.00 |

A graph is barely needed for one year of these companies, as NumKong multiplies all pairs faster than USearch walks its graph.
With NumPy, ranking those products is the slow part.

The gap grows with more history.
I took many overlapping windows per company, and tuned every search to find nearly all of the exact matches:

| Library    | Hardware      |  Build | Search |
| :--------- | :------------ | -----: | -----: |
| USearch v2 | 6 CPU threads | 13.9 s | 309 ms |
| USearch v3 | 6 CPU threads | 13.8 s | 311 ms |
| USearch v3 | Apple GPU     |  1.4 s |  92 ms |

> 100,425 vectors, 4,017 queries and at least 99.3% recall, on a busy Apple M5 Pro.

Plain Python spends most of its time elsewhere, parsing thousands of CSV files one by one.

## Running It

You need [uv](https://docs.astral.sh/uv/), CMake 4.3 and a C++23 compiler, as both libraries build from source in about a minute.
Two datasets go next to the script:

- [Stock Market Dataset](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset), public domain under CC0, a 548 MB archive with a `stocks` folder.
- [FinanceDatabase](https://github.com/JerBouma/FinanceDatabase), MIT, a 19 MB table of names and industries in `equities.bz2`.

Download both, then type a few tickers when asked:

```sh
curl -L -o stocks.zip https://www.kaggle.com/api/v1/datasets/download/jacksoncrow/stock-market-dataset
unzip -q stocks.zip "stocks/*"
curl -L -O https://github.com/JerBouma/FinanceDatabase/raw/main/compression/equities.bz2
uv run stocks.py
```

On a Mac, the graph can also live on the GPU, which finds nearly all of the exact matches for returns, but misses more of them for raw prices:

```sh
uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all stocks.py --device metal
```

Read more in the [article](https://ashvardanian.com/posts/abusing-vector-search/) and about [USearch](https://www.unum.cloud/engines/usearch).
