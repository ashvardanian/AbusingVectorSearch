# Fake Diversity Detector

Eight famous companies from five industries look like a diverse portfolio, until you compare how their prices move.
This demo abuses vector search to name the holdings that are secretly one bet, and the outside companies that each of them shadows.
It describes past prices only, and says nothing about what to buy or sell.

Look at the first line, then at how every holding has a twin in the same portfolio:

```text
8 holdings in 5 industries swing like 1.3 unrelated stocks

Holding   Closest holding   Closest outside stocks, by rank correlation without the market
AAPL      MSFT 0.50         APH 0.56, NVDA 0.51, INTC 0.51, TXN 0.51
MSFT      AAPL 0.50         ADBE 0.71, SNPS 0.68, GOOGL 0.66, MA 0.65
JPM       BAC 0.78          C 0.74, PNC 0.73, MS 0.73, GS 0.69
BAC       JPM 0.78          C 0.75, MS 0.73, PNC 0.72, MTB 0.69
XOM       CVX 0.56          EQNR 0.58, SLB 0.49, EMR 0.49, EOG 0.48
CVX       XOM 0.56          COP 0.43, BP 0.41, EOG 0.37, CVE 0.37
KO        PEP 0.68          MDLZ 0.57, PG 0.55, CMS 0.55, CHD 0.54
PEP       KO 0.68           MDLZ 0.65, PG 0.65, CL 0.64, NEE 0.59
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
- __Rank correlation__ keeps only the order of those days, from the worst to the best, so one crash or takeover can't outweigh the rest of the year.

A year of 256 trading days has exactly as many ranks as an 8-bit integer has values, so nothing is rounded:

```python
days = np.argsort(rows, axis=1, stable=True)
np.put_along_axis(np.asarray(ranks), days, np.arange(-128, 128, dtype=np.int8)[None], axis=1)
```

[USearch](https://github.com/unum-cloud/USearch) links similar vectors into a graph and walks it, so a query meets only a part of all companies.
Its filter keeps the walk going through your own holdings, but leaves them out of the answer.
[NumKong](https://github.com/ashvardanian/NumKong) multiplies all pairs of vectors, which gives the exact answer to compare with.
Both store ranks as `i8`, and the other numbers as `bf16`, a 16-bit float with the range of a 32-bit one.

## Results

If two companies move together, they should often share an industry.
This is how often the 10 closest companies do:

| Compared by                    | Same industry | Found by USearch |
| :----------------------------- | ------------: | ---------------: |
| Random pairs                   |          3.5% |                … |
| Covariance of prices           |          3.0% |           100.0% |
| Correlation of returns         |         23.6% |            99.6% |
| Correlation without the market |         26.9% |           100.0% |
| Ranks without the market       |         37.4% |           100.0% |

> 4,015 companies over 256 trading days, up to April 1, 2020.
> "Found by USearch" is the share of the exact 10 closest companies that the graph walk also returns.

- __Raw prices fail.__
  The 2023 version of this demo compared them, and did worse than random pairs, as a few expensive stocks became everyone's neighbors.
- __Ranks win.__
  Clipping extreme returns helps almost as much, so the gain comes from ignoring outliers, but ranks need no threshold.
  In each of the four years before, they helped less.
- __Links on the same day last.__
  The closest companies of one year keep more than half of their correlation in the following one.
- __Delayed links don't.__
  Matching a company with others a few days later also finds correlations, but they vanish a year later, so nobody reliably followed anybody.
- __The crash makes it look worse.__
  The year includes March 2020, when almost everything fell at once.

| Rank correlation of the 10 closest | That year | Next year |
| :--------------------------------- | --------: | --------: |
| On the same day                    |      0.38 |      0.25 |
| 1 to 5 days later                  |      0.19 |      0.00 |

A graph is barely needed for one year of these companies, as NumKong multiplies all pairs faster than USearch walks its graph.
With NumPy, ranking those products is the slow part.

The gap grows with more history.
I took many overlapping windows per company, and tuned every search to find nearly all of the exact matches:

| Library    | Hardware      | Build | Search |
| :--------- | :------------ | ----: | -----: |
| USearch v2 | 6 CPU threads |  14 s | 310 ms |
| USearch v3 | 6 CPU threads |  14 s | 310 ms |
| USearch v3 | Apple GPU     | 1.4 s |  92 ms |

> 100,425 vectors, 4,017 queries and at least 99.3% recall, on an Apple M5 Pro.

[Parsing text with Pandas](https://www.unum.cloud/blog/pandas) used to take longer than all of the scoring.
Only the last days of each company matter, so [StringZilla](https://github.com/ashvardanian/StringZilla) maps every CSV into memory, and splits its last fields from the end:

| Loading prices             | CPU time |
| :------------------------- | -------: |
| Pandas, whole files        |    4.3 s |
| Pandas, last lines         |    1.6 s |
| Python `bytes`, last lines |    1.1 s |
| StringZilla v6, last lines |   0.83 s |

> 4,699 CSV files on one thread of an Apple M5 Pro, giving the same prices bit for bit.

## Running It

You need [uv](https://docs.astral.sh/uv/), CMake 4.3 and a C++23 compiler, as all three libraries build from source in about a minute.
Two datasets go next to the script:

- [Stock Market Dataset](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset), public domain under CC0, a 548 MB archive with a `stocks` folder.
- [FinanceDatabase](https://github.com/JerBouma/FinanceDatabase), MIT, a 19 MB table of names and industries, which unpacks into a 111 MB `equities.csv`.

Download and unpack both, then type a few tickers when asked:

```sh
curl -L -o stocks.zip https://www.kaggle.com/api/v1/datasets/download/jacksoncrow/stock-market-dataset
unzip -q stocks.zip "stocks/*"
curl -L -O https://github.com/JerBouma/FinanceDatabase/raw/main/compression/equities.bz2
bunzip2 -c equities.bz2 > equities.csv
uv run stocks.py
```

On a Mac, the graph can also live on the GPU, which finds nearly all of the exact matches for returns, but misses more of them for raw prices:

```sh
uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all stocks.py --devices metal:0
```

Both versions take the same options.
Pass `--traversal scan` to compare every company with all others in USearch, instead of walking the graph, and `--threads` to leave some cores free.
To look for followers that react even later, raise `--max-delay-days`.

The Rust version prints the same tables, needs Rust 1.100, and builds in a few minutes:

```sh
cargo run --release
```

It uses the same three libraries, and reads the same files:

| Whole program |  Time | CPU time | Peak memory |
| :------------ | ----: | -------: | ----------: |
| Python        | 4.6 s |     13 s |      237 MB |
| Rust          | 1.5 s |     11 s |      118 MB |

> On an Apple M5 Pro.

Read more in the [article](https://ashvardanian.com/posts/abusing-vector-search/) and about [USearch](https://www.unum.cloud/engines/usearch).
