# Sampled Matrix Products

Abusing Vector Search for multiplying matrices without computing most of the product.
Take `softmax(s * A @ B.T) @ B`, the attention inside of every language model, where `A` has M rows, `B` has N rows, and both have K columns.
Every row of the result averages the rows of `B`, and the few most similar to a row of `A` get most of the weight.

The largest matrix is the one in the middle, `C = A @ B.T`.
For 10,000 texts and 10 million images, `B` takes 4 GB in `f16`, but `C` would take 400 GB in `f32`.
So nobody holds it whole: an exact product computes `C` tile by tile, and a graph computes a few entries of every row.

The short answer is that a graph can be 13x faster than NumPy, if you accept an error of a few percent, and much larger ones for some rows.
If you have a GPU and need every row right, visit all of `B` there instead.

## Three Dimensions

`C` has M x N entries, and each one sums K products, so the full work is M x N x K.
Each dimension can be sparse, and every library skips other parts of it:

| Library                          | M, rows of `A` | N, rows of `B`    | K, columns    | Used in      |
| :------------------------------- | :------------- | :---------------- | :------------ | :----------- |
| NumPy                            | All            | All               | All           | `matmul.py`  |
| NumKong, dense                   | All            | All               | All           | `matmul.py`  |
| USearch, dense                   | All            | __Closest found__ | All           | `matmul.py`  |
| USearch, dense, on SSDs          | All            | __Closest found__ | All           | `matmul.c99` |
| USearch, dense, on SSDs          | All            | __Closest found__ | All           | `matmul.f90` |
| USearch, NumKong's sparse dot    | All            | __Closest found__ | __Non-zeros__ | `matmul.cpp` |
| Gustavson's algorithm            | All            | __Sharing K__     | __Non-zeros__ | `matmul.cpp` |
| MKL, cuSPARSE, GraphBLAS: SpGEMM | All            | __Sharing K__     | __Non-zeros__ | …            |
| cuSPARSE, GraphBLAS: SDDMM       | __Listed__     | __Listed__        | All           | …            |

> "Sharing K" skips rows of `B` without a common non-zero column, so the product stays exact.
> "Listed" computes only the entries of `C` that the caller asks for.

Only the graph is approximate, as it has to guess which rows of `B` matter for each row of `A`.
In return, neither input needs zeros, and nobody has to list the entries in advance.

## Exact Tiles

The exact ways take `B` in tiles of 10,000 rows.
Every thread computes its part of `C`, turns it into softmax weights, and adds up the rows of the tile with them.
The weights of a tile are relative to its largest product, so merging two tiles rescales the one with the smaller peak.
The softmax stays exact, and 18 threads never hold more than 7.2 GB of `C`.

NumPy has to convert every tile to `f32` first, while [NumKong v8](https://github.com/ashvardanian/NumKong) multiplies `f16` and `bf16` rows directly, and returns `f32`.
Both then add up the rows with NumPy, and both visit every row, so they slow down as `B` grows.

## Sparse Walks

[USearch v3](https://github.com/unum-cloud/USearch) links similar rows of `B` into a graph.
For every row of `A`, a walk moves along the links towards larger products, and `multiply` returns all products it computed on the way:

```python
c = index.on(executor).multiply(a, 0, expansion_factor=256)
c.offsets, c.keys, c.scores  # where rows of C start, their columns, and their entries
```

That is a sparse matrix in the common CSR layout, and all missing entries count as zero weights.
The expansion is how many candidates a walk keeps in sight, so a larger one computes more entries and takes longer.

## Speed and Accuracy

These are 10,000 texts by 10 million images from Yandex Text-to-Image, with 200 columns in `f16` and a sharpness `s` of 100:

| Way to multiply        | Entries per row | Memory for `C` | Median error | Worst 10% | Rows/s |
| :--------------------- | --------------: | -------------: | -----------: | --------: | -----: |
| NumPy, every row       |      10,000,000 |         7.2 GB |       1.3e-6 |    2.9e-6 |    274 |
| NumKong, every row     |      10,000,000 |         7.2 GB |       1.0e-6 |    2.3e-6 |    272 |
| NumKong, GPU attention |      10,000,000 |     not stored |       8.6e-6 |    2.3e-5 |    711 |
| USearch, walk of 256   |     about 3,700 |         0.9 GB |       2.9e-2 |    2.8e-1 |  3,582 |
| USearch, walk of 1024  |    about 11,000 |         2.7 GB |       7.9e-3 |    1.1e-1 |  1,134 |
| USearch, walk of 4096  |    about 36,000 |         8.6 GB |       2.1e-3 |    3.8e-2 |    268 |

> Errors are relative to NumPy in `f64`, and one row in ten exceeds the "worst 10%".
> Medians of three rounds with 18 threads of an Apple M5 Pro, timed while the Mac was busy with other work, so small differences in speed mean little.

Short walks are much faster, but typical rows are off by a few percent, and for one row in a hundred the walk of 256 misses by about as much as the answer itself.
Longer walks help slowly, and with 4,096 candidates they are no faster than NumPy.

More rows make the exact ways slower and the walks less accurate:

| Way to multiply        | Rows/s, 1M | Rows/s, 10M | Median error, 1M | Median error, 10M |
| :--------------------- | ---------: | ----------: | ---------------: | ----------------: |
| NumPy, every row       |      2,643 |         274 |           1.6e-6 |            1.3e-6 |
| NumKong, GPU attention |      6,949 |         711 |           1.7e-5 |            8.6e-6 |
| USearch, walk of 256   |      4,214 |       3,582 |           5.6e-3 |            2.9e-2 |
| USearch, walk of 1024  |      1,318 |       1,134 |           8.7e-4 |            7.9e-3 |

With a million rows, visiting all of them on the GPU beats even the shortest walk.

## Whole Rows on GPUs

With `--devices metal:0`, the program also visits every row of `B` with the attention of NumKong, in one call per 500,000 rows.
It never stores `C`, needs no graph, and only rounds the softmax weights to the type of `B`, so its errors stay small for every row.
So with a GPU, prefer it unless `B` is large and a short walk is accurate enough for you.

Give the GPU many rows of `A` at once, as a call for 100 of them takes almost as long as for 1,000:

| Rows of `A` in a call | Rows/s, 1M |
| --------------------: | ---------: |
|                   100 |        394 |
|                 1,000 |      3,651 |
|                10,000 |      6,961 |

> Medians of five rounds on the same Mac, whose CPU has matrix units of its own, so NumPy is a strong opponent.

The GPU can walk too, with a graph that takes about half the memory:

| Way to walk           | Median error | Rows/s on the CPU | Rows/s on the GPU |
| :-------------------- | -----------: | ----------------: | ----------------: |
| USearch, walk of 256  |       2.5e-2 |             3,582 |             2,517 |
| USearch, walk of 1024 |       5.5e-3 |             1,134 |             1,088 |
| USearch, walk of 4096 |       1.1e-3 |               268 |               304 |

> The same 10,000 by 10 million rows, with the errors of the GPU.

## Graph Costs

The graph isn't free.
Building it over 10 million rows took 80 seconds on 18 threads, or 65 on the GPU, and on the CPU the index takes 9.8 GB, including its own copy of `B`.
Compared to NumPy, that pays off after about 24,000 rows of `A` with a walk of 256, or 29,000 with a walk of 1024.
So a graph only makes sense when many products share the same `B`.

The sharpness matters just as much.
A softer softmax spreads its weight over many more rows, and no short walk can stand in for them: with 1 million images and a sharpness of 30, the typical error of a walk of 256 is 42%.

## Matrices on SSDs

`matmul.c99` and `matmul.f90` keep `B` on an SSD, so it can be larger than memory.
The first command links the rows of `B` into graphs, one after another, and saves each with a copy of its rows.
The second one walks them, so it only reads the rows on the way, while a dense product has to read all of `B`:

```c
// Traditional: read every row of B, a tile at a time, and compute all entries of C
cblas_gemm_f16f16f32(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1, a, k, b, k, 0, c, n);

// Alternative: read the closest rows of B, and compute their entries of C
usearch_dense_multiply(&(usearch_dense_multiply_t) {.index = index,
                                                    .executor = executor,
                                                    .outcome = &outcome,
                                                    .count = m,
                                                    .left = a,
                                                    .products = &c,
                                                    .arena = arena,
                                                    .expansion_factor = 256});
```

Fortran makes the same calls through `usearch.f90`, a module that describes the C interface of USearch.
Both programs share their files, and are equally accurate.

These are the same 10 million images, for different numbers of texts:

| Rows of `A` | MKL, time | Graph, time | MKL, read | Graph, read | Graph, median error | Graph, worst 10% |
| ----------: | --------: | ----------: | --------: | ----------: | ------------------: | ---------------: |
|           1 |    0.59 s |      0.32 s |    4.0 GB |      0.2 GB |              3.0e-3 |                … |
|          10 |    0.60 s |      1.29 s |    4.0 GB |      0.4 GB |              5.4e-2 |           2.8e-1 |
|          30 |    0.60 s |      1.70 s |    4.0 GB |      0.6 GB |              1.1e-2 |           1.8e-1 |
|         100 |    0.84 s |      4.23 s |    4.0 GB |      1.5 GB |              2.1e-2 |           2.1e-1 |
|       1,000 |    6.65 s |     39.00 s |    4.0 GB |     13.0 GB |              2.7e-2 |           2.6e-1 |

> Intel Core i9-13950HX with a Crucial T710, 20 threads, `f16` inputs, walks of 256, and a sharpness of 100.
> Medians of three rounds, starting with nothing cached, and errors relative to MKL.

The dense way is oneMKL 2026.3, whose `cblas_gemm_f16f16f32` takes `f16` rows as they are.
Each thread reads its own tiles of 2,560 rows of `B` with `O_DIRECT`, multiplies them, and adds up the softmax.
That comparison program isn't included here.

The graph only wins for a single row of `A`, and loses from ten rows on, even where it reads less.
It reads small pieces from all over the SSD, while MKL reads long ones in order.
Most of its time goes into rows that a walk has already read, as the C interface returns products, but not rows, so averaging them reads them again.
So on a fast SSD, read all of `B`, unless you multiply very few rows of `A` at a time.

The graph also has to be linked first, and only then does it need little memory:

| Step                          |  Time |  Memory | Written to the SSD |
| :---------------------------- | ----: | ------: | -----------------: |
| Linking `B`                   | 225 s | 12.8 GB |             5.4 GB |
| Multiplying 1,000 rows of `A` |  39 s |  0.4 GB |                  … |

> The same PC, with all 10 million rows in one graph.

Larger matrices are split into graphs of 10 million rows, so linking never takes more memory than that.
Every walk then visits all of the graphs, which takes longer.
If your rows are longer, or your memory is smaller, lower `rows_per_part_k` at the top of either program.

## Sparse Rows

The C++ program also skips along K.
Every row is a text, every column a word, and [SPLADE](https://github.com/naver/splade) gives a weight to the few words that matter, so over 99% of both inputs are zeros.

USearch has no metric for such rows, but its C++ templates accept any type you can compare.
A node of the graph is a view of a row, with sorted `u16` columns and `bf16` weights, and NumKong adds up the products of the columns that two rows share:

```cpp
using sparse_index_t =
    us::basic::ram_index<sparse_row_t, std::uint32_t, std::uint32_t, nk::f32_t, fu::standard_yield_t>;

nk::sparse_dot(query.columns.data(), row.columns.data(), query.weights.data(), row.weights.data(),
               query.columns.size(), row.columns.size(), &product, capabilities);
```

The exact opponent is Gustavson's algorithm, which only visits rows sharing a column.
There is no softmax here, so the table shows how many of the ten largest entries of every row a walk finds, and how much of the squared norm of `C` its entries hold:

| Way to multiply       | Entries computed | Ten largest found | Squared norm | Rows/s |
| :-------------------- | ---------------: | ----------------: | -----------: | -----: |
| Gustavson's algorithm |             100% |              100% |         100% | 33,766 |
| USearch, walk of 16   |            0.49% |             73.4% |        11.9% | 47,699 |
| USearch, walk of 32   |            0.75% |             81.2% |        16.6% | 34,987 |
| USearch, walk of 64   |            1.26% |             87.3% |        23.6% | 20,926 |
| USearch, walk of 512  |            7.12% |             96.3% |        56.9% |  3,284 |

> 6,980 queries by 100,000 passages of MS MARCO, with 30,109 columns, on 18 threads of an Apple M5 Pro.
> Medians of eight runs on a busy Mac, where the fastest ran two to three times faster than the slowest.

The entries a walk computes hold far more of the norm than a random sample of the same size would.
Still, only the shortest walk is clearly faster, by about 1.4x, and it misses a quarter of the largest entries.
Over 80% of the time goes into intersecting rows, and for one row of `A` that walk reads about 86,000 stored entries, only 3x fewer than the 256,000 matches the exact way adds up.
Its graph takes 18 seconds to build, against 0.06 to transpose `B` for the exact way, so on a `B` this small and sparse, use the exact one.

## Running Python

You need [uv](https://docs.astral.sh/uv/), CMake 4.3 and a C++23 compiler, as both libraries build from source.
The data is [Yandex Text-to-Image](https://big-ann-benchmarks.com/neurips21.html), licensed under CC BY 4.0.
It has a billion images, so these commands download only the first million and 10,000 texts, 808 MB together:

```sh
url=https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I
curl -r 0-800000007 $url/base.1B.fbin -o base.1M.fbin
curl -r 0-8000007 $url/query.public.100K.fbin -o query.10K.fbin
uv run matmul.py
```

For the large table, download 8 GB of images, and leave about 23 GB of memory free:

```sh
curl -r 0-8000000007 $url/base.1B.fbin -o base.10M.fbin
uv run matmul.py --right base.10M.fbin --right-rows 10000000
```

The tables use `--left-rows 10000`, which takes about 13 GB more.

Add `--dtype bfloat16` for the other type of inputs, or `--sharpness 30` for a softer softmax.
To use a GPU, build both libraries with its kernels, like these for Apple:

```sh
uv run --config-settings-package numkong:cmake.define.NUMKONG_METAL_ARCH=all \
    --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all matmul.py --devices metal:0
```

## Running C++

You need the same CMake and compiler, and CMake downloads the libraries.
The program compiles with GCC 15, Clang 22 and Apple Clang, while Windows is untested.
The data is the sparse track of [BigANN 2023](https://big-ann-benchmarks.com/neurips23.html), and MS MARCO is free for non-commercial use only.
These commands download 69 MB, build the program, and run it:

```sh
url=https://storage.googleapis.com/ann-challenge-sparse-vectors/csr
curl -O $url/base_small.csr.gz -O $url/queries.dev.csr.gz
gunzip base_small.csr.gz queries.dev.csr.gz
cmake -B build_release && cmake --build build_release --target matmul
build_release/matmul
```

Use `--left` and `--right` to multiply your own files in the same format, and `--threads` to leave some cores free.

## Threads for Averages

Once the walks are done, threads read the rows of `B` and average them.
The C99 program starts them with [ForkUnion v4](https://github.com/ashvardanian/ForkUnion), and the Fortran one with OpenMP, so you can compare both side by side:

```c
// OpenMP: the compiler turns a loop into threads
#pragma omp parallel for schedule(dynamic)
for (size_t row = 0; row < rows; ++row) average_row(&averaging, row);

// ForkUnion: a library calls a function from its threads
fu_pool_for_n_dynamic(pool, rows, average_rows, &averaging);
```

Before that, both put the threads of USearch to sleep, as they would otherwise spin until its next call:

| Threads of the loop       | Time | CPU time |
| :------------------------ | ---: | -------: |
| OpenMP, USearch spinning  | 38 s |    952 s |
| OpenMP, USearch asleep    | 32 s |    190 s |
| ForkUnion, USearch asleep | 31 s |    189 s |

> The C99 program with either library, averaging for 1,000 rows of `A` on the same PC with 20 threads.

## Running on SSDs

You need the same tools as for C++.
Fortran is optional, needs OpenMP, and was tested with GFortran 16.2 and Flang 23.1.
CMake skips its program if either is missing, and says so.
Both run on Linux and macOS, though only small matrices were tried on macOS, and Windows is untested.

Both read `f16` or `bf16`, so convert the images and texts that you downloaded for Python, with `uv run --no-project --with numpy python`:

```python
import numpy as np

for name in ("base.10M", "query.10K"):
    with open(f"{name}.fbin", "rb") as wide, open(f"{name}.f16.bin", "wb") as narrow:
        narrow.write(wide.read(8))  # The numbers of rows and columns stay as they are
        while block := wide.read(1 << 24):
            narrow.write(np.frombuffer(block, np.float32).astype(np.float16).tobytes())
```

Then link the 10 million images, which takes 12.8 GB of memory, and multiply:

```sh
cmake -B build_release && cmake --build build_release --target matmul_c99
build_release/matmul_c99 build base.10M.f16.bin 10000000 f16 base.10M.safegraphs.json
build_release/matmul_c99 multiply query.10K.f16.bin 1000 f16 base.10M.safegraphs.json result.fbin
```

Add a number of threads as the last argument to leave some cores free.
For Fortran, replace `matmul_c99` with `matmul_fortran`, and set `OMP_NUM_THREADS` instead.
On macOS, GFortran comes with `brew install gcc`.

Read more in the article on [abusing vector search](https://ashvardanian.com/posts/abusing-vector-search/), or about the engine at https://www.unum.cloud/engines/usearch.
