# Sparse Matrix Products

Abusing Vector Search for multiplying matrices without computing most of the product.
The product is `C = A @ B.T`, where `A` has M rows, `B` has N rows, and both have K columns.
A traditional one computes all M x N entries of `C`, while ours only computes those that a graph finds worth it.

```python
# Traditional: a dense matrix with every entry
c = a.astype(np.float32) @ b.astype(np.float32).T

# Alternative: a sparse matrix with the entries that a walk visits
index.on(executor).insert(np.arange(len(b), dtype=np.uint64), b)
c = index.on(executor).multiply(a, 0, expansion_factor=256)
```

## Three Dimensions

`C` has M x N entries, and each one sums K products, so the full work is M x N x K.
Each dimension can be sparse, and every library skips other parts of it:

| Library                          | M, rows of `A` | N, rows of `B`    | K, columns    | Used in       |
| :------------------------------- | :------------- | :---------------- | :------------ | :------------ |
| NumPy                            | All            | All               | All           | `matmul.py`   |
| NumKong, dense                   | All            | All               | All           | `matmul.py`   |
| MAX, dense                       | All            | All               | All           | `matmul.mojo` |
| USearch, dense                   | All            | __Closest found__ | All           | `matmul.py`   |
| USearch, dense                   | All            | __Closest found__ | All           | `matmul.mojo` |
| USearch, dense, on SSDs          | All            | __Closest found__ | All           | `matmul.c99`  |
| USearch, dense, on SSDs          | All            | __Closest found__ | All           | `matmul.f90`  |
| USearch, NumKong's sparse dot    | All            | __Closest found__ | __Non-zeros__ | `matmul.cpp`  |
| Gustavson's algorithm            | All            | __Sharing K__     | __Non-zeros__ | `matmul.cpp`  |
| MKL, cuSPARSE, GraphBLAS: SpGEMM | All            | __Sharing K__     | __Non-zeros__ | …             |
| cuSPARSE, GraphBLAS: SDDMM       | __Listed__     | __Listed__        | All           | …             |

> "Sharing K" skips rows of `B` without a common non-zero column, so the product stays exact.
> "Listed" computes only the entries of `C` that the caller asks for.

Only the graph is approximate, as it has to guess which rows of `B` matter for each row of `A`.
In return, neither input needs zeros, and nobody has to list the entries in advance.

## Output Format

The sparse `C` is a compressed sparse row matrix, or CSR, the common format of SciPy, MKL and cuSPARSE.
Here is one with 2 rows of `A` and 5 rows of `B`, where each walk skips some entries:

```text
Traditional, every entry        Alternative, only visited entries

0.9  0.1  0.3  0.8  0.0         0.9   …    …   0.8   …
0.2  0.7  0.1  0.0  0.6         0.2  0.7   …    …   0.6
```

The dense one stores 10 numbers, and the place of each tells its row and column.
The sparse one stores 5, so it also needs their columns, and where every row starts:

```cpp
std::array<float, 10> dense {0.9f, 0.1f, 0.3f, 0.8f, 0.0f, //
                             0.2f, 0.7f, 0.1f, 0.0f, 0.6f};

std::array<float, 5> values {0.8f, 0.9f, 0.7f, 0.6f, 0.2f};
std::array<std::uint32_t, 5> columns {3, 0, 1, 4, 0};
std::array<std::size_t, 3> offsets {0, 2, 5}; // row 0 is [0, 2), and row 1 is [2, 5)

for (std::size_t row = 0; row != 2; ++row)
    for (std::size_t entry = offsets[row]; entry != offsets[row + 1]; ++entry)
        assert(values[entry] == dense[row * 5 + columns[entry]]);
```

USearch returns the same three arrays, called `scores`, `keys` and `offsets`, with three differences:

- Columns are the keys that the rows of `B` were inserted with, which take 16 bytes in USearch instead of 4.
- Scores are computed in `f32`, but the C library and all bindings return them in `f64`, one type for all metrics.
  Only the C++ templates return `f32` directly.
- Entries of a row come in the order of the walk, and not sorted by column.

A missing entry is unknown, and not zero, as it would be in other sparse matrices.
With 24 bytes per entry instead of 4, the sparse `C` is smaller once a walk visits less than a sixth of `B`:

| Way to multiply       | Entries per row | Memory for `C` |
| :-------------------- | --------------: | -------------: |
| Dense, in `f32`       |      10,000,000 |         400 GB |
| USearch, walk of 256  |     about 3,700 |         0.9 GB |
| USearch, walk of 1024 |    about 11,000 |         2.7 GB |
| USearch, walk of 4096 |    about 36,000 |         8.6 GB |

> 10,000 texts by 10 million images from Yandex Text-to-Image.

## Input Types

Three types matter: how the rows are stored, how a product is summed, and what `C` holds.
Every way to multiply starts from the same `f32` rows, and some round them to 16 bits first:

| Way to multiply | Rows of `A` and `B` | Sums and `C` | Shape of `C` | Role                          |
| :-------------- | :------------------ | :----------- | :----------- | :---------------------------- |
| NumKong         | `f64`               | `f64`        | Dense        | Right answer for all errors   |
| NumKong         | `f32`               | `f64`        | Dense        | Traditional, but most precise |
| NumPy           | `f32`               | `f32`        | Dense        | Traditional                   |
| NumKong         | `f16` or `bf16`     | `f32`        | Dense        | Traditional, but narrow       |
| USearch         | `f16` or `bf16`     | `f32`        | Sparse       | Alternative                   |

For `f64` rows, NumKong also tracks the rounding errors of its sums, so that product serves as the right answer.
The narrow dense products show what 16-bit rows change, while USearch shows what skipping rows adds to that.
A dense product can also be stored in `f16`, but then every entry of `C` is rounded to three digits, so that isn't compared.

## Speed and Accuracy

Scientific measurements often repeat a signal, contaminated with white noise, and pile up into very large matrices.
A dense product compares all of them, so most of its entries are products of noise, where the clean signals would give zero.
A walk rarely visits those entries, so a sparse product can be closer to that of the clean signals.

By default, the program makes such measurements up: it picks one of 500 orthogonal signals for every row, and adds as much noise.
Real signals are rarely orthogonal, but here the right answer is known, and the program prints two errors.
Both are root mean squares of the differences from an `f64` product:

- __Without noise__ compares all entries of `C` with the product of the clean signals, and missing ones count as zeros.
  A walk can't tell what it missed, but most entries of this product really are close to zero.
- __Same rows__ compares the computed entries with the product of the same noisy rows, so it only shows the rounding of types.

| Way to multiply       | Types          | Entries per row | Without noise | Same rows |    `C` | Rows/s |
| :-------------------- | :------------- | --------------: | ------------: | --------: | -----: | -----: |
| Only zeros            |                |               0 |         0.045 |           |        |        |
| NumKong               | `f32` → `f64`  |       1,000,000 |         0.076 |     2e-17 |   8 GB |    170 |
| NumPy                 | `f32` → `f32`  |       1,000,000 |         0.076 |      3e-8 |   4 GB |    580 |
| NumKong               | `f16` → `f32`  |       1,000,000 |         0.076 |      3e-5 |   4 GB |    470 |
| USearch, walk of 64   | `f16` → `f32`  |           1,300 |         0.039 |      3e-5 |  31 MB | 13,000 |
| USearch, walk of 256  | `f16` → `f32`  |           2,700 |         0.029 |      3e-5 |  65 MB |  6,100 |
| USearch, walk of 1024 | `f16` → `f32`  |           4,800 |         0.021 |      3e-5 | 110 MB |  2,000 |
| NumKong               | `bf16` → `f32` |       1,000,000 |         0.076 |      2e-4 |   4 GB |    430 |
| USearch, walk of 64   | `bf16` → `f32` |           1,300 |         0.038 |      2e-4 |  31 MB | 15,000 |
| USearch, walk of 256  | `bf16` → `f32` |           2,700 |         0.029 |      2e-4 |  65 MB |  6,300 |
| USearch, walk of 1024 | `bf16` → `f32` |           4,700 |         0.021 |      2e-4 | 110 MB |  2,200 |

> 1,000 by 1 million synthetic measurements with 512 columns, on 20 threads of an Intel Core i9-13950HX.

The arithmetic of 16-bit rows is less precise than that of `f32`, as the second error shows.
The gain comes only from leaving out entries that hold nothing but noise.
Zeroing all entries under 0.5 in the dense product helps even more, and brings its first error down to 0.003.
But that still computes every entry first, and somebody has to choose the 0.5.
On this PC, every walk is also faster than every dense product, but only once the graph is built.

A sparse product is the wrong choice for other inputs:

- With many measurements of each signal and short walks, most of them are never visited, and every missing one is an error.
- With signals that overlap, unrelated rows have products too, and a walk leaves them out.
- Without noise to leave out, a missing entry can only be an error.

Embeddings of texts and images are such inputs, as nearly all of their products matter.
Nobody knows them without noise, so here the first error compares all entries with the `f64` product of the same rows:

| Way to multiply       | Types          | Entries per row | All entries | Same rows |    `C` | Rows/s |
| :-------------------- | :------------- | --------------: | ----------: | --------: | -----: | -----: |
| Only zeros            |                |               0 |       0.148 |           |        |        |
| NumKong               | `f32` → `f64`  |       1,000,000 |       0.000 |     2e-17 |   8 GB |    370 |
| NumPy                 | `f32` → `f32`  |       1,000,000 |       0.000 |      3e-8 |   4 GB |  1,300 |
| NumKong               | `f16` → `f32`  |       1,000,000 |       0.000 |      2e-5 |   4 GB |    840 |
| USearch, walk of 64   | `f16` → `f32`  |           1,100 |       0.148 |      2e-5 |  27 MB | 25,000 |
| USearch, walk of 256  | `f16` → `f32`  |           3,100 |       0.147 |      2e-5 |  74 MB |  7,800 |
| USearch, walk of 1024 | `f16` → `f32`  |           9,600 |       0.145 |      2e-5 | 230 MB |  1,800 |
| NumKong               | `bf16` → `f32` |       1,000,000 |       0.000 |      2e-4 |   4 GB |    810 |
| USearch, walk of 64   | `bf16` → `f32` |           1,100 |       0.148 |      2e-4 |  27 MB | 28,000 |
| USearch, walk of 256  | `bf16` → `f32` |           3,100 |       0.147 |      2e-4 |  74 MB |  8,700 |
| USearch, walk of 1024 | `bf16` → `f32` |           9,600 |       0.145 |      2e-4 | 230 MB |  1,900 |

> 1,000 texts by 1 million images from Yandex Text-to-Image, with 200 columns, on 20 threads of an Intel Core i9-13950HX.

The sparse products are hardly closer than a matrix of only zeros, so use a dense one here.

The program multiplies `B` in tiles of 50,000 rows, as a whole dense `C` may not fit in memory.
Speeds leave out packing `B` for NumKong and building the graph for USearch, which the program prints separately.
The graph isn't free: for the synthetic `B` it takes 51 seconds in `f16`, enough for NumPy to multiply about 30,000 rows of `A`.
Over 10 million images with 200 columns it takes 80 seconds on an Apple M5 Pro, and 9.8 GB with its own copy of `B`.
So it only makes sense when many products share the same `B`.

## Matrices on SSDs

`matmul.c99` and `matmul.f90` compute the same sparse `C`, but keep `B` on an SSD, so it can be larger than memory.
The first command links the rows of `B` into graphs, one after another, and saves each with a copy of its rows.
The second one walks them, reading small pieces from all over the SSD, while a dense product reads all of `B` once, in order.
So walks pay off most for few rows of `A`, and with many of them, long walks take more time than a dense product:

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
Both write `C` in the same CSR layout as the inputs of `matmul.cpp`, but the entries of a row aren't sorted by column.
The table compares them with a dense product, over measurements like the synthetic ones above, but far more of them:

| Rows of `A` | MKL, time | Walk of 64 | Walk of 256 | MKL, read | Walk of 64 | Walk of 256 |
| ----------: | --------: | ---------: | ----------: | --------: | ---------: | ----------: |
|           1 |     3.0 s |      0.2 s |       0.2 s |   20.5 GB |     0.2 GB |      0.2 GB |
|          10 |     3.0 s |      0.3 s |       0.5 s |   20.5 GB |     0.5 GB |      0.9 GB |
|         100 |     3.6 s |      1.5 s |       3.1 s |   20.5 GB |     3.1 GB |      6.4 GB |
|       1,000 |    24.7 s |     13.5 s |      29.5 s |   20.5 GB |    28.7 GB |     62.0 GB |

> 10 million measurements of 1,000 signals in `f16`, with 1,024 columns, on an Intel Core i9-13950HX with a Crucial T710 and 20 threads.
> Every run starts with nothing cached, and its time includes opening the files.

Both walks win up to 100 rows of `A`, and by the most for a single one.
With 1,000 rows, a walk of 64 is still faster, although it reads more than all of `B`, but a walk of 256 is slower than MKL.

Here every signal has 10,000 measurements, so walks miss many of them, and shorter ones miss more.
Still, all of them are closer to the product without noise than the dense one:

| Way to multiply       | Types         | Entries per row | Without noise |   Time |
| :-------------------- | :------------ | --------------: | ------------: | -----: |
| Only zeros            |               |               0 |         0.032 |        |
| MKL                   | `f16` → `f32` |      10,000,000 |         0.054 | 24.7 s |
| USearch, walk of 64   | `f16` → `f32` |           6,100 |         0.026 | 13.5 s |
| USearch, walk of 256  | `f16` → `f32` |          13,000 |         0.019 | 29.5 s |
| USearch, walk of 1024 | `f16` → `f32` |          29,000 |         0.013 | 66.5 s |

> The same input, with 1,000 rows of `A`.

The dense way is oneMKL 2026.3, whose `cblas_gemm_f16f16f32` also takes `f16` rows and returns `f32`.
Neither that program nor the one that makes the input is included here.

The graphs have to be linked first, which takes far longer than any product here, and far more memory:

| Step                          | One graph | All four |  Memory | Written to the SSD |
| :---------------------------- | --------: | -------: | ------: | -----------------: |
| Linking `B`                   |     252 s |  1,014 s |  9.6 GB |                    |
| Refining the links            |      14 s |     55 s |  9.7 GB |                    |
| Saving the graphs             |       4 s |     17 s | 12.8 GB |              22 GB |
| Multiplying 1,000 rows of `A` |           |     30 s |  0.8 GB |             0.1 GB |

> The same PC and input, with walks of 256.

Refining adds about 5% to the time of linking, and lets walks find more of the rows close to them: without it, the error of a walk of 256 is 0.024 instead of 0.019.
Larger matrices are split into graphs of 2.5 million rows, so with 1,024 columns linking takes 12.8 GB of memory for any number of rows, but every walk then visits all graphs.

## Sparse Columns

The C++ program skips along two dimensions: rows of `B`, like the others, and columns where either row has a zero.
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
The table shows how many of the ten largest entries of every row a walk finds, and how much of the squared norm of `C` its entries hold:

| Way to multiply       | Entries computed | Ten largest found | Squared norm | Rows/s |
| :-------------------- | ---------------: | ----------------: | -----------: | -----: |
| Gustavson's algorithm |             100% |              100% |         100% | 34,000 |
| USearch, walk of 16   |            0.49% |             73.4% |        11.9% | 48,000 |
| USearch, walk of 32   |            0.75% |             81.2% |        16.6% | 35,000 |
| USearch, walk of 64   |            1.26% |             87.3% |        23.6% | 21,000 |
| USearch, walk of 512  |            7.12% |             96.3% |        56.9% |  3,300 |

> 6,980 queries by 100,000 passages of MS MARCO, with 30,109 columns, on 18 threads of an Apple M5 Pro.

The entries a walk computes hold far more of the norm than a random sample of the same size would.
Only the shortest walk is faster, and it misses a quarter of the largest entries.
Over 80% of the time goes into intersecting rows, and for one row of `A` that walk reads about 86,000 stored entries, only 3x fewer than the 256,000 matches the exact way adds up.
Its graph takes 18 seconds to build, against 0.06 to transpose `B` for the exact way, so on a `B` this small and sparse, use the exact one.

## Running Python

You need [uv](https://docs.astral.sh/uv/), CMake 4.3 and a C++23 compiler, as both libraries build from source.
The synthetic measurements need no download, and the program takes 5 GB of memory:

```sh
uv run matmul.py
```

Add `--dtype bf16` for only one type of rows, `--expansion 128,512` for walks of other lengths, or `--left-rows` and `--right-rows` for other sizes.
Pass your own rows with `--left` and `--right`, like those of [Yandex Text-to-Image](https://big-ann-benchmarks.com/neurips21.html), licensed under CC BY 4.0.
It has a billion images, so these commands download only the first million and 10,000 texts, 808 MB together:

```sh
url=https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I
curl -r 0-800000007 $url/base.1B.fbin -o base.1M.fbin
curl -r 0-8000007 $url/query.public.100K.fbin -o query.10K.fbin
uv run matmul.py --left query.10K.fbin --right base.1M.fbin
```

To use a GPU, build both libraries with its kernels, like these for Apple:

```sh
uv run --config-settings-package numkong:cmake.define.NUMKONG_METAL_ARCH=all \
    --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all matmul.py --devices metal:0
```

## Running Mojo

You need [Pixi](https://pixi.sh/), which installs Mojo and MAX, and the same CMake and compiler as above, which first build USearch as a shared library:

```sh
cmake -B build_release && cmake --build build_release --target usearch_shared
pixi run mojo build --Werror -I build_release/_deps/usearch-src/mojo -Xlinker -rpath -Xlinker "$PWD/build_release" \
    matmul.mojo -o build_release/matmul_mojo
build_release/matmul_mojo
```

It compares the matrix product of MAX with the same walks over the same kind of measurements, and its errors match those of `matmul.py`.
The flags are the same, too, except for `--left`, `--right` and `--devices`.
The program was only tested on macOS.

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

Use `--left` and `--right` to multiply your own files in the same format, `--expansion 16,64` to choose the walks, and `--threads` to leave some cores free.

## Running on SSDs

You need the same tools as for C++.
Fortran is optional, and was tested with GFortran 16.2 and Flang 23.1.
CMake skips its program without a compiler, and says so.
Both run on Linux and macOS, though only small matrices were tried on macOS, and Windows is untested.

The images and texts are the ones for Python, but 10 million rows take 8 GB:

```sh
curl -r 0-8000000007 $url/base.1B.fbin -o base.10M.fbin
```

Both read `f16` or `bf16`, so convert both files with `uv run --no-project --with numpy python`:

```python
import numpy as np

for name in ("base.10M", "query.10K"):
    with open(f"{name}.fbin", "rb") as wide, open(f"{name}.f16.bin", "wb") as narrow:
        narrow.write(wide.read(8))  # The numbers of rows and columns stay as they are
        while block := wide.read(1 << 24):
            narrow.write(np.frombuffer(block, np.float32).astype(np.float16).tobytes())
```

Then link the 10 million images, and multiply:

```sh
cmake -B build_release && cmake --build build_release --target matmul_c99
build_release/matmul_c99 build base.10M.f16.bin 10000000 f16 base.10M.safegraphs.json
build_release/matmul_c99 multiply query.10K.f16.bin 1000 f16 base.10M.safegraphs.json result.csr
```

Add a number of threads as the last argument to leave some cores free.
For Fortran, replace `matmul_c99` with `matmul_fortran`.
On macOS, GFortran comes with `brew install gcc`.

Read more in the article on [abusing vector search](https://ashvardanian.com/posts/abusing-vector-search/), or about the engine at https://www.unum.cloud/engines/usearch.
