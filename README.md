# Abusing Vector Search

Everyone thinks that vector search and nearest-neighbor structures are just memory for chatbots.
They aren't.
Those are general-purpose graph structures that help navigate arbitrary spaces of "similar" objects, and [it doesn't matter if those are texts, maps, or even chess positions](https://ashvardanian.com/posts/abusing-vector-search/).
In a broad range of search engines, there is one particularly malleable, called [USearch](https://github.com/unum-cloud/USearch), that can be abused in every way and form, such as:

- [`chess-positions`](chess-positions/): navigating chess positions by similarity and possible threats, with a traditional Jaccard distance over bitboards and a custom smooth metric, in Python and C++23.
- [`video-hashes`](video-hashes/): tracing video clips to their source by perceptual hashes, compact enough for petabytes of footage, without ever running a neural network, with [FFmpeg](https://ffmpeg.org) and [NumKong](https://github.com/ashvardanian/NumKong), in Python and C23.
- [`text-quotes`](text-quotes/): searching for quotes inside of a web browser through WebAssembly, comparing raw UTF-8 without tokenizers or embeddings, in Python and C++23.
- [`photo-maps`](photo-maps/): mobile apps listing the attractions in your line of sight, across laser scans of the terrain, in Python, 🔜 Swift, and 🔜 Kotlin.
- [`stocks-covariance`](stocks-covariance/): analyzing stock portfolios through covariance, renormalized into basic dot products, in Python and Rust.
- [`log-lines`](log-lines/): analyzing logs of your Kubernetes cluster through large-scale hashing and MinHashes, in Go and Python.
- [`bio-molecules`](bio-molecules/): analyzing geometric shapes of biological molecules, as well as 🔜 sequence alignments, on CPUs and GPUs, in Python, 🔜 Mojo, and 🔜 Wolfram.
- [`face-biometrics`](face-biometrics/): recognizing faces and rejecting strangers, with [OpenCV](https://opencv.org), [ONNX Runtime](https://onnxruntime.ai), and [NumKong](https://github.com/ashvardanian/NumKong), in Python and C++23.
- [`sparse-matmul`](sparse-matmul/): last but not least, sparse matrix multiplications on CPUs, GPUs, and SSDs, in Python, Mojo, C99, C++23, and Fortran.

> The 🔜 marks parts that are coming soon.

Each folder is its own project, with its own README, datasets, and benchmarks against exact baselines.
The Python ones only need [uv](https://docs.astral.sh/uv/) and a C++ compiler:

```sh
git clone https://github.com/ashvardanian/AbusingVectorSearch
cd AbusingVectorSearch/stocks-covariance
uv run stocks.py --help
```

Exact baselines and most of the math come from [NumKong](https://github.com/ashvardanian/NumKong), string processing from [StringZilla](https://github.com/ashvardanian/StringZilla), containers from [SmashTable](https://github.com/ashvardanian/SmashTable), and multi-threading from [ForkUnion](https://github.com/ashvardanian/ForkUnion).
