# Never Forget a Face

Abusing Vector Search for never forgetting a face.
Given one new photo, this demo finds that person among everyone it has met, or admits that they are a stranger.

It has seen a single photo of each person, and is then shown new photos of them, mixed with people it never met.
Look at the last two lines, as they are different mistakes: calling somebody by the wrong name, and greeting a stranger as a friend.

```text
Enrolled 1680 photos, accepting distances below 0.537
Known people ranked first                   1642 of  1680   97.74%
Known people ranked first and accepted      1585 of  1680   94.35%
Known people accepted as somebody else         9 of  1680    0.54%
Unseen strangers accepted as somebody         39 of  2034    1.92%
```

## How It Works

This is vector search in its most ordinary form: one vector per photo, and a built-in distance.
What it adds is a way to say "nobody".

- __OpenCV__ finds the face with YuNet, a small neural network, and 5 landmarks on it: the eyes, the tip of the nose and the corners of the mouth.
  Those landmarks are only used to turn and scale the face into a standard position.
- __ONNX Runtime__ runs SFace, a larger network, on the CPU or in batches on a GPU.
  It describes the aligned face with 128 numbers, called an embedding, trained to be similar for photos of one person.
- __USearch__ stores one embedding per enrolled photo in 16-bit `f16` numbers, with the person as the key.
  It compares a new face to every enrolled one by default, as a wrong name may cost more than a slow answer.
  With `--traversal walk` it follows a graph of similar faces instead, and visits only a few of them.
- __NumKong__ measures the angle between the two faces of every official test pair.
- __NumPy__ picks the threshold and counts the mistakes.

Embeddings are compared by the angle between them, as SFace was trained to spread people over a sphere.
The angle ignores how long a vector is, so nothing has to be normalized first.

The nearest neighbor always exists, even for a stranger, so the search alone would greet everyone as somebody.
The demo therefore learns a threshold from strangers it is allowed to see, and tests it on others:

```python
index.insert(people, embeddings)
_, distances = identify(strangers[::2])
threshold = np.sort(distances)[int(len(distances) * 0.01)]
```

## Results

All photos of Labeled Faces in the Wild were used.
People with one photo play the strangers, and everyone else is looked up by their last photo.

| Share of lookups                  | Embedding | 2 photos each | Landmarks |
| :-------------------------------- | --------: | ------------: | --------: |
| Known people ranked first         |    97.74% |        98.75% |     0.30% |
| Known people ranked and accepted  |    94.35% |        96.37% |     0.00% |
| Known people given a wrong name   |     0.54% |         0.30% |     1.07% |
| Strangers accepted as somebody    |     1.92% |         2.21% |     1.23% |

- __Wrong names__ are rare, as most people it isn't sure about are turned away as strangers.
- __Strangers__ still slip through more often than the threshold aims for.
  Only a few of them decide where it lands, so it moves with the split.
- __Without a threshold__ every stranger would be accepted as somebody.
- __Landmarks__ alone, compared by Euclidean distance, barely beat guessing.
  Where they sit probably says more about the pose than the person, so the embedding does nearly all the work.
- __The embeddings__ tell the official pairs apart about as well as SFace's authors published.

Finding and embedding the faces takes nearly all of the time, and all the searches together a fraction of a second.
With so few people, comparing a face to every enrolled one is even faster than walking the graph, and never misses the nearest one.
That stayed true with all 13,233 photos enrolled, on 4 threads or the GPU of a busy Apple M5 Pro:

| 10 closest faces      |   Time | Recall |
| :-------------------- | -----: | -----: |
| USearch v2 graph walk | 202 ms |  97.3% |
| USearch v3 graph walk | 253 ms |  96.0% |
| USearch v2 exact scan | 950 ms |  99.7% |
| USearch v3 exact scan |  72 ms |  99.7% |
| USearch v3 on Metal   |  21 ms |  94.1% |

> Measured outside the demo in `bf16`, with the photos enrolled in random order.

The demo stores `f16` instead, which takes the same space and misses even fewer of them when scanning.
Shuffle photos before loading many at once on the GPU, as enrolling them person by person made it miss far more.
The graph is meant for larger galleries, which weren't measured here.

These photos show public figures, mostly well lit and facing the camera, so expect more mistakes elsewhere.

## Running It

You need [uv](https://docs.astral.sh/uv/), CMake 4.3 or newer, and a C++23 compiler, as USearch is built from source.
Download the photos, 181 MB, and the official pairs:

```sh
curl -L -o lfw.tgz https://ndownloader.figshare.com/files/5976018 && tar -xzf lfw.tgz
curl -L -o pairs.txt https://ndownloader.figshare.com/files/5976006
```

The photos come without a clear license, so they are linked here and not included.
Then download both models, 39 MB:

```sh
models=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
curl -L -O $models/face_detection_yunet/face_detection_yunet_2026may.onnx
curl -L -O $models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) has the MIT license, and [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) the Apache 2.0 license.
Each command fills one column of the table:

```sh
uv run faces.py --pairs pairs.txt
uv run faces.py --photos-per-person 2
uv run faces.py --features landmarks
```

Add `--traversal walk` to search by the graph, which is also the only way to search on an Apple GPU.
`--devices` moves both SFace and the search there:

```sh
uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all \
  faces.py --devices metal:0 --traversal walk
```

`--devices cuda:0,cuda:1` spreads both over Nvidia GPUs, but wasn't tested yet.
It needs `onnxruntime-gpu` in place of `onnxruntime` in `pyproject.toml`, and USearch built with `USEARCH_CUDA_ARCH=all`.

Face embeddings are biometric data, which many laws protect, so a real use needs the consent of the people in it.

## In C++

The C++23 version has the same flags and prints the same scores.
ForkUnion hands out the photos to threads, each with its own copy of the face detector, while all share one SFace.
Each thread takes 8 photos in a row for a GPU, so ONNX Runtime can write their embeddings straight into the NumKong matrix.

OpenCV has its own way to compare two faces, `FaceRecognizerSF::match`.
It overwrites both embeddings with vectors of unit length, so copy them first if you need the originals.
NumKong leaves them as they are, and compared all 6,000 official pairs faster:

| Comparing 6,000 pairs    |    Time | Largest error |
| :----------------------- | ------: | ------------: |
| OpenCV, one by one       | 3.88 ms |         9e-08 |
| NumKong, one by one      | 0.99 ms |         6e-16 |
| NumKong, all in one call | 0.17 ms |         6e-16 |

> Both were measured from Python outside the demo, on one thread of a busy Apple M5 Pro, with errors against `f64`.

It compiles with GCC 15, Clang 22 and Apple Clang, while Windows is untested.
It needs OpenCV v5, ONNX and ONNX Runtime.
On a Mac, `brew install opencv` provides the first two, and Microsoft the third:

```sh
brew install opencv
runtime=onnxruntime-osx-arm64-1.32.0
curl -L https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/$runtime.tgz | tar -xz
cmake -B build_metal -D CMAKE_PREFIX_PATH=$PWD/$runtime -D USEARCH_METAL_ARCH=all
cmake --build build_metal --target faces
build_metal/faces --pairs pairs.txt
build_metal/faces --pairs pairs.txt --devices metal:0 --traversal walk
```

`brew install onnxruntime` works too, but took much more CPU time to embed faces without a GPU.

Read more in the [article](https://ashvardanian.com/posts/abusing-vector-search/), and about the engine on the [USearch page](https://www.unum.cloud/engines/usearch).
