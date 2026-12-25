# Viral Clip Tracer

Someone posts 10 seconds of a video, cropped, sped up and with a caption on top, and you want to see the rest.
This demo abuses vector search to find the full video behind that viral clip, without a neural network.
It compares whole clips to whole videos, however many frames each has, with a single call to USearch.

Here is a clip of the Tacoma Narrows Bridge collapse with its edges cut off, sped up, captioned, and shrunk to a thumbnail.
The answer is the page of the film it came from:

```text
$ uv run clips.py --clip viral.mp4
Cut from https://commons.wikimedia.org/?curid=130197
```

## How It Works

A __perceptual hash__ is a short fingerprint of what a picture looks like.
An ordinary hash changes completely when one pixel does, while this one barely changes when the picture is resized, compressed or brightened.
Ours is a __difference hash__: shrink a frame to 8x8 gray pixels, and note whether each pixel is darker or brighter than its neighbors.

FFmpeg does nearly all of it, from decoding and sampling to shrinking.
We call its libraries through PyAV, with the same filters as in this command:

```sh
ffmpeg -i video.webm -vf "fps=4,format=gray,scale=8:8:flags=area" -f rawvideo -
```

What is left are the signs of the differences, -1, 0 or +1, down and across the picture:

```python
steps = [np.diff(pictures, axis=axis).reshape(len(pictures), -1) for axis in (1, 2)]
signs = np.sign(np.concatenate(steps, axis=1)).astype(np.int8)
```

A black screen has no differences, so it turns into zeros, and resembles nothing.

Cropping moves every shape in the picture, which few such fingerprints survive.
So every frame is indexed six times: whole, and cropped to its center and to each of its corners.
A cropped clip is then usually close to one of them, and that needs no other change, as the search picks the best match anyway.

### Comparing Clips

One hash describes one frame, while a video has hundreds of them, and a clip has its own number.
__MaxSim__ compares such bags of vectors directly.
For every frame of the clip it finds the most similar frame of a video, and adds those similarities up.
The video with the largest sum wins, even if most of its frames look nothing like the clip.

Search engines use it to compare a question with a long document, word by word, instead of squeezing the document into one vector.
In USearch v3, all pictures of a video share its key, and one call scores a whole batch of clips:

```python
index = DenseIndex.init_ram(112, DenseMetric.INNER, Scalar.I8)
index.insert(video_of_every_picture, pictures)
matches = index.maxsim(clips, frames_per_clip, 2, expansion_factor=64)
```

MaxSim adds up inner products, and a product of two signs is +1 where the pictures agree, and -1 where they don't.

We ask for two videos, as the runner-up tells if the winner can be trusted.
A real source is far ahead of every other video, while the best of many wrong ones barely leads.

As a baseline, `--method votes` lets every frame vote for the video of its nearest frame.
A vote throws away how close the frame was, and how well it fits every other video.

[PyAV](https://github.com/PyAV-Org/PyAV) decodes, crops and shrinks the videos with FFmpeg's libraries, and makes the damaged clips.
Every core reads its own video in a separate process, and USearch indexes each video as soon as it is ready.
USearch searches, and NumKong multiplies every clip by all pictures, for an exact MaxSim to check the answers.
Neither method looks at the order of the frames, although a real source shows them in the same order as the clip.

## Results

We indexed three quarters of the videos, cut random clips of 10 seconds from each one, and damaged them in every way below.
Clips of the videos left out should match nothing, so any answer we trust there is a false alarm.

| Damage         | Ranked first | And trusted | False alarms |
| :------------- | -----------: | ----------: | -----------: |
| only cut       |       100.0% |       99.1% |         0.0% |
| compressed     |       100.0% |       98.7% |         0.0% |
| captioned      |        99.6% |       95.1% |         0.0% |
| 1.5x faster    |       100.0% |       98.7% |         0.0% |
| 1.5x slower    |       100.0% |       99.1% |         0.0% |
| cropped        |        99.6% |       93.8% |         0.0% |
| all but slower |        96.9% |       84.9% |         0.0% |

> 225 clips of indexed videos per row, and 75 of videos left out for the false alarms.
> The needed lead over the runner-up was picked on another half of the videos.

Compression, captions and speed barely matter, and even cropped clips nearly always find their video.
Doing it all at once still hides some, but those are reported as unsure rather than wrong.

### Crops and Signs

Most of the gain on cropped clips comes from indexing the crops, and the signs of differences add the rest.
They replace an older hash, which kept 64 bits of the slowest waves in a picture:

| Every frame is indexed      | Bytes per frame | Cropped | All but slower |
| :-------------------------- | --------------: | ------: | -------------: |
| whole, as 64 waves          |              64 |   71.1% |          64.4% |
| whole, as 112 signs         |             112 |   82.7% |          77.8% |
| with 5 crops, as 64 waves   |             384 |   97.8% |          96.0% |
| with 5 crops, as 112 signs  |             672 |   99.6% |          96.9% |

> Ranked first by an exact MaxSim, over the same 225 clips per column.

### Fewer Frames

MaxSim needs less evidence than votes do.
This is how they do on the hardest clips, all but slower, when only a few frames of each are compared:

| Frames per clip | Ranked first, MaxSim | Ranked first, votes | False alarms, MaxSim | False alarms, votes |
| --------------: | -------------------: | ------------------: | -------------------: | ------------------: |
|               1 |                81.3% |               77.8% |                 5.3% |              100.0% |
|               2 |                92.0% |               79.6% |                 0.0% |                5.3% |
|               4 |                95.1% |               88.9% |                 0.0% |               29.3% |
|               8 |                97.3% |               94.2% |                 0.0% |               57.3% |
|             all |                96.9% |               96.9% |                 0.0% |               73.3% |

With one frame there is nothing to add up, so both do about the same.
With two, votes often tie, while MaxSim still knows which video fits both frames better.
Votes for a video that was never indexed still pile up on some other one, so their lead says little about the answer.

Sampling more frames of every second doesn't help either, but indexing them takes much longer:

| Frames per second | Frames per clip | Ranked first | And trusted | Time, Python | Time, C |
| ----------------: | --------------: | -----------: | ----------: | -----------: | ------: |
|                 1 |             100 |          95% |         76% |         25 s |    13 s |
|                 4 |              10 |          96% |         84% |         29 s |    19 s |
|                 4 |             100 |          96% |         84% |         33 s |    28 s |
|                30 |              10 |          95% |         82% |        260 s |   170 s |
|                30 |             100 |          96% |         81% |        410 s |   340 s |

> The same hardest clips, and whole runs with the exact check, on an Intel Core i9-13950HX with 20 threads.

The graph finds the same video as an exact MaxSim on nearly all clips, and pays off with much larger collections.

## Running It

You need [uv](https://docs.astral.sh/uv/) and a compiler with C++23 support, as USearch builds from source.
PyAV brings its own FFmpeg.

First, download 200 videos of 20 seconds to 3 minutes from the [Media of the Day](https://commons.wikimedia.org/wiki/Category:Media_of_the_day) on Wikimedia Commons.
They take 432 MB, and about 40 minutes, as Wikimedia limits the rate:

```sh
uv run download.py
```

The first run then spends a few minutes on cutting and damaging clips, and later ones reuse them:

```sh
uv run clips.py
uv run clips.py --method votes --frames-per-clip 2
uv run clips.py --clip viral.mp4
```

An Apple GPU runs the same searches, once USearch is built with its Metal kernels:

```sh
uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all clips.py --devices metal:0
```

About half of the videos are in the public domain, and most others are under Creative Commons licenses, some of which ask to share alike.
We don't redistribute any, and `videos/videos.csv` lists the license, the author and the page of each one, to credit when you reuse it.
The bridge film is [Tacoma Narrows Bridge destruction](https://commons.wikimedia.org/wiki/File:Tacoma_Narrows_Bridge_destruction.ogv), in the public domain.

## In C

The C version calls the same FFmpeg libraries, USearch and NumKong directly, and prints the same scores.
One thread drives all of its work, in batches of a fixed size that use all cores.
While [ForkUnion](https://github.com/ashvardanian/ForkUnion) decodes the next batch on all cores, USearch indexes or matches the last one on GPUs, or takes turns with it on CPUs.
The program also turns videos upright that phones stored sideways.

You need CMake 4.3 or newer, the development files of FFmpeg, and GCC or Clang with C23 support.
Run `clips.py` once before, as it cuts the damaged clips:

```sh
cmake -B build_release && cmake --build build_release --target clips
build_release/clips
build_release/clips --clip viral.mp4
```

`--traversal scan` compares every clip with all pictures instead of following the graph, `--threads` limits the CPU threads, and `--devices metal:0` or `--devices cuda:0,cuda:1` search on GPUs, once USearch is built with `-D USEARCH_METAL_ARCH=all` or `-D USEARCH_CUDA_ARCH=all`.
FFmpeg still decodes on the CPU.
On Metal, the search may also claim a source for up to 28% of the clips that have none, so prefer the CPU for now.

Read more in [Abusing Vector Search](https://ashvardanian.com/posts/abusing-vector-search/), and about the engine at [USearch](https://www.unum.cloud/engines/usearch).
