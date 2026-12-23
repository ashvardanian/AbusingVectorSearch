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
To compute it, shrink a frame to a tiny gray square and describe that as a sum of waves, as JPEG does.
Keep only the slowest waves, which hold the large shapes, and write one bit for each: is it stronger than the median?

```python
waves = cv2.dct(picture.astype(np.float32))
slow_waves = waves[:8, :8]
hash = np.packbits(slow_waves > np.median(slow_waves))
```

Every frame is indexed twice, whole and without its edges, since a cropped clip often resembles the latter more.

### Comparing Clips

One hash describes one frame, while a video has hundreds of them, and a clip has its own number.
__MaxSim__ compares such bags of vectors directly.
For every frame of the clip it finds the most similar frame of a video, and adds those similarities up.
The video with the largest sum wins, even if most of its frames look nothing like the clip.

Search engines use it to compare a question with a long document, word by word, instead of squeezing the document into one vector.
In USearch v3, all frames of a video share its key, and one call scores a whole batch of clips:

```python
index = DenseIndex.init_ram(64, DenseMetric.INNER, Scalar.I8)
index.insert(video_of_every_frame, frames)
matches = index.maxsim(clips, frames_per_clip, 1, expansion_factor=64)
```

MaxSim adds up inner products, so every set bit is stored as +1 and every clear one as -1.
Equal bits then add 1 and different ones subtract 1, so the largest product means the fewest differing bits.

As a baseline, `--method votes` lets every frame vote for the video of its nearest frame.
A vote throws away how close the frame was, and how well it fits every other video.

OpenCV decodes the videos, FFmpeg makes the damaged clips, USearch searches, and NumKong computes an exact MaxSim to check the answers.
Neither method looks at the order of the frames, although a real source shows them in the same order as the clip.

## Results

We indexed three quarters of the videos, cut a random clip of 10 seconds from each one, and damaged it in every way below.
Clips of the videos left out should match nothing, so any answer we trust there is a false alarm.
This is MaxSim over 64-bit hashes, the default:

| Damage         | Ranked first | And trusted | False alarms |
| :------------- | -----------: | ----------: | -----------: |
| only cut       |        99.3% |       99.3% |         6.0% |
| compressed     |        99.3% |       98.7% |         6.0% |
| captioned      |        99.3% |       93.3% |         4.0% |
| 1.5x faster    |        99.3% |       99.3% |         4.0% |
| 1.5x slower    |        99.3% |       99.3% |         6.0% |
| cropped        |        84.0% |       48.0% |         2.0% |
| all but slower |        74.0% |       35.3% |         2.0% |

> 150 clips of indexed videos per row, and 50 of videos left out for the false alarms.
> The limits of trust were picked on some of the same videos, so expect slightly more false alarms on new ones.

Compression and speed barely matter, while cropping hurts, as it moves every shape in the picture.

### Fewer Frames

MaxSim needs less evidence than votes do.
This is how often the right video is ranked first when only a few frames of the clip are compared:

| Frames per clip | Captioned, MaxSim | Captioned, votes | All but slower, MaxSim | All but slower, votes |
| --------------: | ----------------: | ---------------: | ---------------------: | --------------------: |
|               1 |             90.0% |            90.0% |                  56.7% |                 56.0% |
|               2 |             98.7% |            87.3% |                  63.3% |                 48.0% |
|               4 |             99.3% |            95.3% |                  72.0% |                 56.7% |
|               8 |             99.3% |            97.3% |                  72.7% |                 68.0% |
|             all |             99.3% |            97.3% |                  74.0% |                 73.3% |

With one frame there is nothing to add up, so both do about the same.
With two, votes often tie, while MaxSim still knows which video fits both frames better.
Votes catch up on longer clips, and raise fewer false alarms, 2.0% at most against 6.0%.

### Longer Hashes

You may expect more bits to win, but on cropped clips they lose:

| Measure for MaxSim                    | 64 bits | 256 bits |
| :------------------------------------ | ------: | -------: |
| cropped clips ranked first            |   84.0% |    74.0% |
| bits differing from source, cropped   |   18.8% |    33.6% |
| bits differing from closest unrelated |   21.9% |    35.2% |
| same video as an exact MaxSim         |  100.0% |    95.9% |

> The two rows of differing bits are medians over frames.

The extra bits describe faster waves, and those suffer the most when the picture shifts.
A cropped frame then differs from its own source almost as much as from an unrelated video.

### Search Speed

At this size, comparing a clip to every frame is still the fastest way to be exact:

| MaxSim over 64-bit hashes | Time per clip | Same video as exact |
| :------------------------ | ------------: | ------------------: |
| NumKong, all frames       |        0.3 ms |              100.0% |
| USearch on CPU            |        0.8 ms |               99.9% |
| USearch on Metal          |        0.3 ms |               86.6% |

> 1,400 clips in one batch, with 39 frames each on average, among 77,808 frames of 150 videos, on a busy Apple M5 Pro.

A scan takes longer with every new video, while a walk through the graph barely notices them, so the graph is for much larger collections.
On Metal, walks miss more, and need `EXPANSION` raised to 1024 to agree with the exact answer on 97.6% of the clips.

## Running It

You need [uv](https://docs.astral.sh/uv/), FFmpeg, and a compiler with C++23 support, as USearch builds from source.

First, download 200 videos of 20 seconds to 3 minutes from the [Media of the Day](https://commons.wikimedia.org/wiki/Category:Media_of_the_day) on Wikimedia Commons.
They take 432 MB, and about 40 minutes, as Wikimedia limits the rate:

```sh
uv run download.py
```

The first run then spends about 3 minutes on decoding and damaging videos, and later ones reuse its hashes:

```sh
uv run clips.py
uv run clips.py --method votes --clip-frames 2
uv run clips.py --bits 256
uv run clips.py --clip viral.mp4
```

An Apple GPU runs the same searches, once USearch is built with its Metal kernels:

```sh
uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all clips.py --device gpu
```

About half of the videos are in the public domain, and most others are under Creative Commons licenses, some of which ask to share alike.
We don't redistribute any, and `videos/videos.csv` lists the license, the author and the page of each one, to credit when you reuse it.
The bridge film is [Tacoma Narrows Bridge destruction](https://commons.wikimedia.org/wiki/File:Tacoma_Narrows_Bridge_destruction.ogv), in the public domain.

Read more in [Abusing Vector Search](https://ashvardanian.com/posts/abusing-vector-search/), and about the engine at [USearch](https://www.unum.cloud/engines/usearch).
