"""Find the video a short clip was cut from, even if it was cropped, captioned, compressed or sped up.

Every sampled frame becomes a difference hash of 112 signs, with no neural network:

- FFmpeg decodes the videos, crops every frame in the ways listed in `VIEWS`, and shrinks each crop to 8x8 gray pixels.
- NumPy compares every pixel to its neighbors: +1 if the next one is brighter, -1 if darker, 0 if the same.
- USearch indexes every crop on its own, with all crops of all frames of a video sharing one key.
- NumKong compares every clip to all indexed crops, to count how often the graph picks another video.

A clip and a video are both bags of frames, of any size, and MaxSim compares them as ColBERT compares texts by words:
it finds the best match of every frame of the clip within each video, and adds those up.
As a baseline, `--method votes` only lets each frame vote for the video of its nearest frame.

To search on an Apple GPU, build USearch with its Metal kernels:

    uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all clips.py --device gpu

Pass `--clip` to trace a video file of your own, or skip it to score clips damaged in all the ways listed in `DAMAGES`.
Every fourth video stays out of the index, and its clips should match nothing.
Expects a `videos` directory filled by `download.py`, and keeps the damaged clips in `clips` for later runs.

File: video-hashes/clips.py
Author: Ash Vardanian
Date: December 23, 2026
"""

import subprocess
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import pairwise, product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, NamedTuple, get_args

import cv2
import numkong as nk
import numpy as np
from numpy.typing import NDArray
from usearch import DenseIndex, DenseMetric, Executor, On, Scalar
from usearch.keys import keys_to_integers


type Signs = NDArray[np.int8]
"""Matrix with one picture per row, and -1, 0 or +1 for every pair of neighboring pixels."""

Method = Literal["maxsim", "votes"]
"""Ways for the frames of a clip to agree on a video."""

Device = Literal["cpu", "gpu"]
"""Processors that can hold and search the index."""

FRAMES_PER_SECOND = 4
"""Sampling rate, as neighboring frames of a video look alike."""

PICTURE_SIDE = 8
"""Pixels per side of the gray square that every picture shrinks to."""

VIEWS = ["null"] + [
    f"crop=iw*0.85:ih*0.85:(iw-ow)*{x}:(ih-oh)*{y}" for x, y in ((0.5, 0.5), (0, 0), (1, 0), (0, 1), (1, 1))
]
"""FFmpeg filters for the parts of a frame to index: all of it, its center and its corners."""

CLIP_SECONDS = 10
"""Length of the clips before their speed changes."""

CLIPS_PER_VIDEO = 3
"""Random clips to cut from every video."""

CROP = "crop=iw*{size}:ih*{size}:(iw-ow)*{x}:(ih-oh)*{y}"
"""Keeps a random rectangle with 75% to 95% of each side."""

DAMAGES = {
    "only cut": "[0]null",
    "compressed": "[0]scale=160:-2",
    "captioned": "[0][1]overlay=(W-w)/2:H-h-8",
    "1.5x faster": "[0]setpts=PTS/1.5",
    "1.5x slower": "[0]setpts=PTS*1.5",
    "cropped": f"[0]{CROP}",
    "all but slower": f"[0]{CROP},setpts=PTS/1.5[clip];[clip][1]overlay=(W-w)/2:H-h-8,scale=160:-2",
}
"""FFmpeg filters over the clip and a picture of a caption."""

EXPANSION = 64
"""Candidates kept by every walk of the graph, as more of them rarely change which video wins."""

REFINEMENTS = 3
"""Rounds of repairs to a graph built on the GPU, as later ones change little."""

LEAST_LEAD = 1.2
"""Smallest ratio between the scores of the best video and the runner-up to trust the best."""


class Clip(NamedTuple):
    """Signs of a damaged clip, and the position of the video it was cut from."""

    video: int
    damage: str
    signs: Signs


class Answer(NamedTuple):
    """The likeliest source of a clip, and whether it leads far enough to trust."""

    key: int
    trusted: bool


def read_signs(path: Path, views: Sequence[str]) -> Signs:
    """Compare neighboring pixels in tiny pictures of all `views` of the sampled frames."""
    shrink = f"scale={PICTURE_SIDE}:{PICTURE_SIDE}:flags=area"
    names = [f"[view{number}]" for number in range(len(views))]
    split = f"fps={FRAMES_PER_SECOND},format=gray,split={len(views)}{''.join(names)};"
    shrunk = "".join(f"{name}{view},{shrink}{name};" for name, view in zip(names, views, strict=True))
    stack = f"{''.join(names)}vstack={len(views)}" if len(views) > 1 else f"{names[0]}null"
    command = ["ffmpeg", "-v", "error", "-threads", "1", "-i", path, "-an", "-vf", split + shrunk + stack]
    decoded = subprocess.run([*command, "-f", "rawvideo", "-"], check=True, stdout=subprocess.PIPE).stdout
    pictures = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, PICTURE_SIDE, PICTURE_SIDE).astype(np.int16)
    steps = [np.diff(pictures, axis=axis).reshape(len(pictures), -1) for axis in (1, 2)]
    return np.sign(np.concatenate(steps, axis=1)).astype(np.int8)


def draw_caption(path: Path) -> None:
    """Save white letters with a black outline over a transparent background."""
    caption = np.zeros((36, 280, 4), dtype=np.uint8)
    for color, thickness in (((0, 0, 0, 255), 5), ((255, 255, 255, 255), 2)):
        cv2.putText(caption, "WAIT FOR THE END", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, thickness)
    if not cv2.imwrite(str(path), caption):
        raise OSError(f"Can't write {path}")


def write_clips(video: Path, seconds: float, directory: Path) -> None:
    """Cut random clips from a video of known length, and save all of their damaged versions."""
    random = np.random.default_rng(int(video.stem))
    with TemporaryDirectory() as temporary:
        caption = Path(temporary, "caption.png")
        draw_caption(caption)
        for number in range(CLIPS_PER_VIDEO):
            start = random.uniform(0, max(0, seconds - CLIP_SECONDS))
            crop = {"size": random.uniform(0.75, 0.95), "x": random.uniform(), "y": random.uniform()}
            command = ["ffmpeg", "-v", "error", "-threads", "1", "-ss", str(start), "-t", str(CLIP_SECONDS)]
            command += ["-i", video, "-i", caption]
            for output, (damage, filters) in enumerate(DAMAGES.items()):
                # The codec only takes even sides
                even = f",crop=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[damaged{output}]"
                command += ["-filter_complex", filters.format(**crop) + even, "-map", f"[damaged{output}]"]
                command += ["-c:v", "libx264", "-crf", "35", "-threads", "1"]
                command += [directory / damage / f"{video.stem}-{number}.mp4"]
            subprocess.run(command, check=True)


def build_index(signs: Signs, keys: NDArray[np.int64], device: Device) -> On[DenseIndex]:
    """Index pictures under the keys of their videos, on all cores of the chosen device."""
    dimensions = signs.shape[1]
    if device == "cpu":
        index = DenseIndex.init_ram(dimensions, DenseMetric.INNER, Scalar.I8).on(Executor.for_ram())
        index.insert(keys, signs)
        return index
    index = DenseIndex.init_vram(dimensions, DenseMetric.INNER, Scalar.I8, devices=[0])
    index = index.on(Executor.for_vram(devices=[0]))
    index.insert(keys, signs)
    # Still scenes repeat one picture, and the GPU leaves such groups cut off from the graph
    for _ in range(REFINEMENTS):
        index.refine()
    return index


def match_by_maxsim(index: On[DenseIndex], clips: Sequence[Signs]) -> list[Answer]:
    """Sum the similarities of all frames of a clip to their nearest pictures in the same video."""
    most_frames = max(1, *(len(clip) for clip in clips))
    dimensions = clips[0].shape[1]
    # Rows of zeros pad all clips to one length, adding nothing to the score of any video
    queries = np.zeros((len(clips), most_frames, dimensions), dtype=np.int8)
    for query, clip in zip(queries, clips, strict=True):
        query[: len(clip)] = clip
    products = index.maxsim(queries.reshape(-1, dimensions), most_frames, 2, expansion_factor=EXPANSION)
    videos = keys_to_integers(products.keys).tolist()
    scores = np.asarray(products.scores).tolist()
    answers = []
    for start, end in pairwise(np.asarray(products.offsets).tolist()):
        first, second = [*scores[start:end], 0, 0][:2]
        answers.append(Answer(videos[start], first > LEAST_LEAD * second))
    return answers


def match_by_votes(index: On[DenseIndex], clips: Sequence[Signs]) -> list[Answer]:
    """Let each frame of a clip vote for the video of its nearest indexed picture."""
    matches = index.search(np.concatenate(clips), 1, expansion_factor=EXPANSION)
    videos = keys_to_integers(matches.keys).ravel().tolist()
    answers = []
    start = 0
    for clip in clips:
        ranked = Counter(videos[start : start + len(clip)]).most_common(2)
        (video, first), (_, second) = [*ranked, (0, 0), (0, 0)][:2]
        answers.append(Answer(video, first > LEAST_LEAD * second))
        start += len(clip)
    return answers


MATCHERS = {"maxsim": match_by_maxsim, "votes": match_by_votes}
"""Functions that trace a batch of clips, for every method."""


def print_agreement(signs: Signs, keys: NDArray[np.int64], clips: Sequence[Signs], answers: Sequence[Answer]) -> None:
    """Print how often the answers match an exact MaxSim over all pictures."""
    packed = nk.dots_pack(signs, threads=0)
    # All pictures of a video are next to each other
    starts = np.flatnonzero(np.diff(keys, prepend=-1))
    same = 0
    for clip, answer in zip(clips, answers, strict=True):
        products = nk.dots_packed(clip, packed, threads=0)
        closest = np.maximum.reduceat(products, starts, axis=1).sum(axis=0).argmax()
        same += int(keys[starts[closest]] == answer.key)
    print(f"Agrees with an exact MaxSim on {same / len(clips):.1%} of {len(clips)} clips")


def is_held_out(video: int) -> bool:
    """Whether a video stays out of the index, so that its clips should match nothing."""
    return video % 4 == 3


def print_scores(clips: Sequence[Clip], answers: Sequence[Answer]) -> None:
    """Print how often every kind of damage hides the source of a clip, or makes up a wrong one."""
    print(f"{'Damage':<16}{'Ranked first':>14}{'And trusted':>14}{'False alarms':>14}")
    for damage in DAMAGES:
        damaged = [(clip, answer) for clip, answer in zip(clips, answers, strict=True) if clip.damage == damage]
        known = [(answer.key == clip.video, answer.trusted) for clip, answer in damaged if not is_held_out(clip.video)]
        first = np.mean([is_first for is_first, _ in known])
        trusted = np.mean([is_first and is_trusted for is_first, is_trusted in known])
        alarms = np.mean([answer.trusted for clip, answer in damaged if is_held_out(clip.video)])
        print(f"{damage:<16}{first:>14.1%}{trusted:>14.1%}{alarms:>14.1%}")


def pick_frames(signs: Signs, count: int) -> Signs:
    """Keep at most `count` frames, evenly spread over the clip."""
    return signs[np.linspace(0, len(signs) - 1, min(count, len(signs)), dtype=np.intp)]


def main(videos: Path, clips: Path, clip: Path | None, clip_frames: int, method: Method, device: Device) -> None:
    """Index whole videos, then trace one `clip`, or count how many damaged ones find their source."""
    paths = sorted(videos.glob("*.webm"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        pictures = list(pool.map(partial(read_signs, views=VIEWS), paths))
        if clip is None and not clips.exists():
            seconds = [len(signs) / len(VIEWS) / FRAMES_PER_SECOND for signs in pictures]
            for damage in DAMAGES:
                (clips / damage).mkdir(parents=True)
            list(pool.map(partial(write_clips, directory=clips), paths, seconds))

        indexed = [video for video in range(len(paths)) if not is_held_out(video)]
        signs = np.concatenate([pictures[video] for video in indexed])
        keys = np.repeat(np.array(indexed, dtype=np.int64), [len(pictures[video]) for video in indexed])
        index = build_index(signs, keys, device)
        match = MATCHERS[method]

        if clip is not None:
            answer = match(index, [pick_frames(read_signs(clip, VIEWS[:1]), clip_frames)])[0]
            verdict = "Cut from" if answer.trusted else "Unsure, but closest to"
            print(f"{verdict} https://commons.wikimedia.org/?curid={paths[answer.key].stem}")
            return

        def read_clip(video: int, damage: str, number: int) -> Clip:
            path = clips / damage / f"{paths[video].stem}-{number}.mp4"
            return Clip(video, damage, pick_frames(read_signs(path, VIEWS[:1]), clip_frames))

        # The other half of the videos only served to pick `LEAST_LEAD`
        scored = [video for video in range(len(paths)) if video % 8 >= 4]
        table = list(pool.map(read_clip, *zip(*product(scored, DAMAGES, range(CLIPS_PER_VIDEO)), strict=True)))
    picked = [row.signs for row in table]
    answers = match(index, picked)
    print_agreement(signs, keys, picked, answers)
    print_scores(table, answers)


if __name__ == "__main__":
    parser = ArgumentParser(description="Find sources of video clips", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--videos", type=Path, default=Path("videos"), help="directory with the videos")
    parser.add_argument("--clips", type=Path, default=Path("clips"), help="directory to keep the damaged clips in")
    parser.add_argument("--clip", type=Path, help="video file to trace, instead of scoring the damaged clips")
    parser.add_argument("--clip-frames", type=int, default=100, help="most frames of a clip to compare")
    parser.add_argument("--method", choices=get_args(Method), default="maxsim", help="how frames agree on a video")
    parser.add_argument("--device", choices=get_args(Device), default="cpu", help="where to search")
    main(**vars(parser.parse_args()))
