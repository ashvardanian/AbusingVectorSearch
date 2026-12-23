"""Find the video a short clip was cut from, even if it was cropped, captioned, compressed or sped up.

Every sampled frame becomes a perceptual hash, so similar pictures differ in few bits, with no neural network:

- OpenCV decodes the videos and splits every frame into waves, whose coarsest ones each give one bit.
- FFmpeg cuts a clip from every video and damages it in all the ways listed in `DAMAGES`.
- USearch indexes every frame on its own, with all frames of a video sharing one key.
  Each frame is there twice, whole and without its edges, as a cropped clip often resembles the latter more.
- NumKong compares every clip to all indexed frames, to count how often the graph picks another video.

A clip and a video are both bags of frames, of any size, and MaxSim compares them as ColBERT compares texts by words:
it finds the best match of every frame of the clip within each video, and adds those up.
With bits stored as +1 and -1, an inner product is the number of bits minus twice their Hamming distance.
As a baseline, `--method votes` only lets each frame vote for the video of its nearest frame.

To search on an Apple GPU, build USearch with its Metal kernels:

    uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all clips.py --device gpu

Pass `--clip` to trace a video file of your own, or skip it to score all damaged clips.
Every fourth video stays out of the index, and its clips should match nothing.
Expects a `videos` directory filled by `download.py`, and keeps the hashes in `hashes` for later runs.

File: video-hashes/clips.py
Author: Ash Vardanian
Date: December 23, 2026
"""

import csv
import subprocess
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from math import isqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, NamedTuple, get_args

import cv2
import numkong as nk
import numpy as np
from numpy.typing import NDArray
from usearch import DenseIndex, DenseMetric, Executor, On, Scalar
from usearch.keys import keys_to_integers


type Hashes = NDArray[np.uint8]
"""Matrix with one frame per row and 8 bits per byte."""

type Matcher = Callable[[Sequence[Hashes]], list[Answer]]
"""Names the likeliest source of every clip."""

Bits = Literal[64, 256]
"""Sizes of a perceptual hash, all squares."""

Method = Literal["maxsim", "votes"]
"""Ways for the frames of a clip to agree on a video."""

Device = Literal["cpu", "gpu"]
"""Processors that can hold and search the index."""

PICTURE_SIDE = 64
"""Pixels per side of the gray square that a frame shrinks to before hashing."""

FRAMES_PER_SECOND = 4
"""Sampling rate, as neighboring frames of a video look alike."""

LEAST_CONTRAST = 10
"""Frames with a smaller deviation of brightness are skipped, as black screens open many unrelated videos."""

ZOOMS = (1.0, 0.85)
"""Shares of each side of a frame to keep in the index, always around the center."""

CLIP_SECONDS = 10
"""Length of the clips before their speed changes."""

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

NEAR_SHARES = {64: 0.18, 256: 0.3}
"""Largest shares of differing bits to trust, as unrelated frames differ less in shorter hashes."""


class Clip(NamedTuple):
    """Hashes of a damaged clip, or of a whole video if there is no damage."""

    video: str
    role: str
    damage: str
    hashes: Hashes


class Answer(NamedTuple):
    """The likeliest source of a clip, and whether the evidence is strong enough to trust."""

    key: int
    trusted: bool


def hash_frames(path: Path, zoom: float = 1) -> dict[int, Hashes]:
    """Compute hashes of all sizes for the centers of frames, sampled at a fixed rate for any video."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"Can't decode {path}")
    # A frame gives at most one sample
    most_samples = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) + 1
    hashes = {bits: np.empty((most_samples, bits // 8), dtype=np.uint8) for bits in get_args(Bits)}
    samples = rows = 0
    frame = None
    while samples < most_samples and capture.grab():
        if capture.get(cv2.CAP_PROP_POS_MSEC) * FRAMES_PER_SECOND < samples * 1000:
            continue
        samples += 1
        is_decoded, frame = capture.retrieve(frame)
        if not is_decoded:
            raise OSError(f"Can't decode a frame of {path}")
        if cv2.meanStdDev(frame)[1].max() < LEAST_CONTRAST:
            continue
        top, left = (int(side * (1 - zoom) / 2) for side in frame.shape[:2])
        center = np.ascontiguousarray(frame[top : frame.shape[0] - top, left : frame.shape[1] - left])
        gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
        picture = cv2.resize(gray, (PICTURE_SIDE, PICTURE_SIDE), interpolation=cv2.INTER_AREA)
        waves = cv2.dct(picture.astype(np.float32))
        for bits, matrix in hashes.items():
            # The slowest waves are in the corner, and the median splits them into equal halves
            slow_waves = waves[: isqrt(bits), : isqrt(bits)]
            matrix[rows] = np.packbits(slow_waves > np.median(slow_waves))
        rows += 1
    return {bits: matrix[:rows] for bits, matrix in hashes.items()}


def draw_caption(path: Path) -> None:
    """Save white letters with a black outline over a transparent background."""
    caption = np.zeros((36, 280, 4), dtype=np.uint8)
    for color, thickness in (((0, 0, 0, 255), 5), ((255, 255, 255, 255), 2)):
        cv2.putText(caption, "WAIT FOR THE END", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, thickness)
    if not cv2.imwrite(str(path), caption):
        raise OSError(f"Can't write {path}")


def hash_with_damage(path: Path) -> list[tuple[str, dict[int, Hashes]]]:
    """Hash a video, then cut one random clip from it and hash all of its damaged versions."""
    hashed = [("", hash_frames(path, zoom)) for zoom in ZOOMS]
    random = np.random.default_rng(int(path.stem))
    seconds = len(hashed[0][1][64]) / FRAMES_PER_SECOND
    start = random.uniform(0, max(0, seconds - CLIP_SECONDS))
    crop = {"size": random.uniform(0.75, 0.95), "x": random.uniform(), "y": random.uniform()}
    with TemporaryDirectory() as directory:
        caption, damaged = Path(directory, "caption.png"), Path(directory, "clip.mp4")
        draw_caption(caption)
        for damage, filters in DAMAGES.items():
            command = ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(CLIP_SECONDS), "-i", path]
            command += ["-i", caption, "-an", "-c:v", "libx264", "-crf", "35", "-threads", "1", "-filter_complex"]
            # The codec only takes even sides
            command += [filters.format(**crop) + ",crop=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", damaged]
            subprocess.run(command, check=True)
            hashed.append((damage, hash_frames(damaged)))
    return hashed


def write_clips(videos: Path, directory: Path) -> None:
    """Hash all videos and their clips into one table, and one binary file of hashes per size."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = sorted(videos.glob("*.webm"))
    files = {bits: (directory / f"hashes-{bits}.bin").open("wb") for bits in get_args(Bits)}
    with ThreadPoolExecutor(max_workers=4) as pool, (directory / "clips.csv").open("w", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(["video", "role", "damage", "frames"])
        for number, (path, hashed) in enumerate(zip(paths, pool.map(hash_with_damage, paths), strict=True)):
            role = "held out" if number % 4 == 3 else "indexed"
            for damage, hashes in hashed:
                table.writerow([path.stem, role, damage, len(hashes[64])])
                for bits, matrix in hashes.items():
                    files[bits].write(matrix)
    for binary in files.values():
        binary.close()


def read_clips(directory: Path, bits: Bits) -> list[Clip]:
    """Load the table, with every row viewing its own part of the hashes."""
    hashes = np.fromfile(directory / f"hashes-{bits}.bin", dtype=np.uint8).reshape(-1, bits // 8)
    clips = []
    start = 0
    with (directory / "clips.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            end = start + int(row["frames"])
            clips.append(Clip(row["video"], row["role"], row["damage"], hashes[start:end]))
            start = end
    if start != len(hashes):
        raise ValueError(f"The table lists {start} frames, but {len(hashes)} are hashed")
    return clips


def build_index(
    rows: NDArray[Any], keys: NDArray[np.int64], bits: Bits, metric: DenseMetric, scalar: Scalar, device: Device
) -> On[DenseIndex]:
    """Index frames under the keys of their videos, on all cores of the chosen device."""
    if device == "cpu":
        index = DenseIndex.init_ram(bits, metric, scalar).on(Executor.for_ram())
        index.insert(keys, rows, dtype=scalar)
        return index
    index = DenseIndex.init_vram(bits, metric, scalar, devices=[0]).on(Executor.for_vram(devices=[0]))
    index.insert(keys, rows, dtype=scalar)
    # Still scenes repeat one hash many times, and the GPU leaves such groups cut off from the graph
    for _ in range(REFINEMENTS):
        index.refine()
    return index


def make_votes_matcher(frames: Hashes, keys: NDArray[np.int64], bits: Bits, device: Device) -> Matcher:
    """Let each frame of a clip vote for the video of its nearest indexed frame."""
    index = build_index(frames, keys, bits, DenseMetric.HAMMING, Scalar.U1X8, device)

    def match(clips: Sequence[Hashes]) -> list[Answer]:
        queries = np.concatenate(clips)
        matches = index.search(queries, 1, expansion_factor=EXPANSION, dtype=Scalar.U1X8)
        videos = keys_to_integers(np.asarray(matches.keys)[:, 0]).astype(np.int64)
        distances = np.asarray(matches.distances)[:, 0]

        answers = []
        ends = np.cumsum([len(clip) for clip in clips])[:-1]
        for votes, differing in zip(np.split(videos, ends), np.split(distances, ends), strict=True):
            winner = np.bincount(votes, minlength=1).argmax()
            near_votes = np.sum((votes == winner) & (differing <= NEAR_SHARES[bits] * bits))
            answers.append(Answer(int(winner), bool(2 * near_votes > len(votes))))
        return answers

    return match


def make_maxsim_matcher(frames: Hashes, keys: NDArray[np.int64], bits: Bits, device: Device) -> Matcher:
    """Sum the similarities of all frames of a clip to their nearest frames in the same video."""

    def to_signs(hashes: Hashes) -> NDArray[np.int8]:
        return np.unpackbits(hashes, axis=1).view(np.int8) * np.int8(2) - np.int8(1)

    index = build_index(to_signs(frames), keys, bits, DenseMetric.INNER, Scalar.I8, device)

    def match(clips: Sequence[Hashes]) -> list[Answer]:
        lengths = np.array([len(clip) for clip in clips])
        # Rows of zeros pad all clips to one length, adding nothing to the score of any video
        queries = np.zeros((len(clips), lengths.max(), bits), dtype=np.int8)
        for query, clip in zip(queries, clips, strict=True):
            query[: len(clip)] = to_signs(clip)
        products = index.maxsim(queries.reshape(-1, bits), lengths.max(), 1, expansion_factor=EXPANSION)
        videos = keys_to_integers(np.asarray(products.keys))
        shares = (1 - np.asarray(products.scores) / np.maximum(lengths, 1) / bits) / 2
        return [
            Answer(int(video), bool(share <= NEAR_SHARES[bits])) for video, share in zip(videos, shares, strict=True)
        ]

    return match


MATCHER_MAKERS = {"maxsim": make_maxsim_matcher, "votes": make_votes_matcher}
"""Builders of an index for every method."""


def print_agreement(
    frames: Hashes, keys: NDArray[np.int64], clips: Sequence[Hashes], answers: Sequence[Answer]
) -> None:
    """Print how often the answers match an exact MaxSim over all frames."""
    packed_frames = nk.hammings_pack(frames, dtype="uint1")
    # All frames of a video are next to each other
    starts = np.flatnonzero(np.diff(keys, prepend=-1))
    same = 0
    for clip, answer in zip(clips, answers, strict=True):
        differing = np.asarray(nk.hammings_packed(nk.Tensor(clip, dtype="uint1"), packed_frames, threads=0))
        closest = np.minimum.reduceat(differing, starts, axis=1).sum(axis=0).argmin()
        same += int(keys[starts[closest]] == answer.key)
    print(f"Agrees with an exact MaxSim on {same / len(clips):.1%} of {len(clips)} clips")


def print_scores(clips: Sequence[Clip], answers: Sequence[Answer], names: Sequence[str]) -> None:
    """Print how often every kind of damage hides the source of a clip, or makes up a wrong one."""
    print(f"{'Damage':<16}{'Ranked first':>14}{'And trusted':>14}{'False alarms':>14}")
    for damage in DAMAGES:
        damaged = [(clip, answer) for clip, answer in zip(clips, answers, strict=True) if clip.damage == damage]
        known = [
            (names[answer.key] == clip.video, answer.trusted) for clip, answer in damaged if clip.role == "indexed"
        ]
        first = np.mean([is_first for is_first, _ in known])
        trusted = np.mean([is_first and is_trusted for is_first, is_trusted in known])
        alarms = np.mean([answer.trusted for clip, answer in damaged if clip.role == "held out"])
        print(f"{damage:<16}{first:>14.1%}{trusted:>14.1%}{alarms:>14.1%}")


def pick_frames(hashes: Hashes, count: int) -> Hashes:
    """Keep at most `count` frames, evenly spread over the clip."""
    return hashes[np.linspace(0, len(hashes) - 1, min(count, len(hashes)), dtype=np.intp)]


def main(
    videos: Path, hashes: Path, clip: Path | None, clip_frames: int, bits: Bits, method: Method, device: Device
) -> None:
    """Index whole videos, then trace one `clip`, or count how many damaged ones find their source."""
    if not hashes.exists():
        write_clips(videos, hashes)
    table = read_clips(hashes, bits)
    names = sorted({row.video for row in table})
    indexed = [row for row in table if row.role == "indexed" and not row.damage]
    frames = np.concatenate([row.hashes for row in indexed])
    keys = np.repeat([names.index(row.video) for row in indexed], [len(row.hashes) for row in indexed])
    match = MATCHER_MAKERS[method](frames, keys, bits, device)

    if clip is None:
        clips = [row for row in table if row.damage]
        picked = [pick_frames(row.hashes, clip_frames) for row in clips]
        answers = match(picked)
        print_agreement(frames, keys, picked, answers)
        print_scores(clips, answers, names)
        return
    answer = match([pick_frames(hash_frames(clip)[bits], clip_frames)])[0]
    verdict = "Cut from" if answer.trusted else "Unsure, but closest to"
    print(f"{verdict} https://commons.wikimedia.org/?curid={names[answer.key]}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Find sources of video clips", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--videos", type=Path, default=Path("videos"), help="directory with the videos")
    parser.add_argument("--hashes", type=Path, default=Path("hashes"), help="directory to keep the hashes in")
    parser.add_argument("--clip", type=Path, help="video file to trace, instead of scoring the damaged clips")
    parser.add_argument("--clip-frames", type=int, default=100, help="most frames of a clip to compare")
    parser.add_argument("--bits", type=int, choices=get_args(Bits), default=64, help="size of a perceptual hash")
    parser.add_argument("--method", choices=get_args(Method), default="maxsim", help="how frames agree on a video")
    parser.add_argument("--device", choices=get_args(Device), default="cpu", help="where to search")
    main(**vars(parser.parse_args()))
