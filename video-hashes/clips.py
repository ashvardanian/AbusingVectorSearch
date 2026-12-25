"""Find the video a short clip was cut from, even if it was cropped, captioned, compressed or sped up.

Every sampled frame becomes a difference hash of 112 signs, with no neural network:

- PyAV decodes the videos through FFmpeg, and shrinks every frame and its crops in `PICTURE_FILTERS` to 8x8 gray pixels.
- NumPy compares every pixel to its neighbors: +1 if the next one is brighter, -1 if darker, 0 if the same.
- USearch indexes every picture on its own, with all pictures of a video sharing one key.
- NumKong compares every clip to all indexed pictures, to count how often the graph picks another video.

A clip and a video are both bags of frames, of any size, and MaxSim compares them as ColBERT compares texts by words:
it finds the best match of every frame of the clip within each video, and adds those up.
As a baseline, `--method votes` only lets each frame vote for the video of its nearest frame.

    uv run clips.py
    uv run clips.py --clip viral.mp4

To search on an Apple GPU, build USearch with its Metal kernels:

    uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all clips.py --devices metal:0

Pass `--clip` to trace a video file of your own, or skip it to score clips damaged in all ways listed in `CLIP_DAMAGES`.
Every fourth video stays out of the index, and its clips should match nothing.
Expects a `videos` directory filled by `download.py`, and keeps the damaged clips in `clips` for later runs.

File: video-hashes/clips.py
Author: Ash Vardanian
Date: December 23, 2026
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, ArgumentTypeError
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, suppress
from functools import partial
from itertools import accumulate, chain, pairwise
from pathlib import Path
from typing import Literal, NamedTuple, get_args

import av
import numkong as nk
import numpy as np
from av import VideoFrame, VideoStream
from av.container import InputContainer
from av.filter import Graph
from av.video.frame import PictureType
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from usearch import Arena, DenseIndex, DenseMetric, Error, Executor, GPUVendor, On, Scalar
from usearch.keys import keys_to_integers


type PictureSigns = NDArray[np.int8]
"""Matrix with one picture per row, and -1, 0 or +1 for every pair of neighboring pixels."""

MatchingMethod = Literal["maxsim", "votes"]
"""Ways for the frames of a clip to agree on a video."""

GPU_VENDORS_BY_PREFIX = {"cuda": GPUVendor.NVIDIA, "rocm": GPUVendor.AMD, "metal": GPUVendor.APPLE}
"""Prefixes of GPUs in `--devices`."""

PICTURE_SIDE = 8
"""Pictures are squares of gray pixels."""

SIGNS_PER_PICTURE = 2 * PICTURE_SIDE * (PICTURE_SIDE - 1)
"""One for every pair of neighboring pixels, half of them down and half across."""

PICTURE_FILTERS = ["null"] + [
    f"crop=iw*0.85:ih*0.85:(iw-ow)*{x}:(ih-oh)*{y}" for x, y in ((0.5, 0.5), (0, 0), (1, 0), (0, 1), (1, 1))
]
"""FFmpeg filters for the parts of a frame to index: all of it, its center and its corners."""

CLIP_SECONDS = 10
"""Length of the clips before their speed changes."""

CLIPS_PER_VIDEO = 3
"""Random clips to cut from every video."""

RANDOM_CROP_FILTER = "crop=iw*{size}:ih*{size}:(iw-ow)*{x}:(ih-oh)*{y}"
"""Keeps a random rectangle with 75% to 95% of each side."""

CLIP_DAMAGES = {
    "only cut": "null",
    "compressed": "scale=160:-2",
    "captioned": "overlay=(W-w)/2:H-h-8",
    "1.5x faster": "setpts=PTS/1.5",
    "1.5x slower": "setpts=PTS*1.5",
    "cropped": RANDOM_CROP_FILTER,
    "all but slower": f"{RANDOM_CROP_FILTER},setpts=PTS/1.5,overlay=(W-w)/2:H-h-8,scale=160:-2",
}
"""FFmpeg filters over the clip and a picture of a caption."""

GRAPH_EXPANSION = 64
"""Candidates kept by every walk of the graph, as more of them rarely change which video wins."""

GRAPH_REFINEMENTS = 3
"""Rounds of repairs to a graph built on the GPU, as later ones change little."""

CAPTION_LETTERS = (
    "#   #  ##  ### ###   ###  ##  ###    ### # # ###   ### #  # ## ",
    "#   # #  #  #   #    #   #  # #  #    #  # # #     #   ## # # #",
    "# # # ####  #   #    ##  #  # ###     #  ### ##    ##  # ## # #",
    "# # # #  #  #   #    #   #  # # #     #  # # #     #   #  # # #",
    " # #  #  # ###  #    #    ##  #  #    #  # # ###   ### #  # ## ",
)
"""A few words in the style of viral videos, one character per pixel."""

MIN_SCORE_LEAD = 1.2
"""Smallest ratio between the scores of the best video and the runner-up to trust the best."""


class ClipMatch(NamedTuple):
    """The likeliest source of a clip, and whether it leads far enough to trust."""

    closest_video: int
    is_trusted: bool


def open_filter_graph(stream: VideoStream, filters: str) -> Graph:
    """Chain comma-separated filters, written as for the `ffmpeg` command."""
    graph = Graph()
    graph.threads = 1
    last = graph.add_buffer(template=stream)
    caption = draw_caption() if "overlay" in filters else None
    for step in f"{filters},buffersink".split(","):
        name, _, options = step.partition("=")
        following = graph.add(name, options or None)
        last.link_to(following)
        if name == "overlay":
            graph.add_buffer(template=caption, time_base=stream.time_base).link_to(following, 0, 1)
        last = following
    graph.configure()
    if caption is not None:
        graph.vpush(caption, at=1)
        graph.vpush(None, at=1)
    return graph


def decode_frames(video: InputContainer, start: float = 0, seconds: float = float("inf")) -> Iterator[VideoFrame]:
    """Decode a part of a video on the calling thread, with timestamps counted from the start of that part."""
    stream = video.streams.video[0]
    stream.cctx.thread_count = 1
    # Many files start a few frames after zero, which would shift the sampled frames
    start += (video.start_time or 0) / av.time_base
    if start > 0:
        video.seek(int(start * av.time_base))
    for frame in video.decode(stream):
        if frame.time is None or frame.pts is None or frame.time < start:
            continue
        if frame.time >= start + seconds:
            return
        frame.pts -= round(start / frame.time_base)
        yield frame


def filter_frame(graph: Graph, frame: VideoFrame | None) -> Iterator[VideoFrame]:
    """Pass a frame through the filters, or `None` to flush them, and take all frames that are ready."""
    graph.vpush(frame, at=0)
    with suppress(BlockingIOError, EOFError):
        while True:
            yield graph.vpull()


def read_pictures_of_file(path: Path, filters: Sequence[str], frames_per_second: int) -> PictureSigns:
    """Compare neighboring pixels in one tiny picture per filter of every sampled frame."""
    shrink = f"scale={PICTURE_SIDE}:{PICTURE_SIDE}:flags=area"
    with av.open(path) as video:
        stream = video.streams.video[0]
        sampler = open_filter_graph(stream, f"fps={frames_per_second}")
        shrinkers = [open_filter_graph(stream, f"format=gray,{crop},{shrink}") for crop in filters]
        pictures = [
            picture.to_ndarray()
            for frame in chain(decode_frames(video), [None])
            for sampled in filter_frame(sampler, frame)
            for shrinker in shrinkers
            for picture in filter_frame(shrinker, sampled)
        ]
    steps = [np.diff(np.array(pictures, dtype=np.int16), axis=axis).reshape(len(pictures), -1) for axis in (1, 2)]
    return np.sign(np.concatenate(steps, axis=1)).astype(np.int8)


def draw_caption() -> VideoFrame:
    """Draw white letters with a black outline over a transparent background."""
    letters = np.array([[pixel == "#" for pixel in row] for row in CAPTION_LETTERS], dtype=np.uint8)
    letters = np.pad(letters.repeat(4, axis=0).repeat(4, axis=1), 4)
    outlined = sliding_window_view(np.pad(letters, 2), (5, 5)).max(axis=(2, 3))
    caption = VideoFrame.from_ndarray(np.stack([letters, letters, letters, outlined], axis=2) * 255, format="rgba")
    caption.pts = 0
    return caption


def write_clip(path: Path, start: float, damages: dict[Path, str]) -> None:
    """Cut one clip from a video, and save it once per output path, each with its own filters."""
    # The codec only takes even sides
    even = "crop=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p"
    with av.open(path) as video, ExitStack() as files:
        stream = video.streams.video[0]
        outputs = []
        for damaged, filters in damages.items():
            file = files.enter_context(av.open(damaged, "w"))
            encoded = file.add_stream("libx264", rate=stream.average_rate, options={"crf": "35"})
            encoded.cctx.thread_count = 1
            outputs.append((open_filter_graph(stream, f"{filters},{even}"), file, encoded))
        pictures = (
            (picture, file, encoded)
            for frame in chain(decode_frames(video, start, CLIP_SECONDS), [None])
            for graph, file, encoded in outputs
            for picture in filter_frame(graph, frame)
        )
        for picture, file, encoded in pictures:
            if not encoded.cctx.is_open:
                encoded.cctx.width, encoded.cctx.height = picture.width, picture.height
                encoded.cctx.time_base = picture.time_base
            # Otherwise the encoder repeats the key frames of the source
            picture.pict_type = PictureType.NONE
            file.mux(encoded.encode(picture))
        for _, file, encoded in outputs:
            file.mux(encoded.encode())


def write_clips(path: Path, seconds: float, directory: Path) -> None:
    """Cut random clips from a video of known length, and save all of their damaged versions."""
    random = np.random.default_rng(int(path.stem))
    for number in range(CLIPS_PER_VIDEO):
        start = random.uniform(0, max(0, seconds - CLIP_SECONDS))
        crop = {"size": random.uniform(0.75, 0.95), "x": random.uniform(), "y": random.uniform()}
        names = {damage: directory / damage / f"{path.stem}-{number}.mp4" for damage in CLIP_DAMAGES}
        write_clip(path, start, {names[damage]: filters.format(**crop) for damage, filters in CLIP_DAMAGES.items()})


def open_picture_index(devices: str) -> tuple[Executor, On[DenseIndex]]:
    """Create an empty index, and the CPU threads or GPUs of one vendor that will drive it."""
    if devices == "cpu":
        executor = Executor.for_ram()
        return executor, DenseIndex.init_ram(SIGNS_PER_PICTURE, DenseMetric.INNER, Scalar.I8).on(executor)
    prefixes, _, numbers = zip(*(name.partition(":") for name in devices.split(",")), strict=True)
    vendor = GPU_VENDORS_BY_PREFIX.get(prefixes[0])
    if vendor is None or len(set(prefixes)) > 1 or not all((number or "0").isdecimal() for number in numbers):
        raise SystemExit("--devices must be cpu, or GPUs of one vendor like metal:0 or cuda:0,cuda:1")
    ordinals = [int(number or 0) for number in numbers]
    try:
        executor = Executor.for_vram(devices=ordinals)
    except Error as error:
        raise SystemExit(f"USearch can't open {devices}: {error}") from None
    if Arena(executor).describe().vendor != vendor:
        raise SystemExit(f"USearch wasn't built for {devices}")
    index = DenseIndex.init_vram(SIGNS_PER_PICTURE, DenseMetric.INNER, Scalar.I8, devices=ordinals)
    return executor, index.on(executor)


def judge_ranking(ranked: Sequence[tuple[int, float]]) -> ClipMatch:
    """Name the best video, and trust it if its score leads far enough over the runner-up."""
    (video, first), (_, second) = [*ranked, (0, 0), (0, 0)][:2]
    return ClipMatch(video, first > MIN_SCORE_LEAD * second)


def match_clips_by_maxsim(index: On[DenseIndex], clips: Sequence[PictureSigns]) -> list[ClipMatch]:
    """Sum the similarities of all frames of a clip to their nearest pictures in the same video."""
    max_frames = max(1, *(len(clip) for clip in clips))
    # Rows of zeros pad all clips to one length, adding nothing to the score of any video
    queries = np.zeros((len(clips), max_frames, SIGNS_PER_PICTURE), dtype=np.int8)
    for query, clip in zip(queries, clips, strict=True):
        query[: len(clip)] = clip
    matches = index.maxsim(queries.reshape(-1, SIGNS_PER_PICTURE), max_frames, 2, expansion_factor=GRAPH_EXPANSION)
    ranked = list(zip(keys_to_integers(matches.keys).tolist(), np.asarray(matches.scores).tolist(), strict=True))
    return [judge_ranking(ranked[start:end]) for start, end in pairwise(np.asarray(matches.offsets).tolist())]


def match_clips_by_votes(index: On[DenseIndex], clips: Sequence[PictureSigns]) -> list[ClipMatch]:
    """Let each frame of a clip vote for the video of its nearest indexed picture."""
    matches = index.search(np.concatenate(clips), 1, expansion_factor=GRAPH_EXPANSION)
    videos = keys_to_integers(matches.keys).ravel().tolist()
    offsets = accumulate(map(len, clips), initial=0)
    return [judge_ranking(Counter(videos[start:end]).most_common(2)) for start, end in pairwise(offsets)]


CLIP_MATCHERS = {"maxsim": match_clips_by_maxsim, "votes": match_clips_by_votes}
"""Functions that trace a batch of clips, for every method."""


def find_closest_video_exactly(packed: dict[int, nk.PackedMatrix], clip: PictureSigns) -> int:
    """Name the video that an exact MaxSim over all pictures puts first."""
    scores = {
        video: np.maximum.reduce(nk.dots_packed(clip, pictures), axis=1).sum() for video, pictures in packed.items()
    }
    return max(scores, key=scores.__getitem__)


def is_held_out_video(video: int) -> bool:
    """Whether a video stays out of the index, so that its clips should match nothing."""
    return video % 4 == 3


def print_damage_scores(damage: str, videos: Sequence[int], clip_matches: Sequence[ClipMatch]) -> None:
    """Print how often one kind of damage hides the source of a clip, or makes up a wrong one."""
    pairs = list(zip(videos, clip_matches, strict=True))
    first = np.mean([match.closest_video == video for video, match in pairs if not is_held_out_video(video)])
    trusted = np.mean([match == (video, True) for video, match in pairs if not is_held_out_video(video)])
    alarms = np.mean([match.is_trusted for video, match in pairs if is_held_out_video(video)])
    print(f"{damage:<16}{first:>14.1%}{trusted:>14.1%}{alarms:>14.1%}")


def pick_frames(signs: PictureSigns, count: int) -> PictureSigns:
    """Keep at most `count` frames, evenly spread over the clip."""
    return signs[np.linspace(0, len(signs) - 1, min(count, len(signs)), dtype=np.intp)]


def main(
    videos: Path,
    clips: Path,
    clip: Path | None,
    frames_per_second: int,
    frames_per_clip: int,
    method: MatchingMethod,
    devices: str,
) -> None:
    """Index whole videos, then trace one `clip`, or count how many damaged ones find their source."""
    paths = sorted(videos.glob("*.webm"))
    read_video = partial(read_pictures_of_file, filters=PICTURE_FILTERS, frames_per_second=frames_per_second)
    read_clip = partial(read_pictures_of_file, filters=PICTURE_FILTERS[:1], frames_per_second=frames_per_second)
    executor, index = open_picture_index(devices)
    packed: dict[int, nk.PackedMatrix] = {}
    seconds: list[float] = []
    # PyAV filters under the interpreter's lock, so threads would wait for each other
    with ProcessPoolExecutor() as readers, ThreadPoolExecutor() as checkers:
        for video, signs in enumerate(readers.map(read_video, paths)):
            seconds.append(len(signs) / len(PICTURE_FILTERS) / frames_per_second)
            if is_held_out_video(video):
                continue
            packed[video] = nk.dots_pack(signs)
            index.insert(np.full(len(signs), video, dtype=np.int64), signs)
            # Idle threads would spin, while the decoders need the cores
            executor.drain()
        if devices != "cpu":
            # Still scenes repeat one picture, and the GPU leaves such groups cut off from the graph
            for _ in range(GRAPH_REFINEMENTS):
                index.refine()
        match_clips = CLIP_MATCHERS[method]

        if clip is not None:
            match = match_clips(index, [pick_frames(read_clip(clip), frames_per_clip)])[0]
            verdict = "Cut from" if match.is_trusted else "Unsure, but closest to"
            print(f"{verdict} https://commons.wikimedia.org/?curid={paths[match.closest_video].stem}")
            return
        if not clips.exists():
            for damage in CLIP_DAMAGES:
                (clips / damage).mkdir(parents=True)
            list(readers.map(partial(write_clips, directory=clips), paths, seconds))

        # The other half of the videos only served to pick `MIN_SCORE_LEAD`
        scored = [video for video in range(len(paths)) if video % 8 >= 4]
        sources = [video for video in scored for _ in range(CLIPS_PER_VIDEO)]
        names = [f"{paths[video].stem}-{number}.mp4" for video in scored for number in range(CLIPS_PER_VIDEO)]
        agreed = 0
        print(f"{'Damage':<16}{'Ranked first':>14}{'And trusted':>14}{'False alarms':>14}")
        for damage in CLIP_DAMAGES:
            signs = readers.map(read_clip, [clips / damage / name for name in names])
            damaged = [pick_frames(clip_signs, frames_per_clip) for clip_signs in signs]
            clip_matches = match_clips(index, damaged)
            executor.drain()
            print_damage_scores(damage, sources, clip_matches)
            closest = checkers.map(partial(find_closest_video_exactly, packed), damaged)
            agreed += sum(match.closest_video == video for match, video in zip(clip_matches, closest, strict=True))
    total = len(sources) * len(CLIP_DAMAGES)
    print(f"Agrees with an exact MaxSim on {agreed / total:.1%} of {total} clips")


def parse_positive_number(text: str) -> int:
    """Read a whole number above zero from the command line."""
    if not text.isdecimal() or int(text) == 0:
        raise ArgumentTypeError(f"needs a whole number above zero, not {text}")
    return int(text)


if __name__ == "__main__":
    parser = ArgumentParser(description="Find sources of video clips", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--videos", type=Path, default=Path("videos"), help="directory with the videos")
    parser.add_argument("--clips", type=Path, default=Path("clips"), help="directory to keep the damaged clips in")
    parser.add_argument("--clip", type=Path, help="video file to trace, instead of scoring the damaged clips")
    parser.add_argument(
        "--frames-per-second", type=parse_positive_number, default=4, help="frames to sample from videos and clips"
    )
    parser.add_argument(
        "--frames-per-clip", type=parse_positive_number, default=100, help="most frames of a clip to compare"
    )
    parser.add_argument(
        "--method", choices=get_args(MatchingMethod), default="maxsim", help="how frames agree on a video"
    )
    parser.add_argument("--devices", default="cpu", help="where to search: cpu, or GPUs like metal:0 or cuda:0,cuda:1")
    main(**vars(parser.parse_args()))
