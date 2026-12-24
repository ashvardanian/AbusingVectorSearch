"""Find the person in a new photo among enrolled people, or say that they are a stranger.

Pick what the faces are compared by, to see what a neural network adds:

- `uv run faces.py --features embedding` compares the 128 numbers SFace describes a face with, by their angle.
- `uv run faces.py --features landmarks` compares where the eyes, nose and mouth corners are, by Euclidean distance.

Each library does one step:

- OpenCV finds the face and those 5 landmarks with YuNet, turns the face upright, and embeds it with SFace.
- USearch keeps one `bf16` vector per enrolled photo, with the person as the key, and finds the nearest one.
- NumKong compares the official pairs by the same angle, whatever the length of their vectors.
- NumPy picks the distance beyond which even the nearest person is a stranger, and counts the mistakes.

Scored on Labeled Faces in the Wild, where people with a single photo are strangers, never enrolled.
Half of them choose the threshold, half test it, while everyone else is looked up by their last photo.

Pick how USearch looks for the nearest person, as a wrong name may cost more than a slow answer:

- `uv run faces.py --traversal scan` compares a face with every enrolled one, so it never misses the nearest.
- `uv run faces.py --traversal walk` follows a graph past most of them, for galleries too large to scan.

`--device metal --traversal walk` walks the graph on an Apple GPU, if USearch is built with its Metal kernels,
by adding `--config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all` after `uv run`.

Photos and pairs: https://ndownloader.figshare.com/files/5976018 and https://ndownloader.figshare.com/files/5976006
Models, under MIT and Apache 2.0: https://github.com/opencv/opencv_zoo

File: face-biometrics/faces.py
Author: Ash Vardanian
Date: December 23, 2026
"""

import os
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, NamedTuple, get_args

import cv2
import numkong as nk
import numpy as np
from numpy.typing import NDArray
from usearch import DenseIndex, DenseMetric, Executor, Scalar, Traversal
from usearch.keys import keys_to_integers


Device = Literal["cpu", "metal"]
"""Processors that can store and search the faces."""

Features = Literal["embedding", "landmarks"]
"""Descriptions of a face that can be compared."""

Strategy = Literal["scan", "walk"]
"""Ways to find the nearest person, exact and approximate."""

TRAVERSALS: dict[Strategy, Traversal] = {"scan": Traversal.SCAN, "walk": Traversal.WALK}
"""USearch traversal behind each strategy."""

DIMENSIONS: dict[Features, int] = {"embedding": 128, "landmarks": 10}
"""Length of each description."""

METRICS: dict[Features, DenseMetric] = {"embedding": DenseMetric.ANGULAR, "landmarks": DenseMetric.EUCLIDEAN}
"""Distance each description is compared by."""

TOLERATED_STRANGERS = 0.01
"""Share of strangers we accept mistaking for an enrolled person."""

FOLDS = 10
"""Parts of the official pairs, each scored with a threshold chosen on the others."""


class Album(NamedTuple):
    """Photos ordered by person, described by one vector each."""

    folders: NDArray[np.str_]
    """Names of the folders, one per person."""
    people: NDArray[np.int64]
    """Position of the person in every photo."""
    has_face: NDArray[np.bool_]
    """Whether a face was found in every photo."""
    vectors: NDArray[np.float32]
    """Description of the face in every photo."""


def describe(faces: NDArray, image: NDArray, recognizer: cv2.FaceRecognizerSF, features: Features) -> NDArray:
    """Describe the most central face by one vector, as people in the background may be larger."""
    height, width = image.shape[:2]
    offsets = faces[:, :2] + faces[:, 2:4] / 2 - (width / 2, height / 2)
    face = faces[np.linalg.norm(offsets, axis=1).argmin()]
    if features == "embedding":
        return recognizer.feature(recognizer.alignCrop(image, face))[0]

    # As complex numbers, points move by adding, and turn until the eyes are level by multiplying
    points = face[4:14:2] + 1j * face[5:14:2]
    points -= points.mean()
    points *= np.exp(-1j * np.angle(points[1] - points[0]))
    return np.column_stack((points.real, points.imag)).ravel() / np.linalg.norm(points)


def load_album(
    photos: Path, detector: Path, recognizer: Path, confidence: float, features: Features, threads: int
) -> Album:
    """Describe the face in every photo, giving each thread its own copy of both models."""
    paths = sorted(photos.glob("*/*.jpg"))
    folders, people = np.unique([path.parent.name for path in paths], return_inverse=True)
    has_face = np.zeros(len(paths), dtype=np.bool_)
    vectors = np.zeros((len(paths), DIMENSIONS[features]), dtype=np.float32)

    def fill(rows: range) -> None:
        find = cv2.FaceDetectorYN.create(str(detector), "", (250, 250), confidence)
        embed = cv2.FaceRecognizerSF.create(str(recognizer), "")
        for row in rows:
            image = cv2.imread(str(paths[row]))
            if image is None:
                raise ValueError(f"Can't read photo {row}")
            find.setInputSize((image.shape[1], image.shape[0]))
            succeeded, faces = find.detect(image)
            if not succeeded:
                raise ValueError(f"Can't look for faces in photo {row}")
            if faces is not None:
                has_face[row] = True
                vectors[row] = describe(faces, image, embed, features)

    cv2.setNumThreads(1)  # every photo already has its own thread
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(fill, (range(first, len(paths), threads) for first in range(threads))))
    print(f"Found no face in {np.sum(~has_face)} of {len(paths)} photos of {len(folders)} people")
    return Album(folders, people, has_face, vectors)


def print_share(what: str, hits: NDArray[np.bool_]) -> None:
    """Print how often something happened."""
    print(f"{what:42} {hits.sum():>5} of {hits.size:>5}  {hits.mean():7.2%}")


def score_verification(album: Album, pairs: Path) -> None:
    """Tell whether two photos show one person, for the 6,000 official pairs."""
    first_photos = np.searchsorted(album.people, np.arange(len(album.folders)))

    def locate(folder: str, number: str) -> int:
        return first_photos[np.searchsorted(album.folders, folder)] + int(number) - 1

    # After a header, "folder 1 2" is one person, and "folder 1 other 2" is two
    lines = [line.split("\t") for line in pairs.read_text().splitlines()[1:]]
    same = np.array([len(line) == 3 for line in lines])
    first = np.array([locate(line[0], line[1]) for line in lines])
    second = np.array([locate(line[-2] if len(line) == 4 else line[0], line[-1]) for line in lines])

    distances = np.empty(len(lines), dtype=np.float64)
    nk.angular(album.vectors[first], album.vectors[second], out=distances)
    distances[~(album.has_face[first] & album.has_face[second])] = np.inf
    thresholds = 1 - np.arange(1000) / 1000
    told_apart = (distances[:, None] < thresholds) == same[:, None]
    folds = told_apart.reshape(FOLDS, -1, len(thresholds))
    correct = folds.sum(axis=1)
    chosen = (correct.sum(axis=0) - correct).argmax(axis=1)
    print_share("Official pairs told apart", folds[np.arange(FOLDS), :, chosen])


def score_identification(
    album: Album, features: Features, photos_per_person: int, device: Device, traversal: Strategy, threads: int
) -> None:
    """Name known people and turn strangers away, counting both kinds of mistakes."""
    counts = np.bincount(album.people)
    last_photos = counts.cumsum() - 1
    known, strangers = last_photos[counts > 1], last_photos[counts == 1]
    photos_left = last_photos[album.people] - np.arange(len(album.people))
    numbers = counts[album.people] - photos_left
    enrolled = np.flatnonzero((numbers <= photos_per_person) & (photos_left > 0) & album.has_face)

    executor = Executor.for_ram(threads=threads) if device == "cpu" else Executor.for_vram()
    make_index = {"cpu": DenseIndex.init_ram, "metal": DenseIndex.init_vram}[device]
    index = make_index(DIMENSIONS[features], METRICS[features], Scalar.BF16).on(executor)
    index.insert(album.people[enrolled], album.vectors[enrolled])

    def identify(photos: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Find the nearest person and how far they are, or nobody at all without a face."""
        people, distances = np.full(len(photos), -1), np.full(len(photos), np.inf)
        found = album.has_face[photos]
        matches = index.search(album.vectors[photos[found]], 1, traversal=TRAVERSALS[traversal])
        people[found] = keys_to_integers(matches.keys)[:, 0]
        distances[found] = np.asarray(matches.distances)[:, 0]
        return people, distances

    people, distances = identify(known)
    _, calibration = identify(strangers[::2])
    _, test = identify(strangers[1::2])
    threshold = np.sort(calibration)[int(len(calibration) * TOLERATED_STRANGERS)]
    print(f"Enrolled {len(enrolled)} photos, accepting distances below {threshold:.3f}")

    right = people == album.people[known]
    accepted = distances < threshold
    print_share("Known people ranked first", right)
    print_share("Known people ranked first and accepted", right & accepted)
    print_share("Known people accepted as somebody else", ~right & accepted)
    print_share("Unseen strangers accepted as somebody", test < threshold)


def main(
    photos: Path,
    pairs: Path | None,
    detector: Path,
    recognizer: Path,
    confidence: float,
    features: Features,
    photos_per_person: int,
    device: Device,
    traversal: Strategy,
    threads: int,
) -> None:
    """Describe all `photos` by their `features`, then score both tests."""
    threads = threads or os.cpu_count() or 1
    album = load_album(photos, detector, recognizer, confidence, features, threads)
    if pairs and features == "embedding":
        score_verification(album, pairs)
    score_identification(album, features, photos_per_person, device, traversal, threads)


if __name__ == "__main__":
    parser = ArgumentParser(description="Recognize people, or strangers", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--photos", type=Path, default="lfw", help="folder with one folder of photos per person")
    parser.add_argument("--pairs", type=Path, help="official verification pairs, to also check the embeddings")
    parser.add_argument("--detector", type=Path, default="face_detection_yunet_2026may.onnx", help="YuNet model")
    parser.add_argument("--recognizer", type=Path, default="face_recognition_sface_2021dec.onnx", help="SFace model")
    parser.add_argument("--confidence", type=float, default=0.6, help="lowest detector score that counts as a face")
    parser.add_argument(
        "--features", choices=get_args(Features), default="embedding", help="what faces are compared by"
    )
    parser.add_argument("--photos-per-person", type=int, default=1, help="photos to enroll, keeping the last one out")
    parser.add_argument("--device", choices=get_args(Device), default="cpu", help="where to index and search")
    parser.add_argument(
        "--traversal", choices=get_args(Strategy), default="scan", help="how to find the nearest person"
    )
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, or 0 for all cores")
    arguments = parser.parse_args()
    if arguments.device == "metal" and arguments.traversal == "scan":
        parser.error("Metal can't scan yet, so add --traversal walk")
    main(**vars(arguments))
