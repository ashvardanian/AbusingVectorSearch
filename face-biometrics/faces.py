"""Find the person in a new photo among enrolled people, or say that they are a stranger.

Pick what the faces are compared by, to see what a neural network adds:

- `uv run faces.py --features embedding` compares the 128 numbers SFace describes a face with, by their angle.
- `uv run faces.py --features landmarks` compares where the eyes, nose and mouth corners are, by Euclidean distance.

Each library does one step:

- OpenCV finds the face and those 5 landmarks with YuNet, and turns the face upright.
- ONNX Runtime embeds the upright faces with SFace, in batches on a GPU.
- USearch keeps one `f16` vector per enrolled photo, with the person as the key, and finds the nearest one.
- NumKong compares the official pairs by the same angle, whatever the length of their vectors.
- NumPy picks the distance beyond which even the nearest person is a stranger, and counts the mistakes.

Scored on Labeled Faces in the Wild, where people with a single photo are strangers, never enrolled.
Half of them choose the threshold, half test it, while everyone else is looked up by their last photo.

Pick how USearch looks for the nearest person, as a wrong name may cost more than a slow answer:

- `uv run faces.py --traversal scan` compares a face with every enrolled one, so it never misses the nearest.
- `uv run faces.py --traversal walk` follows a graph past most of them, for galleries too large to scan.

`--devices metal:0 --traversal walk` embeds and searches on an Apple GPU, if USearch is built with its Metal kernels,
by adding `--config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all` after `uv run`.

Photos and pairs: https://ndownloader.figshare.com/files/5976018 and https://ndownloader.figshare.com/files/5976006
Models, under MIT and Apache 2.0: https://github.com/opencv/opencv_zoo

File: face-biometrics/faces.py
Author: Ash Vardanian
Date: December 23, 2026
"""

import os
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched
from pathlib import Path
from typing import Literal, NamedTuple, get_args

import cv2
import numkong as nk
import numpy as np
import onnx
import onnxruntime as ort
import stringzilla as sz
from numpy.typing import NDArray
from usearch import Arena, DenseIndex, DenseMetric, Error, Executor, GPUVendor, Scalar, Traversal
from usearch.keys import keys_to_integers


FaceFeatures = Literal["embedding", "landmarks"]
"""Descriptions of a face that can be compared."""

TraversalName = Literal["walk", "scan"]
"""Follow the links of a graph past most rows, or compare a query to all of them."""

TRAVERSALS_BY_NAME = {"walk": Traversal.WALK, "scan": Traversal.SCAN}
"""Ways to visit the rows, as USearch calls them."""

GPU_VENDORS_BY_PREFIX = {"cuda": GPUVendor.NVIDIA, "metal": GPUVendor.APPLE}
"""Prefixes of GPUs in `--devices`."""

FEATURE_DIMENSIONS: dict[FaceFeatures, int] = {"embedding": 128, "landmarks": 10}
"""Numbers per face."""

FEATURE_METRICS: dict[FaceFeatures, DenseMetric] = {
    "embedding": DenseMetric.ANGULAR,
    "landmarks": DenseMetric.EUCLIDEAN,
}
"""How to compare two faces."""

TOLERATED_STRANGERS_SHARE = 0.01
"""Share of strangers we accept mistaking for an enrolled person."""

VERIFICATION_FOLDS = 10
"""Parts of the official pairs, each scored with a threshold chosen on the others."""


class PhotoAlbum(NamedTuple):
    """Photos ordered by person, described by one vector each."""

    folders: NDArray[np.str_]
    """Names of the folders, one per person."""
    people: NDArray[np.int64]
    """Position of the person in every photo."""
    has_face: NDArray[np.bool_]
    """Whether a face was found in every photo."""
    vectors: NDArray[np.float32]
    """Description of the face in every photo."""


class DeviceSetup(NamedTuple):
    """What runs SFace, on how many faces at once, and what runs the searches."""

    providers: list[tuple[str, dict[str, str]]]
    batch_size: int
    start_executor: Callable[[], Executor]
    make_index: Callable[..., DenseIndex]
    traversal: Traversal


def open_devices(devices: str, traversal: TraversalName, threads: int) -> DeviceSetup:
    """Use CPU threads, or open GPUs of one vendor by names like `cuda:0,cuda:1`."""
    if devices == "cpu":
        # Idle threads would spin while the photos are read, so they start later
        start = partial(Executor.for_ram, threads=threads)
        return DeviceSetup([("CPUExecutionProvider", {})], 1, start, DenseIndex.init_ram, TRAVERSALS_BY_NAME[traversal])
    prefixes, _, numbers = zip(*(name.partition(":") for name in devices.split(",")), strict=True)
    vendor = GPU_VENDORS_BY_PREFIX.get(prefixes[0])
    if vendor is None or len(set(prefixes)) > 1 or not all((number or "0").isdecimal() for number in numbers):
        raise SystemExit("--devices must be cpu, or GPUs of one vendor like metal:0 or cuda:0,cuda:1")
    if vendor != GPUVendor.NVIDIA and traversal == "scan":
        raise SystemExit(f"USearch can't scan on {devices} yet, so add --traversal walk")
    ordinals = [int(number or 0) for number in numbers]
    try:
        executor = Executor.for_vram(devices=ordinals)
    except Error as error:
        raise SystemExit(f"USearch can't open {devices}: {error}") from None
    if Arena(executor).describe().vendor != vendor:
        raise SystemExit(f"USearch wasn't built for {devices}")
    if vendor == GPUVendor.APPLE:
        providers = [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"})]
    else:
        providers = [("CUDAExecutionProvider", {"device_id": str(ordinal)}) for ordinal in ordinals]
    if providers[0][0] not in ort.get_available_providers():
        raise SystemExit(f"ONNX Runtime wasn't built for {devices}")
    make_index = partial(DenseIndex.init_vram, devices=ordinals)
    return DeviceSetup(providers, 8, lambda: executor, make_index, TRAVERSALS_BY_NAME[traversal])


def open_sface_sessions(recognizer: Path, setup: DeviceSetup) -> list[ort.InferenceSession]:
    """Load SFace once per device, for all threads to share."""
    model = onnx.load(recognizer)
    del model.graph.input[1:]  # the weights are listed as inputs too, and as such never treated as constant
    for tensor in (model.graph.input[0], model.graph.output[0]):
        tensor.type.tensor_type.shape.dim[0].dim_value = setup.batch_size
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1  # every photo already has its own thread
    options.log_severity_level = 3  # it warns that a GPU leaves small steps to the CPU
    network = model.SerializeToString()
    return [ort.InferenceSession(network, options, providers=[provider]) for provider in setup.providers]


def pick_most_central_face(faces: NDArray, image: NDArray) -> NDArray:
    """Pick the most central face, as people in the background may be larger."""
    height, width = image.shape[:2]
    offsets = faces[:, :2] + faces[:, 2:4] / 2 - (width / 2, height / 2)
    return faces[np.linalg.norm(offsets, axis=1).argmin()]


def normalize_landmarks(face: NDArray) -> NDArray:
    """Center the landmarks, turn the eyes level, and scale the vector to unit length."""
    # As complex numbers, points move by adding, and turn until the eyes are level by multiplying
    points = face[4:14:2] + 1j * face[5:14:2]
    points -= points.mean()
    points *= np.exp(-1j * np.angle(points[1] - points[0]))
    return np.column_stack((points.real, points.imag)).ravel() / np.linalg.norm(points)


def load_photo_album(
    photos: Path,
    detector: Path,
    recognizer: Path,
    confidence: float,
    features: FaceFeatures,
    setup: DeviceSetup,
    threads: int,
) -> PhotoAlbum:
    """Describe the face in every photo, giving each thread its own copy of the detector."""
    paths = sorted(photos.glob("*/*.jpg"))
    folders, people = np.unique([path.parent.name for path in paths], return_inverse=True)
    has_face = np.zeros(len(paths), dtype=np.bool_)
    vectors = np.zeros((len(paths), FEATURE_DIMENSIONS[features]), dtype=np.float32)
    aligner = cv2.FaceRecognizerSF.create(str(recognizer), "")
    sessions = open_sface_sessions(recognizer, setup)

    def describe_batches(thread: int) -> None:
        face_detector = cv2.FaceDetectorYN.create(str(detector), "", (250, 250), confidence)
        session = sessions[thread % len(sessions)]
        crops = np.zeros((setup.batch_size, 3, 112, 112), dtype=np.float32)
        for rows in batched(range(thread, len(paths), threads), setup.batch_size):
            for crop, row in zip(crops, rows, strict=False):
                image = cv2.imread(str(paths[row]))
                if image is None:
                    raise ValueError(f"Can't read photo {row}")
                face_detector.setInputSize((image.shape[1], image.shape[0]))
                succeeded, faces = face_detector.detect(image)
                if not succeeded:
                    raise ValueError(f"Can't look for faces in photo {row}")
                if faces is None:
                    continue
                has_face[row] = True
                face = pick_most_central_face(faces, image)
                if features == "embedding":
                    crop[::-1] = aligner.alignCrop(image, face).transpose(2, 0, 1)  # from BGR to RGB
                else:
                    vectors[row] = normalize_landmarks(face)
            if features == "embedding":
                outputs = session.run(None, {"data": crops})
                vectors[rows[0] : rows[-1] + 1 : threads] = np.asarray(outputs[0])[: len(rows)]

    cv2.setNumThreads(1)  # every photo already has its own thread
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(describe_batches, range(threads)))
    print(f"Found no face in {np.sum(~has_face)} of {len(paths)} photos of {len(folders)} people")
    return PhotoAlbum(folders, people, has_face, vectors)


def print_share(what: str, hits: NDArray[np.bool_]) -> None:
    """Print how often something happened."""
    print(f"{what:42} {hits.sum():>5} of {hits.size:>5}  {hits.mean():7.2%}")


def score_verification(album: PhotoAlbum, pairs: Path) -> None:
    """Tell whether two photos show one person, for the 6,000 official pairs."""
    starts = np.searchsorted(album.people, np.arange(len(album.folders)))
    first_photos = dict(zip(map(sz.hash, album.folders), starts, strict=True))

    def locate_photo(folder: sz.String, number: sz.String) -> int:
        # Python reads StringZilla's digits in place, but the type hints don't say so
        return first_photos[sz.hash(folder)] + int(number) - 1  # pyright: ignore[reportArgumentType]

    def read_pairs() -> Iterator[tuple[int, int, bool]]:
        lines = sz.String(sz.File(str(pairs))).split_iter("\n", skip_empty=True)
        next(lines)
        # After a header, "folder 1 2" is one person, and "folder 1 other 2" is two
        for line in lines:
            folder, number, *other, other_number = line.split_iter("\t")
            yield locate_photo(folder, number), locate_photo(other[0] if other else folder, other_number), not other

    pair_type = [("first", np.intp), ("second", np.intp), ("same", np.bool_)]
    photo_pairs = np.fromiter(read_pairs(), dtype=pair_type)
    first, second, same = (photo_pairs[name] for name in ("first", "second", "same"))

    distances = np.empty(len(photo_pairs), dtype=np.float64)
    nk.angular(album.vectors[first], album.vectors[second], out=distances)
    distances[~(album.has_face[first] & album.has_face[second])] = np.inf
    thresholds = 1 - np.arange(1000) / 1000
    told_apart = (distances[:, None] < thresholds) == same[:, None]
    folds = told_apart.reshape(VERIFICATION_FOLDS, -1, len(thresholds))
    correct = folds.sum(axis=1)
    chosen = (correct.sum(axis=0) - correct).argmax(axis=1)
    print_share("Official pairs told apart", folds[np.arange(VERIFICATION_FOLDS), :, chosen])


def score_identification(album: PhotoAlbum, features: FaceFeatures, photos_per_person: int, setup: DeviceSetup) -> None:
    """Name known people and turn strangers away, counting both kinds of mistakes."""
    counts = np.bincount(album.people)
    last_photos = counts.cumsum() - 1
    known, strangers = last_photos[counts > 1], last_photos[counts == 1]
    photos_left = last_photos[album.people] - np.arange(len(album.people))
    numbers = counts[album.people] - photos_left
    enrolled = np.flatnonzero((numbers <= photos_per_person) & (photos_left > 0) & album.has_face)

    index = setup.make_index(FEATURE_DIMENSIONS[features], FEATURE_METRICS[features], Scalar.F16).on(
        setup.start_executor()
    )
    index.insert(album.people[enrolled], album.vectors[enrolled])

    def find_nearest_people(photos: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Find the nearest person and how far they are, or nobody at all without a face."""
        people, distances = np.full(len(photos), -1), np.full(len(photos), np.inf)
        found = album.has_face[photos]
        matches = index.search(album.vectors[photos[found]], 1, traversal=setup.traversal)
        people[found] = keys_to_integers(matches.keys)[:, 0]
        distances[found] = np.asarray(matches.distances)[:, 0]
        return people, distances

    people, distances = find_nearest_people(known)
    _, calibration = find_nearest_people(strangers[::2])
    _, test = find_nearest_people(strangers[1::2])
    threshold = np.sort(calibration)[int(len(calibration) * TOLERATED_STRANGERS_SHARE)]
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
    features: FaceFeatures,
    photos_per_person: int,
    devices: str,
    traversal: TraversalName,
    threads: int,
) -> None:
    """Describe all `photos` by their `features`, then score both tests."""
    threads = threads or os.cpu_count() or 1
    setup = open_devices(devices, traversal, threads)
    album = load_photo_album(photos, detector, recognizer, confidence, features, setup, threads)
    if pairs and features == "embedding":
        score_verification(album, pairs)
    score_identification(album, features, photos_per_person, setup)


if __name__ == "__main__":
    parser = ArgumentParser(description="Recognize people, or strangers", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--photos", type=Path, default="lfw", help="folder with one folder of photos per person")
    parser.add_argument("--pairs", type=Path, help="official verification pairs, to also check the embeddings")
    parser.add_argument("--detector", type=Path, default="face_detection_yunet_2026may.onnx", help="YuNet model")
    parser.add_argument("--recognizer", type=Path, default="face_recognition_sface_2021dec.onnx", help="SFace model")
    parser.add_argument("--confidence", type=float, default=0.6, help="lowest detector score that counts as a face")
    parser.add_argument(
        "--features", choices=get_args(FaceFeatures), default="embedding", help="what faces are compared by"
    )
    parser.add_argument("--photos-per-person", type=int, default=1, help="photos to enroll, keeping the last one out")
    parser.add_argument(
        "--devices", default="cpu", help="where to embed and search: cpu, or GPUs like metal:0 or cuda:0,cuda:1"
    )
    parser.add_argument(
        "--traversal", choices=TRAVERSALS_BY_NAME, default="scan", help="how to find the nearest person"
    )
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, or 0 for all cores")
    main(**vars(parser.parse_args()))
