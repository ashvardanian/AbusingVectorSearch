"""Find a molecule after it changes shape and compare its neighbors by shape and by bonds.

PyArrow reads one row group from the public USearchMolecules example on AWS.
StringZilla checks that the two tables name the same molecules in the same order.
USearch compares the first conformers with unseen second conformers by Euclidean distance,
and compares ECFP4 fingerprints by Jaccard distance.
NumKong scores the displayed pairs both ways.

    uv run molecules.py --row 0
    uv run molecules.py --traversal walk

Data: https://registry.opendata.aws/usearch-molecules/

File: bio-molecules/molecules.py
Author: Ash Vardanian
Date: December 24, 2026
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from typing import Literal, NamedTuple, get_args

import numkong as nk
import numpy as np
import pyarrow.fs as fs
import pyarrow.parquet as pq
import stringzilla as sz
from numpy.typing import NDArray
from usearch import DenseIndex, DenseMetric, Executor, Scalar, Traversal
from usearch.keys import keys_to_integers


Device = Literal["cpu", "metal"]
"""Where USearch builds and searches the graph."""

Strategy = Literal["scan", "walk"]
"""How USearch visits the library, exhaustively or by following links."""

SHARD = "usearch-molecules/data/example/parquet/0000000000-0001000000"
"""The first pair of molecular tables in the public example."""

NEIGHBORS = 10
"""Number of other molecules to compare between the two views."""


class Library(NamedTuple):
    """The same row names a molecule, its fingerprint and its lowest-energy shape."""

    smiles: NDArray[np.object_]
    fingerprints: NDArray[np.uint8]
    shapes: NDArray[np.float16]


def load_library(count: int) -> tuple[Library, NDArray[np.intp], NDArray[np.float16]]:
    """Pair molecules by key and sample queries whose second shape differs from their first."""
    bucket = fs.S3FileSystem(anonymous=True, region="us-west-2")
    bonds = pq.ParquetFile(f"{SHARD}.parquet", filesystem=bucket)
    poses = pq.ParquetFile(f"{SHARD}.3D.parquet", filesystem=bucket)
    molecules = bonds.read_row_group(0, columns=["key", "smiles", "ecfp4"])
    conformers = poses.read_row_group(0, columns=["key", "usrcat"])
    keys = molecules["key"].combine_chunks()
    other_keys = conformers["key"].combine_chunks()
    if not sz.equal(memoryview(keys.buffers()[1]), memoryview(other_keys.buffers()[1])):
        raise ValueError("The fingerprint and shape tables disagree on molecule keys")

    bits = molecules["ecfp4"].combine_chunks()
    fingerprints = np.frombuffer(bits.buffers()[1], dtype=np.uint8).reshape(len(bits), bits.type.byte_width)
    descriptors = conformers["usrcat"].combine_chunks()
    offsets = descriptors.offsets.to_numpy()
    vectors = descriptors.values.values.to_numpy().reshape(-1, 60)
    counts = np.diff(offsets)
    if np.any(counts == 0) or not np.isfinite(vectors).all():
        raise ValueError("Every molecule needs a finite shape")
    shapes = vectors[offsets[:-1]]
    eligible = np.flatnonzero(counts > 1)
    changed = np.any(shapes[eligible] != vectors[offsets[eligible] + 1], axis=1)
    queries = np.random.default_rng(0).choice(eligible[changed], count, replace=False)
    library = Library(molecules["smiles"].to_numpy(), fingerprints, shapes)
    return library, queries, vectors[offsets[queries] + 1]


def search(
    rows: NDArray[np.uint8] | NDArray[np.float16],
    queries: NDArray[np.uint8] | NDArray[np.float16],
    device: Device,
    traversal: Strategy,
    threads: int,
) -> NDArray[np.intp]:
    """Find one extra neighbor so removing the query still leaves a full list."""
    if rows.dtype == np.uint8:
        dimensions, metric, scalar = rows.shape[1] * 8, DenseMetric.JACCARD, Scalar.U1X8
    else:
        dimensions, metric, scalar = rows.shape[1], DenseMetric.EUCLIDEAN, Scalar.F16
    executor = Executor.for_ram(threads=threads) if device == "cpu" else Executor.for_vram()
    make_index = DenseIndex.init_ram if device == "cpu" else DenseIndex.init_vram
    index = make_index(dimensions, metric, scalar, connectivity=32).on(executor)
    index.insert(np.arange(len(rows), dtype=np.uint64), rows, dtype=scalar, expansion_factor=128)
    matches = index.search(
        queries,
        NEIGHBORS + 1,
        dtype=scalar,
        traversal=Traversal.SCAN if traversal == "scan" else Traversal.WALK,
        expansion_factor=256,
    )
    if np.asarray(matches.counts).min() < NEIGHBORS + 1:
        raise ValueError("USearch returned too few neighbors")
    return keys_to_integers(matches.keys).astype(np.intp)


def other_molecules(rows: NDArray[np.intp], queries: NDArray[np.intp]) -> NDArray[np.intp]:
    """Exclude the same molecule even when its other shape ranks far down the list."""
    places = np.argsort(rows == queries[:, None], axis=1, stable=True)[:, :NEIGHBORS]
    return np.take_along_axis(rows, places, axis=1)


def print_neighbors(
    library: Library, queries: NDArray[np.intp], fingerprints: NDArray[np.intp], shapes: NDArray[np.intp]
) -> None:
    """Compare the lists on held-out queries and show both distances for the selected molecule."""
    bonds = other_molecules(fingerprints, queries)
    poses = other_molecules(shapes, queries)
    common = (bonds[:-1, :, None] == poses[:-1, None, :]).any(axis=2)
    print(f"Other neighbors shared by bonds and shape: {common.mean():.2%}")
    print(f"Expected for independent random lists:    {NEIGHBORS / (len(library.smiles) - 1):.3%}")

    row = queries[-1]
    print(f"\nMolecule {row}: {library.smiles[row]}")
    print(f"{'Nearest by':<12} {'Row':>6}  {'Tanimoto':>8}  {'Shape gap':>9}  SMILES")
    others = np.array([bonds[-1, 0], poses[-1, 0]], dtype=np.intp)
    distances = np.empty(len(others), dtype=np.float32)
    gaps = np.empty_like(distances)
    nk.jaccard(library.fingerprints[row], library.fingerprints[others], dtype="uint1", out=distances)
    nk.euclidean(library.shapes[row], library.shapes[others], out=gaps)
    for view, name in enumerate(("Bonds", "Shape")):
        other = others[view]
        print(f"{name:<12} {other:6}  {1 - distances[view]:8.3f}  {gaps[view]:9.3f}  {library.smiles[other]}")


def main() -> None:
    """Look up unseen conformers and explore a selected molecule in both representations."""
    parser = ArgumentParser(
        description="Recognize a molecule when it changes shape", formatter_class=ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--row", type=int, default=0, help="Molecule to explore in the first row group")
    parser.add_argument("--device", choices=get_args(Device), default="cpu", help="Where to keep the graph")
    parser.add_argument("--traversal", choices=get_args(Strategy), default="scan", help="How to search the graph")
    parser.add_argument("--threads", type=int, default=6, help="CPU workers")
    arguments = parser.parse_args()
    device, traversal, threads = arguments.device, arguments.traversal, arguments.threads
    if device == "metal" and traversal == "scan":
        parser.error("Metal requires --traversal walk")
    if threads < 1 or arguments.row < 0:
        parser.error("Use a positive thread count and a nonnegative row")

    print("Reading fingerprints and conformers from USearchMolecules on AWS...", flush=True)
    library, queries, alternatives = load_library(1024)
    size = len(library.smiles)
    if arguments.row >= size:
        parser.error(f"Choose a row from 0 to {size - 1}")
    print(f"Looking for {len(queries):,} second conformers among {size:,} first conformers")
    # The final query explores the chosen first conformer and never contributes to the scores.
    queries = np.append(queries, arguments.row)
    alternatives = np.vstack((alternatives, library.shapes[arguments.row]))
    fingerprints = search(library.fingerprints, library.fingerprints[queries], device, traversal, threads)
    shapes = search(library.shapes, alternatives, device, traversal, threads)

    outlines = search(
        np.ascontiguousarray(library.shapes[:, :12]),
        np.ascontiguousarray(alternatives[:, :12]),
        device,
        traversal,
        threads,
    )
    print(f"{'Same molecule':<18} {'First':>9} {'Top ten':>9}")
    print(f"{'Random order':<18} {1 / size:9.3%} {NEIGHBORS / size:9.3%}")
    for name, neighbors in (("Shape alone", outlines), ("Shape and types", shapes)):
        found = neighbors[:-1, :NEIGHBORS] == queries[:-1, None]
        print(f"{name:<18} {found[:, 0].mean():9.3%} {found.any(axis=1).mean():9.3%}")
    print()
    print_neighbors(library, queries, fingerprints, shapes)


if __name__ == "__main__":
    main()
