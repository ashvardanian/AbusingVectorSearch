"""Find a molecule after it changes shape and compare its neighbors by shape and by bonds.

PyArrow reads one row group from the public USearchMolecules example on AWS.
StringZilla checks that the two tables name the same molecules in the same order.
USearch compares the first conformers with unseen second conformers by Euclidean distance,
and compares ECFP4 fingerprints by Jaccard distance.
NumKong compares the molecule on display to all others both ways.

    uv run molecules.py --row 0
    uv run molecules.py --traversal walk
    uv run molecules.py --traversal walk --devices metal:0

Data: https://registry.opendata.aws/usearch-molecules/

File: bio-molecules/molecules.py
Author: Ash Vardanian
Date: December 24, 2026
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import numkong as nk
import numpy as np
import pyarrow.fs as fs
import pyarrow.parquet as pq
import stringzilla as sz
from numpy.typing import NDArray
from usearch import Arena, DenseIndex, DenseMetric, Executor, GPUVendor, Scalar, Traversal
from usearch.keys import keys_to_integers


TRAVERSALS_BY_NAME = {"scan": Traversal.SCAN, "walk": Traversal.WALK}
"""Compare a query to every row, or follow the links of a graph past most of them."""

GPU_VENDORS_BY_PREFIX = {"cuda": GPUVendor.NVIDIA, "hip": GPUVendor.AMD, "metal": GPUVendor.APPLE}
"""Prefixes of GPUs in `--devices`."""

MOLECULE_TABLES_PATH = "usearch-molecules/data/example/parquet/0000000000-0001000000"
"""First pair of tables in the public example, without their extensions."""

NEIGHBORS_PER_QUERY = 10


class MoleculeLibrary(NamedTuple):
    """The same row names a molecule, its fingerprint and its lowest-energy shape."""

    smiles: NDArray[np.object_]
    fingerprints: NDArray[np.uint8]
    shapes: NDArray[np.float16]


def load_molecules(count: int) -> tuple[MoleculeLibrary, NDArray[np.intp], NDArray[np.float16]]:
    """Pair molecules by key and sample queries whose second shape differs from their first."""
    bucket = fs.S3FileSystem(anonymous=True, region="us-west-2")
    bonds = pq.ParquetFile(f"{MOLECULE_TABLES_PATH}.parquet", filesystem=bucket)
    poses = pq.ParquetFile(f"{MOLECULE_TABLES_PATH}.3D.parquet", filesystem=bucket)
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
    library = MoleculeLibrary(molecules["smiles"].to_numpy(), fingerprints, shapes)
    return library, queries, vectors[offsets[queries] + 1]


class MoleculeView(NamedTuple):
    """One way to compare molecules, with a row for each."""

    rows: NDArray[np.uint8] | NDArray[np.float16]
    dimensions: int
    metric: DenseMetric
    scalar: Scalar


class DeviceSetup(NamedTuple):
    """What runs the searches, where indexes live to match, and how a query visits their rows."""

    executor: Executor
    make_index: Callable[..., DenseIndex]
    traversal: Traversal


def open_devices(devices: str, traversal: str, threads: int) -> DeviceSetup:
    """Start CPU threads, or open GPUs of one vendor by names like `cuda:0,cuda:1`."""
    if devices == "cpu":
        return DeviceSetup(Executor.for_ram(threads=threads), DenseIndex.init_ram, TRAVERSALS_BY_NAME[traversal])
    vendors, _, numbers = zip(*(name.partition(":") for name in devices.split(",")), strict=True)
    ordinals = [int(number or 0) for number in numbers]
    executor = Executor.for_vram(devices=ordinals)
    if {GPU_VENDORS_BY_PREFIX.get(vendor) for vendor in vendors} != {Arena(executor).describe().vendor}:
        raise SystemExit(f"USearch wasn't built for {devices}")
    if "metal" in vendors and traversal == "scan":
        raise SystemExit("Metal can't scan yet, so add --traversal walk")
    return DeviceSetup(executor, partial(DenseIndex.init_vram, devices=ordinals), TRAVERSALS_BY_NAME[traversal])


def find_neighbors(
    view: MoleculeView, queries: NDArray[np.uint8] | NDArray[np.float16], setup: DeviceSetup
) -> NDArray[np.intp]:
    """Find one extra neighbor so removing the query still leaves a full list."""
    # A scan follows no links, so its index gets as few as possible
    connectivity, expansion_factor = (32, 128) if setup.traversal == Traversal.WALK else (2, 1)
    index = setup.make_index(view.dimensions, view.metric, view.scalar, connectivity=connectivity).on(setup.executor)
    keys = np.arange(len(view.rows), dtype=np.uint64)
    index.insert(keys, view.rows, dtype=view.scalar, expansion_factor=expansion_factor)
    wanted = NEIGHBORS_PER_QUERY + 1
    matches = index.search(queries, wanted, dtype=view.scalar, traversal=setup.traversal, expansion_factor=256)
    if np.asarray(matches.counts).min() < wanted:
        raise ValueError("USearch returned too few neighbors")
    return keys_to_integers(matches.keys).astype(np.intp)


def drop_query_itself(rows: NDArray[np.intp], queries: NDArray[np.intp]) -> NDArray[np.intp]:
    """Exclude the same molecule even when its other shape ranks far down the list."""
    places = np.argsort(rows == queries[:, None], axis=1, stable=True)[:, :NEIGHBORS_PER_QUERY]
    return np.take_along_axis(rows, places, axis=1)


def print_recognition_rates(size: int, queries: NDArray[np.intp], views: dict[str, NDArray[np.intp]]) -> None:
    """Count how often the second shape of a molecule leads back to its first one."""
    print(f"{'Same molecule':<18} {'First':>9} {'Top ten':>9}")
    print(f"{'Random order':<18} {1 / size:9.3%} {NEIGHBORS_PER_QUERY / size:9.3%}")
    for name, neighbors in views.items():
        found = neighbors[:, :NEIGHBORS_PER_QUERY] == queries[:, None]
        print(f"{name:<18} {found[:, 0].mean():9.3%} {found.any(axis=1).mean():9.3%}")


def print_shared_neighbors(size: int, bonds: NDArray[np.intp], poses: NDArray[np.intp]) -> None:
    """Compare the lists of other molecules by bonds and by shape."""
    common = (bonds[:, :, None] == poses[:, None, :]).any(axis=2)
    print(f"\nOther neighbors shared by bonds and shape: {common.mean():.2%}")
    print(f"Expected for independent random lists:    {NEIGHBORS_PER_QUERY / (size - 1):.3%}")


def print_closest_molecules(library: MoleculeLibrary, row: int) -> None:
    """Compare a molecule to all others both ways, and show the closest by bonds and by shape."""
    distances, gaps = np.empty(len(library.smiles), dtype=np.float32), np.empty(len(library.smiles), dtype=np.float32)
    nk.jaccard(library.fingerprints[row], library.fingerprints, dtype="uint1", out=distances)
    nk.euclidean(library.shapes[row], library.shapes, out=gaps)
    others = np.delete(np.arange(len(library.smiles)), row)
    print(f"\nMolecule {row}: {library.smiles[row]}")
    print(f"{'Nearest by':<12} {'Row':>6}  {'Tanimoto':>8}  {'Shape gap':>9}  SMILES")
    for name, scores in (("Bonds", distances), ("Shape", gaps)):
        other = others[np.argmin(scores[others])]
        print(f"{name:<12} {other:6}  {1 - distances[other]:8.3f}  {gaps[other]:9.3f}  {library.smiles[other]}")


def main(row: int, devices: str, traversal: str, threads: int) -> None:
    """Look up unseen conformers and explore a selected molecule in both representations."""
    print("Reading fingerprints and conformers from USearchMolecules on AWS...", flush=True)
    library, queries, alternatives = load_molecules(1024)
    size = len(library.smiles)
    if not 0 <= row < size:
        raise SystemExit(f"Choose a row from 0 to {size - 1}")
    print(f"Looking for {len(queries):,} second conformers among {size:,} first conformers")

    bonds = MoleculeView(library.fingerprints, library.fingerprints.shape[1] * 8, DenseMetric.JACCARD, Scalar.U1X8)
    shape = MoleculeView(library.shapes, library.shapes.shape[1], DenseMetric.EUCLIDEAN, Scalar.F16)
    outline = shape._replace(rows=np.ascontiguousarray(library.shapes[:, :12]), dimensions=12)

    # Idle threads would spin through the download, so they start after it
    setup = open_devices(devices, traversal, threads)
    by_outline = find_neighbors(outline, np.ascontiguousarray(alternatives[:, :12]), setup)
    by_shape = find_neighbors(shape, alternatives, setup)
    by_bonds = find_neighbors(bonds, library.fingerprints[queries], setup)
    print_recognition_rates(size, queries, {"Shape alone": by_outline, "Shape and types": by_shape})
    print_shared_neighbors(size, drop_query_itself(by_bonds, queries), drop_query_itself(by_shape, queries))
    print_closest_molecules(library, row)


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Recognize a molecule when it changes shape", formatter_class=ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--row", type=int, default=0, help="molecule to explore in the first row group")
    parser.add_argument("--traversal", choices=TRAVERSALS_BY_NAME, default="scan", help="how to find neighbors")
    parser.add_argument("--devices", default="cpu", help="where to search: cpu, or GPUs like metal:0 or cuda:0,cuda:1")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, or 0 for all cores")
    main(**vars(parser.parse_args()))
