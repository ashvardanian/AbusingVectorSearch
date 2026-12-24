"""Name every tourist attraction you can see from here, with buildings, trees and hills blocking the view.

A map lists the sights around you, but not which ones hide behind the next street, so the libraries split the work:

- Rasterio turns two laser scans of Edinburgh, with and without buildings and trees, into grids of heights.
- USearch reads such a grid in place, lists attractions around you with `NEAR`, and checks sight lines with `VISIBLE`.
  Given a compass heading, `SEEN` also drops what a camera pointed there would leave out of its frame.
- NumKong ranks attractions by Vincenty distance alone, to show how many of the closest ones are out of sight.
  It is an alternative to PyProj for distances on the ellipsoid, 5-7x faster on common hardware.
  It also finds the highest cell of every attraction, 8x faster than NumPy, as it skips gaps in the scan by itself.
- PyProj and NumPy check the answers without the index, following every sight line in short steps.

An attraction counts as visible if its highest point is, so you may miss the top while standing at the door.
The grid keeps one height per cell, so bridges and arches become walls, and trees as solid as houses.

Run `uv run attractions.py 55.9548 -3.1828` for the view from Calton Hill, or add `--heading 240` to face the Castle.

Expects three files:

- `surface.tif` and `ground.tif` from the Scottish Public Sector LiDAR, 860 MB together.
  Contains public sector information licensed under the Open Government Licence v3.0:
  https://srsp-open-data.s3.eu-west-2.amazonaws.com/lidar/phase-5/dsm/27700/gridded/NT27SE_50CM_DSM_PHASE5.tif
  https://srsp-open-data.s3.eu-west-2.amazonaws.com/lidar/phase-5/dtm/27700/gridded/NT27SE_50CM_DTM_PHASE5.tif
- `attractions.json`, (c) OpenStreetMap contributors, Open Database License, from https://overpass-turbo.eu:
  [out:json][bbox:55.916,-3.202,55.959,-3.122];
  (nwr[tourism~"attraction|viewpoint|museum|gallery"][name];
  nwr[historic~"castle|monument|city_gate|ruins|tower"][name]; nwr[man_made=tower][name];); out tags bb;

File: photo-maps/attractions.py
Author: Ash Vardanian
Date: May 8, 2023
"""

import json
import os
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Literal, NamedTuple

import numkong as nk
import numpy as np
import rasterio
from numpy.typing import NDArray
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from usearch import Arena, Error, Executor, GeospatialIndex, GeospatialRelation, GPUVendor, On, Traversal
from usearch.keys import keys_to_integers


TraversalName = Literal["walk", "scan"]
"""Follow the links of a graph past most rows, or compare a query to all of them."""

TRAVERSALS_BY_NAME = {"walk": Traversal.WALK, "scan": Traversal.SCAN}
"""Ways to visit the rows, as USearch calls them."""

GPU_VENDORS_BY_PREFIX = {"cuda": GPUVendor.NVIDIA, "rocm": GPUVendor.AMD}
"""Prefixes of GPUs in `--devices`, without Metal, as it has no 64-bit floats for sight lines."""

type Float64Array = NDArray[np.float64]
"""Degrees and meters, as positions on a planet outgrow `float32`."""

FIELDS_PER_OBSERVATION = 11
"""Width of a USearch observation, starting with the latitude, longitude and altitude."""

HEADING_COLUMN, FIELD_OF_VIEW_COLUMN = 4, 7
"""Columns of an observation that describe where a camera looks."""

ROW_STEP_DEGREES = 1 / 111_195
"""Height of a grid cell, about 1 meter from north to south."""

EYE_HEIGHT_METRES = 1.7
"""Height of a camera above the ground."""

TARGET_LIFT_METRES = 0.5
"""Height of a target above its roof, as a point exactly on the grid can hide behind itself."""

SIGHT_LINE_STEP_METRES = 0.5
"""Distance between the checks along an exact sight line, half of a cell."""

EARTH_RADIUS_METRES = 6_371_008.8
"""Mean radius, for a planet simplified to a sphere."""

REFRACTED_CURVATURE_SHARE = 1 / 7
"""Share of the Earth's curvature that air bends light by, same as in USearch."""

VIEWPOINTS_COUNT = 400
"""Random places to look around from when checking the accuracy."""

NEIGHBORS_PER_QUERY = 10
"""Number of attractions that a plain nearest-neighbor search returns."""

TO_EARTH_CENTERED_METRES = Transformer.from_crs("EPSG:4979", "EPSG:4978")
"""Converts latitudes, longitudes and altitudes to meters from the center of the Earth."""


class HeightGrid:
    """Heights over evenly spaced latitudes and longitudes, missing where the scan has none."""

    def __init__(self, path: str, threads: int) -> None:
        """Resample a GeoTIFF file from its national projection."""
        with rasterio.Env(GDAL_NUM_THREADS=threads), rasterio.open(path) as file:
            west, south, east, north = transform_bounds(file.crs, "EPSG:4326", *file.bounds)
            self.row_step = ROW_STEP_DEGREES
            self.column_step = self.row_step / np.cos(np.radians((south + north) / 2))
            self.north, self.west = north - self.row_step / 2, west + self.column_step / 2
            with WarpedVRT(
                file,
                crs="EPSG:4326",
                transform=from_origin(west, north, self.column_step, self.row_step),
                height=int((north - south) / self.row_step),
                width=int((east - west) / self.column_step),
                resampling=Resampling.bilinear,
                nodata=np.nan,
            ) as warped:
                self.heights: NDArray[np.float32] = warped.read(1)

    def cells(self, latitudes: Float64Array, longitudes: Float64Array) -> tuple[Float64Array, Float64Array]:
        """Convert degrees to fractional rows and columns."""
        return (self.north - latitudes) / self.row_step, (longitudes - self.west) / self.column_step

    def positions(self, rows: NDArray[np.intp], columns: NDArray[np.intp], lift: float) -> Float64Array:
        """Return latitudes, longitudes and altitudes of points some meters above the cells."""
        altitudes = self.heights[rows, columns].astype(np.float64) + lift
        return np.column_stack((self.north - rows * self.row_step, self.west + columns * self.column_step, altitudes))

    def interpolate(self, latitudes: Float64Array, longitudes: Float64Array) -> Float64Array:
        """Blend the heights of the 4 closest cells."""
        rows, columns = self.cells(latitudes, longitudes)
        top, left = rows.astype(np.intp), columns.astype(np.intp)
        down, right = rows - top, columns - left
        upper = self.heights[top, left] * (1 - right) + self.heights[top, left + 1] * right
        lower = self.heights[top + 1, left] * (1 - right) + self.heights[top + 1, left + 1] * right
        return upper * (1 - down) + lower * down


class Attraction(NamedTuple):
    """A named place, reduced to the highest grid cell of its mapped outline."""

    name: str
    row: int
    column: int


def locate_attraction(element: dict, surface: HeightGrid) -> Attraction | None:
    """Find the highest cell of a mapped place, if the scan covers any of it."""
    # Single points have no outline, only a latitude and a longitude
    outline = element.get("bounds") or {
        "minlat": element["lat"],
        "maxlat": element["lat"],
        "minlon": element["lon"],
        "maxlon": element["lon"],
    }
    rows, columns = surface.cells(
        np.array([outline["maxlat"], outline["minlat"]]), np.array([outline["minlon"], outline["maxlon"]])
    )
    top, left = max(round(rows[0]) - 1, 0), max(round(columns[0]) - 1, 0)
    heights = surface.heights[top : max(round(rows[1]) + 2, 0), left : max(round(columns[1]) + 2, 0)]
    highest = nk.argmax(heights) if heights.size else None
    if highest is None:
        return None
    row, column = divmod(highest, heights.shape[1])
    return Attraction(element["tags"]["name"], top + row, left + column)


def load_attractions(path: Path, surface: HeightGrid) -> list[Attraction]:
    """Read the mapped places that the scan covers."""
    located = (locate_attraction(element, surface) for element in json.loads(path.read_text())["elements"])
    return [attraction for attraction in located if attraction]


def pad_to_observations(positions: Float64Array) -> Float64Array:
    """Pad latitudes, longitudes and altitudes to USearch observations, leaving the rest unrecorded."""
    observations = np.full((len(positions), FIELDS_PER_OBSERVATION), np.nan)
    observations[:, :3] = positions
    return observations


class DeviceSetup(NamedTuple):
    """What runs the searches, how to make an index it can use, and how a query visits the targets."""

    executor: Executor
    make_index: Callable[..., GeospatialIndex]
    traversal: Traversal


def open_devices(devices: str, traversal: TraversalName, threads: int) -> DeviceSetup:
    """Start CPU threads, or open GPUs of one vendor by names like `cuda:0,cuda:1`."""
    if devices == "cpu":
        return DeviceSetup(Executor.for_ram(threads=threads), GeospatialIndex.init_ram, TRAVERSALS_BY_NAME[traversal])
    prefixes, _, numbers = zip(*(name.partition(":") for name in devices.split(",")), strict=True)
    vendor = GPU_VENDORS_BY_PREFIX.get(prefixes[0])
    if vendor is None or len(set(prefixes)) > 1 or not all((number or "0").isdecimal() for number in numbers):
        raise SystemExit(
            "--devices must be cpu, or GPUs of one vendor like rocm:0 or cuda:0,cuda:1, as Metal lacks 64-bit floats"
        )
    if traversal == "scan":
        raise SystemExit(f"USearch can't scan on {devices} yet, so add --traversal walk")
    ordinals = [int(number or 0) for number in numbers]
    try:
        executor = Executor.for_vram(devices=ordinals)
    except Error as error:
        raise SystemExit(f"USearch can't open {devices}: {error}") from None
    if Arena(executor).describe().vendor != vendor:
        raise SystemExit(f"USearch wasn't built for {devices}")
    make_index = partial(GeospatialIndex.init_vram, devices=ordinals)
    return DeviceSetup(executor, make_index, TRAVERSALS_BY_NAME[traversal])


def index_targets_over_terrain(setup: DeviceSetup, grid: HeightGrid, targets: Float64Array) -> On[GeospatialIndex]:
    """Index the targets over a grid of obstacles, which an index in RAM reads in place."""
    index = setup.make_index(
        terrain={
            "heights": grid.heights,
            "north_latitude_degrees": grid.north,
            "west_longitude_degrees": grid.west,
            "row_step_degrees": grid.row_step,
            "column_step_degrees": grid.column_step,
        }
    ).on(setup.executor)
    index.insert(np.arange(len(targets)), pad_to_observations(targets))
    return index


def mark_related_targets(
    index: On[GeospatialIndex],
    eyes: Float64Array,
    relation: GeospatialRelation,
    metres: float,
    traversal: Traversal,
) -> NDArray[np.bool_]:
    """Mark which targets are related to every eye, one row per eye."""
    pairs = index.within(pad_to_observations(eyes), metres=metres, relation=relation, traversal=traversal)
    found = np.zeros((len(eyes), index.describe().size), dtype=np.bool_)
    rows = np.repeat(np.arange(len(eyes)), np.diff(np.asarray(pairs.offsets).astype(np.intp)))
    found[rows, keys_to_integers(np.asarray(pairs.keys)).astype(np.intp)] = True
    return found


def mark_nearest_targets(eyes: Float64Array, targets: Float64Array) -> NDArray[np.bool_]:
    """Mark the targets closest to every eye, whether or not anything blocks the view.

    NumKong measures along the ellipsoid, as an alternative to PyProj that is 5-7x faster on common hardware.
    """
    packed_eyes, packed_targets = (nk.vincentys_pack(*np.radians(places[:, :2].T)) for places in (eyes, targets))
    metres = np.asarray(nk.vincentys_packed(packed_eyes, packed_targets))
    found = np.zeros(metres.shape, dtype=np.bool_)
    nearest = np.argpartition(metres, NEIGHBORS_PER_QUERY, axis=1)[:, :NEIGHBORS_PER_QUERY]
    np.put_along_axis(found, nearest, True, axis=1)
    return found


def scan_visible_targets(
    grid: HeightGrid, eyes: Float64Array, targets: Float64Array, metres: float
) -> NDArray[np.bool_]:
    """Walk along all sight lines up to `metres` long at once, leaving each when something rises above it."""
    starts, ends = (np.column_stack(TO_EARTH_CENTERED_METRES.transform(*places.T)) for places in (eyes, targets))
    distances = np.sqrt(nk.sqeuclideans3d(starts, ends))
    visible = distances <= metres
    rows, columns = np.nonzero(visible)
    lengths = distances[rows, columns]
    directions = (ends[columns] - starts[rows]) / lengths[:, None]
    lines = np.arange(len(lengths))
    for walked in np.arange(SIGHT_LINE_STEP_METRES, metres, SIGHT_LINE_STEP_METRES):
        lines = lines[walked < lengths[lines]]
        points = starts[rows[lines]] + directions[lines] * walked
        latitudes, longitudes, altitudes = TO_EARTH_CENTERED_METRES.transform(*points.T, direction="INVERSE")
        # Air bends light towards the ground, so the real path arcs above the straight one
        altitudes += REFRACTED_CURVATURE_SHARE * walked * (lengths[lines] - walked) / (2 * EARTH_RADIUS_METRES)
        blocked = altitudes < grid.interpolate(latitudes, longitudes)
        visible[rows[lines[blocked]], columns[lines[blocked]]] = False
        lines = lines[~blocked]
    return visible


def print_attractions_in_view(
    index: On[GeospatialIndex],
    attractions: list[Attraction],
    query: Float64Array,
    metres: float,
    traversal: Traversal,
) -> None:
    """Name the attractions that one observer sees, looking all around or only where a camera points."""
    relation = GeospatialRelation.VISIBLE if np.isnan(query[0, HEADING_COLUMN]) else GeospatialRelation.SEEN
    matches = index.search(query, len(attractions), metres=metres, relation=relation, traversal=traversal)[0]
    print(f"You see {len(matches)} of {len(attractions)} mapped attractions, looking up to {metres:.0f} m away:")
    for key, distance in matches:
        print(f"- {attractions[int(key)].name}, {distance:.0f} m away")


def sample_open_places(surface: HeightGrid, ground: HeightGrid) -> Float64Array:
    """Pick random streets, squares and parks, where the scan met neither roofs nor trees, and stand there."""
    cells = np.flatnonzero(np.abs(surface.heights - ground.heights) < 0.1)
    sample = np.random.default_rng(seed=42).choice(cells, VIEWPOINTS_COUNT, replace=False)
    rows, columns = np.divmod(sample, ground.heights.shape[1])
    return ground.positions(rows, columns, EYE_HEIGHT_METRES)


def print_precision_and_recall(answers: dict[str, NDArray[np.bool_]], exact: NDArray[np.bool_]) -> None:
    """Compare the answers to an exact scan, pair by pair."""
    print(f"From {len(exact)} random places in the open, an exact scan finds", end=" ")
    print(f"{exact.sum()} pairs of a place and an attraction in view:")
    for title, found in answers.items():
        correct = (found & exact).sum()
        precision, recall = correct / found.sum(), correct / exact.sum()
        print(f"- {title}: {found.sum()} found, {precision:.1%} precision, {recall:.1%} recall")


def main(
    latitude: float,
    longitude: float,
    heading: float,
    field_of_view: float,
    metres: float,
    devices: str,
    traversal: TraversalName,
    threads: int,
) -> None:
    """Name the attractions in view, then score such answers from random places against an exact scan."""
    threads = threads or os.cpu_count() or 1
    setup = open_devices(devices, traversal, threads)
    # Idle threads would spin while the files are decoded, and later while the exact scan runs
    setup.executor.drain()
    surface, ground = HeightGrid("surface.tif", threads), HeightGrid("ground.tif", threads)
    attractions = load_attractions(Path("attractions.json"), surface)
    cells = np.array([(attraction.row, attraction.column) for attraction in attractions])
    targets = surface.positions(cells[:, 0], cells[:, 1], TARGET_LIFT_METRES)
    index, hills_index = (index_targets_over_terrain(setup, grid, targets) for grid in (surface, ground))

    altitude = ground.interpolate(np.array([latitude]), np.array([longitude]))[0] + EYE_HEIGHT_METRES
    query = pad_to_observations(np.array([[latitude, longitude, altitude]]))
    query[0, [HEADING_COLUMN, FIELD_OF_VIEW_COLUMN]] = heading, field_of_view
    print_attractions_in_view(index, attractions, query, metres, setup.traversal)

    eyes = sample_open_places(surface, ground)
    mark_targets = partial(mark_related_targets, eyes=eyes, metres=metres, traversal=setup.traversal)
    answers = {
        f"{NEIGHBORS_PER_QUERY} nearest by Vincenty": mark_nearest_targets(eyes, targets),
        "All attractions nearby": mark_targets(index, relation=GeospatialRelation.NEAR),
        "Not hidden by hills": mark_targets(hills_index, relation=GeospatialRelation.VISIBLE),
        "Not hidden by anything": mark_targets(index, relation=GeospatialRelation.VISIBLE),
    }
    setup.executor.drain()
    print_precision_and_recall(answers, scan_visible_targets(surface, eyes, targets, metres))


if __name__ == "__main__":
    parser = ArgumentParser(description="Name the sights in view", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("latitude", nargs="?", type=float, default=55.9548, help="degrees north")
    parser.add_argument("longitude", nargs="?", type=float, default=-3.1828, help="degrees east")
    parser.add_argument(
        "--heading", type=float, default=np.nan, help="degrees clockwise from north, if a camera points there"
    )
    parser.add_argument("--field-of-view", type=float, default=60.0, help="degrees a camera with a heading covers")
    parser.add_argument("--metres", type=float, default=3_000.0, help="how far to look")
    parser.add_argument("--devices", default="cpu", help="where to search: cpu, or GPUs like cuda:0,cuda:1 or rocm:0")
    parser.add_argument("--traversal", choices=TRAVERSALS_BY_NAME, default="walk", help="how to look for attractions")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, or 0 for all cores")
    main(**vars(parser.parse_args()))
