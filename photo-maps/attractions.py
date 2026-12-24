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
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path
from typing import NamedTuple

import numkong as nk
import numpy as np
import rasterio
from numpy.typing import NDArray
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from usearch import Executor, GeospatialIndex, GeospatialRelation
from usearch.keys import keys_to_integers


type Doubles = NDArray[np.float64]
"""Degrees and meters, as positions on a planet outgrow `float32`."""

OBSERVATION_FIELDS = 11
"""Width of a USearch observation, starting with the latitude, longitude and altitude."""

HEADING, FIELD_OF_VIEW = 4, 7
"""Columns of an observation that describe where a camera looks."""

CELL_DEGREES = 1 / 111_195
"""Height of a grid cell, about 1 meter from north to south."""

EYE_METRES = 1.7
"""Height of the observer's eyes above the ground."""

ROOF_METRES = 0.5
"""Height of a target above its roof, as a point exactly on the grid can hide behind itself."""

STEP_METRES = 0.5
"""Distance between the checks along an exact sight line, half of a cell."""

EARTH_METRES = 6_371_008.8
"""Mean radius of the Earth."""

REFRACTION = 1 / 7
"""Share of the Earth's curvature that air bends light by, same as in USearch."""

VIEWPOINTS = 400
"""Number of random places in the open to score the answers from."""

NEAREST = 10
"""Number of attractions that a plain nearest-neighbor search returns."""

TO_EARTH_CENTERED = Transformer.from_crs("EPSG:4979", "EPSG:4978")
"""Converts latitudes, longitudes and altitudes to meters from the center of the Earth."""


class Grid:
    """Heights over evenly spaced latitudes and longitudes, missing where the scan has none."""

    def __init__(self, path: str) -> None:
        """Resample a GeoTIFF file from its national projection."""
        with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"), rasterio.open(path) as file:
            west, south, east, north = transform_bounds(file.crs, "EPSG:4326", *file.bounds)
            self.row_step, self.column_step = CELL_DEGREES, CELL_DEGREES / np.cos(np.radians((south + north) / 2))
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

    def cells(self, latitudes: Doubles, longitudes: Doubles) -> tuple[Doubles, Doubles]:
        """Convert degrees to fractional rows and columns."""
        return (self.north - latitudes) / self.row_step, (longitudes - self.west) / self.column_step

    def positions(self, rows: NDArray[np.intp], columns: NDArray[np.intp], lift: float) -> Doubles:
        """Return latitudes, longitudes and altitudes of points some meters above the cells."""
        altitudes = self.heights[rows, columns].astype(np.float64) + lift
        return np.column_stack((self.north - rows * self.row_step, self.west + columns * self.column_step, altitudes))

    def interpolate(self, latitudes: Doubles, longitudes: Doubles) -> Doubles:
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


def locate(element: dict, surface: Grid) -> Attraction | None:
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


def load_attractions(path: Path, surface: Grid) -> list[Attraction]:
    """Read the mapped places that the scan covers."""
    located = (locate(element, surface) for element in json.loads(path.read_text())["elements"])
    return [attraction for attraction in located if attraction]


def observe(positions: Doubles) -> Doubles:
    """Pad latitudes, longitudes and altitudes to USearch observations, leaving the rest unrecorded."""
    observations = np.full((len(positions), OBSERVATION_FIELDS), np.nan)
    observations[:, :3] = positions
    return observations


def make_index(grid: Grid, targets: Doubles) -> GeospatialIndex:
    """Index the targets over a grid of obstacles, which the index reads in place."""
    index = GeospatialIndex.init_ram(
        terrain={
            "heights": grid.heights,
            "north_latitude_degrees": grid.north,
            "west_longitude_degrees": grid.west,
            "row_step_degrees": grid.row_step,
            "column_step_degrees": grid.column_step,
        }
    )
    index.insert(np.arange(len(targets)), observe(targets))
    return index


def find(
    index: GeospatialIndex, executor: Executor, eyes: Doubles, relation: GeospatialRelation, metres: float
) -> NDArray[np.bool_]:
    """Mark which targets are related to every eye, one row per eye."""
    pairs = index.on(executor).within(observe(eyes), metres=metres, relation=relation)
    found = np.zeros((len(eyes), len(index)), dtype=np.bool_)
    rows = np.repeat(np.arange(len(eyes)), np.diff(np.asarray(pairs.offsets).astype(np.intp)))
    found[rows, keys_to_integers(np.asarray(pairs.keys)).astype(np.intp)] = True
    return found


def find_nearest(eyes: Doubles, targets: Doubles) -> NDArray[np.bool_]:
    """Mark the targets closest to every eye, whether or not anything blocks the view.

    NumKong measures along the ellipsoid, as an alternative to PyProj that is 5-7x faster on common hardware.
    """
    packed_eyes, packed_targets = (nk.vincentys_pack(*np.radians(places[:, :2].T)) for places in (eyes, targets))
    metres = np.asarray(nk.vincentys_packed(packed_eyes, packed_targets))
    found = np.zeros(metres.shape, dtype=np.bool_)
    np.put_along_axis(found, np.argpartition(metres, NEAREST, axis=1)[:, :NEAREST], True, axis=1)
    return found


def scan_visible(grid: Grid, eyes: Doubles, targets: Doubles, metres: float) -> NDArray[np.bool_]:
    """Walk along all sight lines up to `metres` long at once, leaving each when something rises above it."""
    starts, ends = (np.column_stack(TO_EARTH_CENTERED.transform(*places.T)) for places in (eyes, targets))
    distances = np.sqrt(nk.sqeuclideans3d(starts, ends))
    visible = distances <= metres
    rows, columns = np.nonzero(visible)
    lengths = distances[rows, columns]
    directions = (ends[columns] - starts[rows]) / lengths[:, None]
    lines = np.arange(len(lengths))
    for walked in np.arange(STEP_METRES, metres, STEP_METRES):
        lines = lines[walked < lengths[lines]]
        points = starts[rows[lines]] + directions[lines] * walked
        latitudes, longitudes, altitudes = TO_EARTH_CENTERED.transform(*points.T, direction="INVERSE")
        # Air bends light towards the ground, so the real path arcs above the straight one
        altitudes += REFRACTION * walked * (lengths[lines] - walked) / (2 * EARTH_METRES)
        blocked = altitudes < grid.interpolate(latitudes, longitudes)
        visible[rows[lines[blocked]], columns[lines[blocked]]] = False
        lines = lines[~blocked]
    return visible


def print_view(index: GeospatialIndex, attractions: list[Attraction], query: Doubles, metres: float) -> None:
    """Name the attractions that one observer sees, looking all around or only where a camera points."""
    relation = GeospatialRelation.VISIBLE if np.isnan(query[0, HEADING]) else GeospatialRelation.SEEN
    matches = index.search(query, len(attractions), metres=metres, relation=relation)[0]
    print(f"You see {len(matches)} of {len(attractions)} mapped attractions, looking up to {metres:.0f} m away:")
    for key, distance in matches:
        print(f"- {attractions[int(key)].name}, {distance:.0f} m away")


def sample_open_places(surface: Grid, ground: Grid) -> Doubles:
    """Pick random streets, squares and parks, where the scan met neither roofs nor trees, and stand there."""
    cells = np.flatnonzero(np.abs(surface.heights - ground.heights) < 0.1)
    sample = np.random.default_rng(seed=42).choice(cells, VIEWPOINTS, replace=False)
    rows, columns = np.divmod(sample, ground.heights.shape[1])
    return ground.positions(rows, columns, EYE_METRES)


def print_scores(answers: dict[str, NDArray[np.bool_]], exact: NDArray[np.bool_]) -> None:
    """Compare the answers to an exact scan, pair by pair."""
    print(f"From {len(exact)} random places in the open, an exact scan finds", end=" ")
    print(f"{exact.sum()} pairs of a place and an attraction in view:")
    for title, found in answers.items():
        correct = (found & exact).sum()
        precision, recall = correct / found.sum(), correct / exact.sum()
        print(f"- {title}: {found.sum()} found, {precision:.1%} precision, {recall:.1%} recall")


def main(latitude: float, longitude: float, heading: float, field_of_view: float, metres: float) -> None:
    """Name the attractions in view, then score such answers from random places against an exact scan."""
    surface, ground = Grid("surface.tif"), Grid("ground.tif")
    attractions = load_attractions(Path("attractions.json"), surface)
    cells = np.array([(attraction.row, attraction.column) for attraction in attractions])
    targets = surface.positions(cells[:, 0], cells[:, 1], ROOF_METRES)
    index, hills_index = make_index(surface, targets), make_index(ground, targets)

    altitude = ground.interpolate(np.array([latitude]), np.array([longitude]))[0] + EYE_METRES
    query = observe(np.array([[latitude, longitude, altitude]]))
    query[0, [HEADING, FIELD_OF_VIEW]] = heading, field_of_view
    print_view(index, attractions, query, metres)

    executor = Executor.for_ram()
    eyes = sample_open_places(surface, ground)
    answers = {
        f"{NEAREST} nearest by Vincenty": find_nearest(eyes, targets),
        "All attractions nearby": find(index, executor, eyes, GeospatialRelation.NEAR, metres),
        "Not hidden by hills": find(hills_index, executor, eyes, GeospatialRelation.VISIBLE, metres),
        "Not hidden by anything": find(index, executor, eyes, GeospatialRelation.VISIBLE, metres),
    }
    print_scores(answers, scan_visible(surface, eyes, targets, metres))


if __name__ == "__main__":
    parser = ArgumentParser(description="Name the sights in view", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("latitude", nargs="?", type=float, default=55.9548, help="degrees north")
    parser.add_argument("longitude", nargs="?", type=float, default=-3.1828, help="degrees east")
    parser.add_argument(
        "--heading", type=float, default=np.nan, help="degrees clockwise from north, if a camera points there"
    )
    parser.add_argument("--field-of-view", type=float, default=60.0, help="degrees a camera with a heading covers")
    parser.add_argument("--metres", type=float, default=3_000.0, help="how far to look")
    main(**vars(parser.parse_args()))
