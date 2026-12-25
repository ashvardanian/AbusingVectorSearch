"""Download short, freely licensed videos from the "Media of the day" category of Wikimedia Commons.

Commons already keeps a 240p copy of most videos, which is plenty for a perceptual hash and about a megabyte each.
The category is read from its oldest entry, so new uploads only append to the list and reruns resume where they stopped.
Every video keeps its own license, so `videos.csv` lists it next to the author and the page to credit.

    uv run download.py

File: video-hashes/download.py
Author: Ash Vardanian
Date: December 23, 2026
"""

import csv
import json
import time
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API = "https://commons.wikimedia.org/w/api.php"
"""Public endpoint of Wikimedia Commons, needing no account."""

HEADERS = {"User-Agent": "abusing-vector-search-demo/1.0"}
"""Wikimedia refuses clients that don't name themselves."""

SECONDS = range(20, 181)
"""Accepted durations, long enough to cut clips from and short enough to download quickly."""

PAUSE_SECONDS = 1.0
"""Delay before every request, as Wikimedia asks for sequential downloads."""


def fetch(url: str) -> bytes:
    """Download one address, waiting for as long as the server asks when it is busy."""
    while True:
        time.sleep(PAUSE_SECONDS)
        try:
            with urlopen(Request(url, headers=HEADERS), timeout=60) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in (429, 503):
                raise
            time.sleep(float(error.headers.get("Retry-After", 30)))


def list_videos() -> Iterator[dict[str, Any]]:
    """Walk the category from its oldest entry, yielding pages with a suitable length and a 240p copy."""
    parameters = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "generator": "categorymembers",
        "gcmtitle": "Category:Media of the day",
        "gcmtype": "file",
        "gcmsort": "timestamp",
        "gcmlimit": 50,
        "prop": "videoinfo",
        "viprop": "derivatives|extmetadata|size|url",
        "vilimit": 1,
    }
    continuation: dict[str, str] = {}
    while True:
        answer = json.loads(fetch(f"{API}?{urlencode(parameters | continuation)}"))
        for page in answer.get("query", {}).get("pages", []):
            info = page.get("videoinfo", [{}])[0]
            copies = (copy for copy in info.get("derivatives", []) if copy.get("transcodekey") == "240p.vp9.webm")
            copy = next(copies, None)
            if copy is None or int(info["duration"]) not in SECONDS:
                continue
            yield {"page": page["pageid"], "source": copy["src"], **info}
        if "continue" not in answer:
            return
        continuation = answer["continue"]


def main(directory: Path, count: int) -> None:
    """Fill `directory` with `count` videos, skipping those already there."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "videos.csv").open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(["file", "seconds", "license", "author", "page"])
        for number, video in enumerate(islice(list_videos(), count), start=1):
            path = directory / f"{video['page']}.webm"
            if not path.exists():
                path.write_bytes(fetch(video["source"]))
            metadata = video["extmetadata"]
            license_name, author = (metadata.get(key, {}).get("value", "") for key in ("LicenseShortName", "Artist"))
            table.writerow([path.name, int(video["duration"]), license_name, author, video["descriptionurl"]])
            print(f"{number}/{count} {license_name}: {video['descriptionurl']}")


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Download freely licensed videos", formatter_class=ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--directory", type=Path, default=Path("videos"), help="where to put the videos")
    parser.add_argument("--count", type=int, default=200, help="number of videos to download")
    main(**vars(parser.parse_args()))
