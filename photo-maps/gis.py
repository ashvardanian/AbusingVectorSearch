"""Find the 10 towns closest to your IP address by Haversine distance.

Expects `cities.csv` with `latitude` and `longitude` columns.

File: photo-maps/gis.py
Author: Ash Vardanian
Date: May 8, 2023
"""

import geocoder
import numpy as np
import pandas as pd
from usearch.index import Index


def main() -> None:
    towns = pd.read_csv("cities.csv")
    coordinates = np.ascontiguousarray(towns[["latitude", "longitude"]], dtype=np.float32)

    index = Index(ndim=2, metric="haversine", dtype="f32")
    index.add(np.arange(len(towns)), coordinates)

    my_coordinates = np.array(geocoder.ip("me").latlng, dtype=np.float32)
    matches = index.search(my_coordinates, 10)
    print(towns.iloc[matches.keys])


if __name__ == "__main__":
    main()
