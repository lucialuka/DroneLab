"""Reproject a USGS BathymetryA [2m] crop for the offline Canyon Head scene.

Input: BathymetryA_2m_MontereyCanyon.tif, USGS DS 781.
https://cmgds.marine.usgs.gov/data/csmp/MontereyCanyon/data_catalog_MontereyCanyon.html

Requires rasterio for this conversion only. The vertical datum remains NAVD88.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

WEST, SOUTH, EAST, NORTH = -121.8340, 36.8030, -121.8130, 36.8200
WIDTH, HEIGHT = 812, 834  # about 2.3 m per sample at this latitude


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dst = np.full((HEIGHT, WIDTH), np.nan, dtype="float32")
    transform = from_bounds(WEST, SOUTH, EAST, NORTH, WIDTH, HEIGHT)
    with rasterio.open(args.source) as src:
        reproject(
            rasterio.band(src, 1), dst, dst_transform=transform, dst_crs="EPSG:4326",
            dst_nodata=np.nan, resampling=Resampling.bilinear,
        )
    with rasterio.open(
        args.output, "w", driver="GTiff", width=WIDTH, height=HEIGHT, count=1, dtype="float32",
        transform=transform, crs="EPSG:4326", nodata=np.nan, compress="deflate", predictor=3,
    ) as output:
        output.write(dst, 1)
        output.update_tags(
            AREA_OR_POINT="Area", VERTICAL_DATUM="NAVD88",
            SOURCE="USGS and CSUMB Seafloor Mapping Lab, BathymetryA [2m], USGS DS 781",
        )


if __name__ == "__main__":
    main()
