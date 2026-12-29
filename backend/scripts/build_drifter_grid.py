"""Reproduce the compact CC BY 4.0 NOAA/AOML climatology. See docs/MARINE.md."""
import io
from pathlib import Path

import httpx
import numpy as np
from scipy.io import netcdf_file

BASE = "https://erddap.aoml.noaa.gov/gdp/erddap/griddap/drifter_monthlymeans.nc"
SLICE = "[0:1:11][0:4:1439][0:4:631]"


def convert(raw: bytes) -> None:
    with netcdf_file(io.BytesIO(raw), "r", mmap=False) as dataset:
        arrays = dataset.variables
        # Store U/V in mm/s, SST in hundredths of a degree; -32768 is missing.
        scaled = []
        for key, scale, lower, upper in (("U", 1000, -5, 5), ("V", 1000, -5, 5), ("SST", 100, -2.5, 40)):
            a = arrays[key].data
            assert a.shape == (12, 360, 158)
            scaled.append(np.where((a >= lower) & (a <= upper), np.rint(a*scale), -32768).astype("<i2"))
        np.savez_compressed(Path(__file__).parents[1] / "gis" / "drifters.npz",
                            lon=arrays["longitude"].data, lat=arrays["latitude"].data, fields=np.stack(scaled))


if __name__ == "__main__":
    response = httpx.get(BASE + "?" + ",".join(k + SLICE for k in ("U", "V", "SST")), timeout=120)
    response.raise_for_status()
    convert(response.content)
