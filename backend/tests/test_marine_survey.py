"""Coverage and alignment regressions for the marine GIS scene builder."""

import asyncio
import io

import httpx
import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from backend.gis.realworld.bathymetry import fetch_gmrt_grid
from backend.gis.realworld.collision import RealWorldCollisionWorld
from backend.gis.realworld.terrain import TerrainSampler, fuse_topobathymetry


def _survey_tiff():
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550] = (0.01, 0.01, 0.0)
    tags[33922] = (0.0, 0.0, 0.0, -122.0, 37.0, 0.0)
    tags[34735] = (1, 1, 0, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326)
    data = io.BytesIO()
    elevations = np.array([[-80, -70, -60], [-90, -80, -70], [-100, -90, np.nan]], dtype=np.float32)
    Image.fromarray(elevations).save(data, format="TIFF", tiffinfo=tags)
    return data.getvalue()


def test_survey_grid_georeferences_north_rows_and_masks_gaps():
    def serve(req):
        assert req.url.params["layer"] == "topo-mask"
        return httpx.Response(200, content=_survey_tiff())

    async def fetch():
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            return await fetch_gmrt_grid(client, (36.9751, -121.9949, 36.9949, -121.9751), (3, 3))

    survey, cell_m = asyncio.run(fetch())
    assert survey[0, 0] == pytest.approx(-99.8, abs=0.02)
    assert survey[2, 2] == pytest.approx(-60.2, abs=0.02)
    assert np.isnan(survey[0, 2])
    assert min(cell_m) > 800


def test_fusion_retains_dry_land_and_wet_mask_bounds():
    land = np.zeros((5, 5))
    land[:, 0] = 4.0
    coarse = np.full((5, 5), -20.0)
    survey = np.full((5, 5), -80.0)
    survey[2, 2] = np.nan
    fused, meta = fuse_topobathymetry(land, coarse, regional_grid=(survey, [50.0, 50.0]))
    assert meta["source"] == "gmrt_multibeam"
    assert meta["fallback_source"] == "aws_terrarium_global_bathy"
    assert meta["regional_coverage"] == 0.95
    baseline, _ = fuse_topobathymetry(land, coarse)
    assert fused[2, 2] == baseline[2, 2]
    assert np.all(fused[:, 0] == 4.0)

    origin = -meta["sea_level_z"]
    sampler = TerrainSampler(fused - origin, (40, 40))
    rectangle = [[-20, -20], [20, -20], [20, 20], [-20, 20]]
    world = RealWorldCollisionWorld({
        "bathymetry": meta,
        "water": [{"id": "global_ocean_surface", "rings": [rectangle], "level_z": meta["sea_level_z"]}],
    }, sampler)
    assert not world.water_level_at(-20, 0)[0]
    assert not world.water_level_at(21, 0)[0]
    assert world.water_level_at(0, 0) == (True, meta["sea_level_z"])
