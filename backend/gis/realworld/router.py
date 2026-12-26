"""FastAPI router for /api/geo/* and /api/environments/realworld/* endpoints."""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Dict, List

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from backend.gis.realworld.builder import (
    BuildRealWorldRequest,
    get_job,
    list_realworld_scenes,
    load_realworld_scene,
    scene_dir,
    start_build_job,
)
from backend.gis.realworld.geocode import reverse_geocode, search_places
from backend.gis.realworld.tiles import (
    CACHE_CONTROL_HEADER,
    TileFetchError,
    fetch_tile,
    get_capabilities,
    proxy_google_3d_tiles,
)

logger = logging.getLogger("dronelab.realworld.router")

realworld_router = APIRouter(tags=["realworld"])


# --- Capabilities ---


@realworld_router.get("/api/geo/capabilities")
async def geo_capabilities() -> Dict[str, Any]:
    return get_capabilities()


# --- Search & Reverse Geocoding ---


@realworld_router.get("/api/geo/search")
async def geo_search(
    q: str = Query(..., min_length=1),
    limit: int = Query(default=8, ge=1, le=20),
) -> List[Dict[str, Any]]:
    try:
        return await search_places(q, limit=limit)
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Geocoder (Nominatim) request timed out after 8s.")
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Geocoder (Nominatim) request failed: {exc}")


@realworld_router.get("/api/geo/reverse")
async def geo_reverse(
    lat: float = Query(...),
    lon: float = Query(...),
) -> Dict[str, Any]:
    try:
        return await reverse_geocode(lat, lon)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Reverse geocoder (Nominatim) request timed out after 8s.")
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Reverse geocoder (Nominatim) request failed: {exc}")


@realworld_router.get("/api/geo/earth-thermal")
async def geo_earth_thermal(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    elevation_m: float | None = Query(default=None, ge=-500.0, le=9000.0),
    location_name: str = Query(default=""),
    live: bool = Query(default=True),
) -> Dict[str, Any]:
    from backend.gis.earth_thermal import resolve_earth_thermal

    cond = await resolve_earth_thermal(
        lat=lat,
        lon=lon,
        elevation_m=elevation_m,
        location_name=location_name,
        live=live,
    )
    return cond.model_dump()


# --- Cached Tile Proxy ---


@realworld_router.get("/api/geo/tiles/{layer}/{z}/{x}/{y}")
async def geo_tile_proxy(layer: str, z: int, x: int, y: int) -> Response:
    try:
        data, content_type, _ = await fetch_tile(layer, z, x, y)
    except TileFetchError as exc:
        return JSONResponse(status_code=exc.status_code, content={"error": str(exc)})
    return Response(
        content=data,
        media_type=content_type,
        headers={"Cache-Control": CACHE_CONTROL_HEADER},
    )


# --- Google Photorealistic 3D Tiles Reverse Proxy ---


@realworld_router.api_route(
    "/api/geo/google3d/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
)
async def geo_google_3d_proxy(path: str, request: Request) -> Response:
    return await proxy_google_3d_tiles(path, request)


# --- Real-World Scene Build Jobs & Assets ---


@realworld_router.post("/api/environments/realworld/build", status_code=202)
async def build_realworld_scene(req: BuildRealWorldRequest) -> Dict[str, str]:
    try:
        job = start_build_job(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"job_id": job.job_id}


@realworld_router.get("/api/environments/realworld/scenes")
async def list_scenes() -> List[Dict[str, Any]]:
    return list_realworld_scenes()


@realworld_router.get("/api/environments/realworld/jobs/{job_id}")
async def get_build_job_status(job_id: str) -> Dict[str, Any]:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Build job not found: {job_id}")
    return job.snapshot()


@realworld_router.get("/api/environments/realworld/jobs/{job_id}/events")
async def stream_build_job_events(job_id: str) -> StreamingResponse:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Build job not found: {job_id}")

    async def _sse() -> AsyncIterator[str]:
        async for snap in job.subscribe():
            yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@realworld_router.get("/api/environments/realworld/{scene_id}/terrain.f32")
async def get_scene_terrain(scene_id: str) -> FileResponse:
    try:
        path = scene_dir(scene_id) / "terrain.f32"
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Terrain asset not found for scene: {scene_id}")
    return FileResponse(
        path,
        media_type="application/octet-stream",
        headers={"Cache-Control": CACHE_CONTROL_HEADER},
    )


@realworld_router.get("/api/environments/realworld/{scene_id}/imagery.jpg")
async def get_scene_imagery(scene_id: str) -> FileResponse:
    try:
        path = scene_dir(scene_id) / "imagery.jpg"
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Imagery asset not found for scene: {scene_id}")
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": CACHE_CONTROL_HEADER},
    )


@realworld_router.get("/api/environments/realworld/{scene_id}")
async def get_scene_json(scene_id: str) -> Dict[str, Any]:
    try:
        scene = load_realworld_scene(scene_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if "earth_thermal" not in scene and isinstance(scene.get("origin"), dict):
        from backend.gis.earth_thermal import resolve_earth_thermal_offline

        orig = scene["origin"]
        scene = dict(scene)
        scene["earth_thermal"] = resolve_earth_thermal_offline(
            lat=float(orig.get("lat", 0.0)),
            lon=float(orig.get("lon", 0.0)),
            elevation_m=float(orig.get("alt_m", 0.0)),
            location_name=str(scene.get("name", "")),
        ).model_dump()
    return scene
