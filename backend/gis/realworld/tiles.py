"""Tile proxy with disk cache, concurrency limiting, retries, and Google Photorealistic 3D Tiles reverse proxy."""

from __future__ import annotations

import asyncio
import logging
import random
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional, Tuple
from urllib.parse import urlencode

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from backend import config as _cfg
from backend.config import get_google_maps_api_key
from backend.gis.realworld.bathymetry import SURVEY_LABELS
from backend.gis.realworld.geo import MAX_AREA_KM2

logger = logging.getLogger("dronelab.realworld.tiles")

USER_AGENT = "DroneLab/1.0 (contact: local)"
CACHE_CONTROL_HEADER = "public, max-age=86400"
GOOGLE_3D_BASE = "https://tile.googleapis.com"

LAYER_SPECS: Dict[str, Dict[str, Any]] = {
    "imagery": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "content_type": "image/jpeg",
        "ext": "jpg",
        "max_zoom": 19,
    },
    "ocean_base": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}",
        "content_type": "image/jpeg",
        "ext": "jpg",
        "max_zoom": 13,
    },
    "osm": {
        "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "content_type": "image/png",
        "ext": "png",
        "max_zoom": 19,
    },
    "terrain": {
        "url": "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png",
        "content_type": "image/png",
        "ext": "png",
        "max_zoom": 15,
    },
}

_tile_semaphore = asyncio.Semaphore(12)


class TileFetchError(RuntimeError):
    """Raised when a tile cannot be fetched after retries."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def get_capabilities() -> Dict[str, Any]:
    """Return /api/geo/capabilities contract payload without ever exposing secrets."""
    return {
        "google_photorealistic_3d": bool(get_google_maps_api_key()),
        "imagery": ["esri_world_imagery"],
        "ocean_imagery": "esri_world_ocean_base",
        "terrain": "aws_terrarium",
        "bathymetry": "aws_terrarium_global_bathy",
        "bathymetry_sources": [*SURVEY_LABELS, "aws_terrarium_global_bathy"],
        "vector": "openstreetmap_overpass",
        "geocoder": "nominatim",
        "max_area_km2": int(MAX_AREA_KM2),
    }


def _tile_cache_path(layer: str, z: int, x: int, y: int, cache_dir: Optional[Path] = None) -> Path:
    root = cache_dir if cache_dir is not None else _cfg.TILES_CACHE_DIR
    spec = LAYER_SPECS[layer]
    return root / layer / str(z) / str(x) / f"{y}.{spec['ext']}"


def validate_tile_coords(layer: str, z: int, x: int, y: int) -> None:
    if layer not in LAYER_SPECS:
        raise TileFetchError(404, f"Unknown tile layer: {layer}")
    max_z = int(LAYER_SPECS[layer]["max_zoom"])
    if z < 0 or z > max_z:
        raise TileFetchError(404, f"Zoom {z} out of range [0, {max_z}] for layer '{layer}'")
    limit = (1 << z) - 1
    if x < 0 or x > limit or y < 0 or y > limit:
        raise TileFetchError(404, f"Tile coordinates ({z}/{x}/{y}) out of range [0, {limit}]")


async def fetch_tile(
    layer: str,
    z: int,
    x: int,
    y: int,
    *,
    client: Optional[httpx.AsyncClient] = None,
    cache_dir: Optional[Path] = None,
    retries: int = 3,
    timeout_s: float = 15.0,
) -> Tuple[bytes, str, bool]:
    """Fetch a single tile with disk cache, concurrency limiting, and jittered retries.

    Returns (tile_bytes, content_type, from_cache).
    Raises TileFetchError(404|502, reason) on failure.
    """
    validate_tile_coords(layer, z, x, y)
    spec = LAYER_SPECS[layer]
    content_type = str(spec["content_type"])
    cache_path = _tile_cache_path(layer, z, x, y, cache_dir=cache_dir)

    if cache_path.exists():
        data = cache_path.read_bytes()
        if data:
            return data, content_type, True

    url = str(spec["url"]).format(z=z, x=x, y=y)
    own_client = client is None
    last_err = "unknown error"

    async def _do_fetch(c: httpx.AsyncClient) -> bytes:
        nonlocal last_err
        for attempt in range(max(1, retries)):
            try:
                async with _tile_semaphore:
                    resp = await c.get(url, headers={"User-Agent": USER_AGENT})
                if resp.status_code == 200 and resp.content:
                    return resp.content
                if resp.status_code == 404:
                    raise TileFetchError(404, f"Upstream tile {layer}/{z}/{x}/{y} not found (HTTP 404)")
                last_err = f"HTTP {resp.status_code}"
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    await asyncio.sleep((0.4 * (2 ** attempt)) + random.uniform(0.05, 0.25))
                    continue
                raise TileFetchError(502, f"Upstream tile {layer}/{z}/{x}/{y} failed ({last_err})")
            except TileFetchError:
                raise
            except (httpx.TimeoutException, httpx.HTTPError) as exc:
                last_err = str(exc) or type(exc).__name__
                if attempt < retries - 1:
                    await asyncio.sleep((0.4 * (2 ** attempt)) + random.uniform(0.05, 0.25))
                    continue
                raise TileFetchError(502, f"Upstream tile {layer}/{z}/{x}/{y} unreachable: {last_err}") from exc
        raise TileFetchError(502, f"Upstream tile {layer}/{z}/{x}/{y} failed: {last_err}")

    if own_client:
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as c:
            data = await _do_fetch(c)
    else:
        data = await _do_fetch(client)

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        tmp_path.write_bytes(data)
        tmp_path.replace(cache_path)
    except Exception as exc:
        logger.debug("Failed writing tile cache %s: %s", cache_path, exc)

    return data, content_type, False


def _sanitize_key(text: str, api_key: str) -> str:
    if not api_key:
        return text
    return text.replace(api_key, "***")


async def proxy_google_3d_tiles(path: str, request: Request) -> StreamingResponse | JSONResponse:
    """Reverse proxy to https://tile.googleapis.com/<path> injecting GOOGLE_MAPS_API_KEY server-side.

    NEVER leaks the key in response body, headers, redirects, or logs.
    """
    api_key = get_google_maps_api_key()
    if not api_key:
        return JSONResponse(status_code=404, content={"error": "google_3d_not_configured"})

    clean_path = path.lstrip("/")
    if ".." in clean_path.split("/"):
        raise HTTPException(status_code=400, detail="Invalid tile path")

    # Forward all query params EXCEPT any user-supplied 'key' (always override with server key)
    params: list[tuple[str, str]] = [
        (k, v) for k, v in request.query_params.multi_items() if k.lower() != "key"
    ]
    params.append(("key", api_key))
    upstream_url = f"{GOOGLE_3D_BASE}/{clean_path}?{urlencode(params)}"

    # Forward safe request headers
    fwd_headers: Dict[str, str] = {"User-Agent": USER_AGENT}
    for h in ("accept", "accept-encoding", "if-none-match", "if-modified-since"):
        if h in request.headers:
            fwd_headers[h] = request.headers[h]

    client = httpx.AsyncClient(timeout=30.0, follow_redirects=True)
    try:
        req = client.build_request(request.method, upstream_url, headers=fwd_headers)
        upstream_resp = await client.send(req, stream=True)
    except httpx.HTTPError as exc:
        await client.aclose()
        safe_msg = _sanitize_key(str(exc) or type(exc).__name__, api_key)
        logger.warning("Google 3D Tiles upstream error for /%s: %s", clean_path, safe_msg)
        return JSONResponse(status_code=502, content={"error": "google_3d_upstream_error", "detail": safe_msg})

    # Build safe response headers (never forward Location or anything containing api_key)
    resp_headers: Dict[str, str] = {}
    for h in ("cache-control", "etag", "last-modified", "content-length"):
        if h in upstream_resp.headers:
            val = _sanitize_key(upstream_resp.headers[h], api_key)
            resp_headers[h] = val
    if "cache-control" not in resp_headers:
        resp_headers["cache-control"] = "public, max-age=3600"

    content_type = upstream_resp.headers.get("content-type", "application/octet-stream")
    status_code = upstream_resp.status_code

    async def _stream() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream_resp.aiter_bytes(chunk_size=65536):
                if api_key.encode("utf-8") in chunk:
                    chunk = chunk.replace(api_key.encode("utf-8"), b"***")
                yield chunk
        finally:
            await upstream_resp.aclose()
            await client.aclose()

    return StreamingResponse(
        _stream(),
        status_code=status_code,
        media_type=content_type,
        headers=resp_headers,
    )
