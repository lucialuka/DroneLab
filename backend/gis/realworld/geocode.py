"""Geocoding proxy (Nominatim) + offline raw coordinate & map URL parser."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from backend.config import GEOCODE_CACHE_DIR

USER_AGENT = "DroneLab/1.0 (contact: local)"
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
NOMINATIM_TIMEOUT_S = 8.0
MIN_REQUEST_INTERVAL_S = 1.05
LRU_MAX_ENTRIES = 256


class _NominatimClient:
    """Rate-limited (<= 1 req/s), memory+disk cached Nominatim proxy."""

    def __init__(self, cache_dir: Path = GEOCODE_CACHE_DIR) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self._last_req_ts: float = 0.0
        self._mem_cache: OrderedDict[str, Any] = OrderedDict()

    def _cache_key(self, kind: str, key_str: str) -> str:
        return hashlib.sha256(f"{kind}:{key_str}".encode("utf-8")).hexdigest()[:24]

    def _get_cached(self, key: str) -> Optional[Any]:
        if key in self._mem_cache:
            self._mem_cache.move_to_end(key)
            return self._mem_cache[key]
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self._put_mem(key, data)
                return data
            except Exception:
                return None
        return None

    def _put_mem(self, key: str, value: Any) -> None:
        self._mem_cache[key] = value
        self._mem_cache.move_to_end(key)
        while len(self._mem_cache) > LRU_MAX_ENTRIES:
            self._mem_cache.popitem(last=False)

    def _put_cached(self, key: str, value: Any) -> None:
        self._put_mem(key, value)
        try:
            path = self.cache_dir / f"{key}.json"
            path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    async def _fetch_json(self, url: str, params: Dict[str, Any]) -> Any:
        async with self._lock:
            now = time.monotonic()
            wait = MIN_REQUEST_INTERVAL_S - (now - self._last_req_ts)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_req_ts = time.monotonic()

            async with httpx.AsyncClient(
                timeout=NOMINATIM_TIMEOUT_S,
                headers={"User-Agent": USER_AGENT, "Accept-Language": "en"},
                follow_redirects=True,
            ) as client:
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                return resp.json()


_client = _NominatimClient()


def _default_bbox_around(lat: float, lon: float, half_m: float = 250.0) -> List[float]:
    dlat = half_m / 111320.0
    cos_lat = max(0.05, math.cos(math.radians(lat)))
    dlon = half_m / (111320.0 * cos_lat)
    return [
        round(max(-85.0, lat - dlat), 6),
        round(max(-180.0, lon - dlon), 6),
        round(min(85.0, lat + dlat), 6),
        round(min(180.0, lon + dlon), 6),
    ]


def _make_coord_result(lat: float, lon: float, label: Optional[str] = None) -> List[Dict[str, Any]]:
    lat_r = round(lat, 6)
    lon_r = round(lon, 6)
    ns = "N" if lat_r >= 0 else "S"
    ew = "E" if lon_r >= 0 else "W"
    display = label or f"{abs(lat_r):.6f}° {ns}, {abs(lon_r):.6f}° {ew}"
    return [
        {
            "display_name": display,
            "lat": lat_r,
            "lon": lon_r,
            "type": "coordinate",
            "class": "coordinate",
            "importance": 1.0,
            "bbox": _default_bbox_around(lat_r, lon_r, 250.0),
            "place_id": f"coord_{lat_r:.6f}_{lon_r:.6f}",
        }
    ]


def _valid_latlon(lat: float, lon: float) -> bool:
    return math.isfinite(lat) and math.isfinite(lon) and (-90.0 <= lat <= 90.0) and (-180.0 <= lon <= 180.0)


# Regexes for coordinate parsing
_RE_GMAPS_AT = re.compile(r"@(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)")
_RE_OSM_HASH = re.compile(r"#map=\d+(?:\.\d+)?/(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)")
_RE_URL_QUERY_LL = re.compile(r"[?&](?:q|ll|query|center)=(-?\d+(?:\.\d+)?)[,+%2C\s]+(-?\d+(?:\.\d+)?)")
_RE_DMS_PART = re.compile(
    r"""
    (?P<pre>[NSEWnsew])?\s*
    (?P<deg>[+-]?\d+(?:\.\d+)?)\s*[°ºd]\s*
    (?:(?P<min>\d+(?:\.\d+)?)\s*['′m]\s*)?
    (?:(?P<sec>\d+(?:\.\d+)?)\s*(?:["″]|''|s)\s*)?
    (?P<post>[NSEWnsew])?
    """,
    re.VERBOSE,
)
_RE_DEC_WITH_HEMI = re.compile(
    r"""
    ^\s*
    (?P<p1>[NSns])?\s*(?P<v1>[+-]?\d+(?:\.\d+)?)\s*°?\s*(?P<h1>[NSns])?
    [\s,;]+
    (?P<p2>[EWew])?\s*(?P<v2>[+-]?\d+(?:\.\d+)?)\s*°?\s*(?P<h2>[EWew])?
    \s*$
    """,
    re.VERBOSE,
)
_RE_DEC_PLAIN = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*[,;\s]\s*([+-]?\d+(?:\.\d+)?)\s*$"
)


def parse_coordinate_query(query: str) -> Optional[Tuple[float, float]]:
    """Parse raw coordinates or Google Maps / OSM URLs into (lat, lon) without calling any network."""
    q = (query or "").strip()
    if not q:
        return None

    # 1. Google Maps @lat,lon or OSM #map=z/lat/lon or ?q=lat,lon URLs
    for pattern in (_RE_GMAPS_AT, _RE_OSM_HASH, _RE_URL_QUERY_LL):
        m = pattern.search(q)
        if m:
            lat, lon = float(m.group(1)), float(m.group(2))
            if _valid_latlon(lat, lon):
                return lat, lon

    # 2. DMS format (contains degree symbol or prime marks)
    if any(ch in q for ch in ("°", "º", "'", "′", '"', "″")):
        matches = list(_RE_DMS_PART.finditer(q))
        if len(matches) == 2:
            vals: List[Tuple[float, str]] = []
            for m in matches:
                deg = float(m.group("deg"))
                minutes = float(m.group("min") or 0.0)
                seconds = float(m.group("sec") or 0.0)
                sign = -1.0 if deg < 0 else 1.0
                val = sign * (abs(deg) + minutes / 60.0 + seconds / 3600.0)
                hemi = (m.group("pre") or m.group("post") or "").upper()
                if hemi in ("S", "W"):
                    val = -abs(val)
                elif hemi in ("N", "E"):
                    val = abs(val)
                vals.append((val, hemi))
            # Check if order is lon,lat (E/W first)
            if vals[0][1] in ("E", "W") and vals[1][1] in ("N", "S"):
                lat, lon = vals[1][0], vals[0][0]
            else:
                lat, lon = vals[0][0], vals[1][0]
            if _valid_latlon(lat, lon):
                return lat, lon

    # 3. Decimal with optional N/S/E/W suffixes/prefixes
    m = _RE_DEC_WITH_HEMI.match(q)
    if m:
        h1 = (m.group("p1") or m.group("h1") or "").upper()
        h2 = (m.group("p2") or m.group("h2") or "").upper()
        v1 = float(m.group("v1"))
        v2 = float(m.group("v2"))
        if h1 == "S":
            v1 = -abs(v1)
        elif h1 == "N":
            v1 = abs(v1)
        if h2 == "W":
            v2 = -abs(v2)
        elif h2 == "E":
            v2 = abs(v2)
        if _valid_latlon(v1, v2):
            return v1, v2

    # 4. Plain decimal "lat, lon" or "lat lon"
    m = _RE_DEC_PLAIN.match(q)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        if _valid_latlon(lat, lon):
            return lat, lon

    return None


def _normalize_nominatim_item(item: Dict[str, Any]) -> Dict[str, Any]:
    lat = float(item["lat"])
    lon = float(item["lon"])
    bb_raw = item.get("boundingbox")
    if isinstance(bb_raw, list) and len(bb_raw) == 4:
        # Nominatim boundingbox order is [south, north, west, east] -> contract is [south, west, north, east]
        bbox = [float(bb_raw[0]), float(bb_raw[2]), float(bb_raw[1]), float(bb_raw[3])]
    else:
        bbox = _default_bbox_around(lat, lon, 500.0)
    return {
        "display_name": str(item.get("display_name") or ""),
        "lat": lat,
        "lon": lon,
        "type": str(item.get("type") or item.get("addresstype") or "place"),
        "class": str(item.get("class") or "place"),
        "importance": float(item.get("importance") or 0.0),
        "bbox": bbox,
        "place_id": item.get("place_id"),
    }


async def search_places(q: str, limit: int = 8) -> List[Dict[str, Any]]:
    """Search places via coordinate parser (offline) or cached rate-limited Nominatim proxy."""
    q_clean = (q or "").strip()
    if not q_clean:
        return []
    limit = max(1, min(20, int(limit)))

    # Offline coordinate / map URL parse first (zero network calls)
    parsed = parse_coordinate_query(q_clean)
    if parsed is not None:
        return _make_coord_result(parsed[0], parsed[1])

    key = _client._cache_key("search", f"{q_clean.lower()}|{limit}")
    cached = _client._get_cached(key)
    if cached is not None:
        return cached

    params = {
        "q": q_clean,
        "format": "jsonv2",
        "addressdetails": 1,
        "limit": limit,
    }
    raw = await _client._fetch_json(NOMINATIM_SEARCH_URL, params)
    results = [_normalize_nominatim_item(it) for it in (raw or []) if "lat" in it and "lon" in it]
    _client._put_cached(key, results)
    return results


async def reverse_geocode(lat: float, lon: float) -> Dict[str, Any]:
    """Reverse geocode (lat, lon) via cached rate-limited Nominatim proxy."""
    if not _valid_latlon(lat, lon):
        raise ValueError(f"Invalid coordinates: lat={lat}, lon={lon}")
    key = _client._cache_key("reverse", f"{lat:.5f},{lon:.5f}")
    cached = _client._get_cached(key)
    if cached is not None:
        return cached

    params = {
        "lat": f"{lat:.6f}",
        "lon": f"{lon:.6f}",
        "format": "jsonv2",
        "addressdetails": 1,
    }
    raw = await _client._fetch_json(NOMINATIM_REVERSE_URL, params)
    out = {
        "display_name": str((raw or {}).get("display_name") or f"{lat:.5f}, {lon:.5f}"),
        "address": dict((raw or {}).get("address") or {}),
    }
    _client._put_cached(key, out)
    return out
