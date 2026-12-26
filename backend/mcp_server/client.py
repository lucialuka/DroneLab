"""Async HTTP and embedded in-process client for the DroneLab backend API."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import AsyncExitStack
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

logger = logging.getLogger("dronelab.mcp.client")

DEFAULT_API_URL = "http://127.0.0.1:8420"


class DroneLabClientError(Exception):
    """Base error raised by DroneLabClient."""


class DroneLabConnectionError(DroneLabClientError):
    """Raised when the DroneLab backend cannot be reached."""

    def __init__(self, base_url: str, cause: Optional[BaseException] = None) -> None:
        self.base_url = base_url
        self.cause = cause
        detail = f" ({cause})" if cause is not None else ""
        super().__init__(
            f"Could not connect to DroneLab backend at {base_url}{detail}. "
            "Make sure DroneLab is running (e.g. `uvicorn backend.main:app --port 8420`), "
            "set DRONELAB_API_URL if it listens on another address, or launch the MCP server "
            "with `--embedded` / `DRONELAB_MCP_EMBEDDED=1` for in-process mode."
        )


class DroneLabAPIError(DroneLabClientError):
    """Raised when the DroneLab backend returns an HTTP error response."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        *,
        endpoint: str = "",
        payload: Any = None,
    ) -> None:
        self.status_code = int(status_code)
        self.detail = str(detail)
        self.endpoint = endpoint
        self.payload = payload
        loc = f" ({endpoint})" if endpoint else ""
        super().__init__(f"DroneLab API error HTTP {self.status_code}{loc}: {self.detail}")


def _extract_error_detail(response: httpx.Response) -> Tuple[str, Any]:
    """Extract a readable message and parsed payload from a failed HTTP response."""
    payload: Any = None
    try:
        payload = response.json()
    except Exception:
        text = (response.text or "").strip()
        return text[:500] or f"HTTP {response.status_code}", None

    if isinstance(payload, dict):
        detail = payload.get("detail") or payload.get("error") or payload.get("message")
        if isinstance(detail, (dict, list)):
            return json.dumps(detail, default=str)[:800], payload
        if detail:
            return str(detail), payload
    return json.dumps(payload, default=str)[:500], payload


def _parse_sse_text(raw_text: str) -> List[Dict[str, Any]]:
    """Parse standard `data: {...}` Server-Sent Events lines into dicts."""
    events: List[Dict[str, Any]] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                parsed = json.loads(data_str)
                if isinstance(parsed, dict):
                    events.append(parsed)
                else:
                    events.append({"type": "data", "value": parsed})
            except json.JSONDecodeError:
                events.append({"type": "raw", "text": data_str})
    return events


class DroneLabClient:
    """Client for talking to DroneLab over HTTP or embedded in-process ASGI/TestClient.

    Supports three operating modes:
    1. Live HTTP backend at `DRONELAB_API_URL` (default `http://127.0.0.1:8420`).
    2. Embedded ASGI FastAPI app (`app=...`, using `httpx.ASGITransport`).
    3. Synchronous FastAPI/Starlette `TestClient` (`test_client=...`) for unit/integration tests.
    """

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        api_token: Optional[str] = None,
        app: Optional[Any] = None,
        test_client: Optional[Any] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        timeout_s: float = 30.0,
        manage_lifespan: bool = False,
    ) -> None:
        resolved_url = (base_url or os.getenv("DRONELAB_API_URL") or DEFAULT_API_URL).strip().rstrip("/")
        self.base_url: str = resolved_url or DEFAULT_API_URL
        raw_token = api_token if api_token is not None else os.getenv("DRONELAB_APP_TOKEN", "")
        self.api_token: Optional[str] = raw_token.strip() or None
        self.app = app
        self.test_client = test_client
        self._custom_transport = transport
        self.timeout_s = float(timeout_s)
        self._manage_lifespan = bool(manage_lifespan)
        self._http: Optional[httpx.AsyncClient] = None
        self._lifespan_stack: Optional[AsyncExitStack] = None

    @property
    def is_embedded(self) -> bool:
        return self.app is not None or self.test_client is not None

    @property
    def embedded_app(self) -> Optional[Any]:
        if self.app is not None:
            return self.app
        if self.test_client is not None and hasattr(self.test_client, "app"):
            return self.test_client.app
        return None

    def _default_headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {"Accept": "application/json"}
        if self.api_token:
            headers["X-DroneLab-Token"] = self.api_token
        return headers

    def _is_loopback(self) -> bool:
        try:
            host = (urlparse(self.base_url).hostname or "").lower()
            return host in ("127.0.0.1", "localhost", "::1")
        except Exception:
            return False

    async def start(self) -> "DroneLabClient":
        """Initialize embedded app lifespan (when requested) and HTTP client."""
        if self.app is not None and self._manage_lifespan and self._lifespan_stack is None:
            stack = AsyncExitStack()
            await stack.enter_async_context(self.app.router.lifespan_context(self.app))
            self._lifespan_stack = stack

        if self.test_client is None and self._http is None:
            transport = self._custom_transport
            if transport is None and self.app is not None:
                transport = httpx.ASGITransport(app=self.app)
            kwargs: Dict[str, Any] = {
                "base_url": self.base_url if transport is None else "http://dronelab.local",
                "headers": self._default_headers(),
                "timeout": httpx.Timeout(self.timeout_s, connect=min(5.0, self.timeout_s)),
            }
            if transport is not None:
                kwargs["transport"] = transport
            elif self._is_loopback():
                # Avoid system HTTP proxies breaking local 127.0.0.1 requests
                kwargs["trust_env"] = False
            self._http = httpx.AsyncClient(**kwargs)
        return self

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        if self._lifespan_stack is not None:
            await self._lifespan_stack.aclose()
            self._lifespan_stack = None

    async def __aenter__(self) -> "DroneLabClient":
        return await self.start()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._http is None:
            await self.start()
        assert self._http is not None
        return self._http

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Any] = None,
        files: Optional[Any] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout_s: Optional[float] = None,
        expect_json: bool = True,
    ) -> Any:
        """Perform an HTTP request against the DroneLab backend."""
        clean_path = path if path.startswith("/") else f"/{path}"
        req_headers = self._default_headers()
        if headers:
            req_headers.update(headers)
        clean_params = {k: v for k, v in (params or {}).items() if v is not None} or None

        try:
            if self.test_client is not None:
                tc_kwargs: Dict[str, Any] = {"headers": req_headers}
                if clean_params is not None:
                    tc_kwargs["params"] = clean_params
                if json_body is not None:
                    tc_kwargs["json"] = json_body
                if files is not None:
                    tc_kwargs["files"] = files
                response = await asyncio.to_thread(
                    self.test_client.request,
                    method.upper(),
                    clean_path,
                    **tc_kwargs,
                )
            else:
                http = await self._ensure_client()
                req_kwargs: Dict[str, Any] = {"headers": req_headers}
                if clean_params is not None:
                    req_kwargs["params"] = clean_params
                if json_body is not None:
                    req_kwargs["json"] = json_body
                if files is not None:
                    req_kwargs["files"] = files
                if timeout_s is not None:
                    req_kwargs["timeout"] = httpx.Timeout(timeout_s, connect=min(5.0, timeout_s))
                response = await http.request(method.upper(), clean_path, **req_kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, OSError) as exc:
            raise DroneLabConnectionError(self.base_url, exc) from exc
        except httpx.TimeoutException as exc:
            raise DroneLabClientError(
                f"DroneLab backend request timed out on {method.upper()} {clean_path}: {exc}"
            ) from exc

        if response.status_code >= 400:
            detail, payload = _extract_error_detail(response)
            raise DroneLabAPIError(
                response.status_code,
                detail,
                endpoint=f"{method.upper()} {clean_path}",
                payload=payload,
            )

        if not expect_json:
            return response.text
        if not response.content:
            return {}
        try:
            return response.json()
        except Exception:
            return {"raw_text": response.text}

    async def request_optional(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> Optional[Any]:
        """Call an endpoint that may not exist on older backend builds; returns None on 404/405/501."""
        try:
            return await self.request(method, path, **kwargs)
        except DroneLabAPIError as exc:
            if exc.status_code in (404, 405, 501):
                return None
            raise

    async def get(self, path: str, **kwargs: Any) -> Any:
        return await self.request("GET", path, **kwargs)

    async def post(self, path: str, **kwargs: Any) -> Any:
        return await self.request("POST", path, **kwargs)

    async def put(self, path: str, **kwargs: Any) -> Any:
        return await self.request("PUT", path, **kwargs)

    async def delete(self, path: str, **kwargs: Any) -> Any:
        return await self.request("DELETE", path, **kwargs)

    async def stream_sse_events(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        timeout_s: float = 90.0,
    ) -> List[Dict[str, Any]]:
        """Invoke a Server-Sent Events endpoint (e.g. /api/lucia/chat) and parse all JSON events."""
        raw_text = await self.request(
            method,
            path,
            json_body=json_body,
            headers={"Accept": "text/event-stream"},
            timeout_s=timeout_s,
            expect_json=False,
        )
        return _parse_sse_text(str(raw_text or ""))

    # ------------------------------------------------------------------
    # Health & Robots
    # ------------------------------------------------------------------

    async def health(self) -> Dict[str, Any]:
        return await self.get("/api/health")

    async def list_robots(self, query: str = "", collection: str = "all") -> Dict[str, Any]:
        return await self.get("/api/robots/catalog", params={"q": query, "collection": collection})

    async def get_active_robot(self) -> Dict[str, Any]:
        return await self.get("/api/robots/active")

    async def set_active_robot(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return await self.put("/api/robots/active", json_body=payload)

    async def select_robot(self, robot_id: str) -> Dict[str, Any]:
        return await self.put("/api/robots/active", json_body={"robot_id": robot_id})

    async def upload_robot_cad(self, filename: str, content: bytes) -> Dict[str, Any]:
        return await self.post(
            "/api/robots/upload-cad",
            files={"file": (filename, content, "application/octet-stream")},
            timeout_s=60.0,
        )

    # ------------------------------------------------------------------
    # Battery & Thermal (graceful Wave 1/2 endpoint support)
    # ------------------------------------------------------------------

    async def update_battery_thermal_config(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Try dedicated battery/thermal routes if mounted; returns None if not yet registered."""
        for method, path in (
            ("PUT", "/api/physics/battery-thermal"),
            ("POST", "/api/physics/battery-thermal"),
            ("PUT", "/api/thermal/config"),
            ("PUT", "/api/battery/config"),
        ):
            res = await self.request_optional(method, path, json_body=payload)
            if isinstance(res, dict):
                return res
        return None

    async def get_battery_thermal_status(self) -> Optional[Dict[str, Any]]:
        for path in ("/api/physics/battery-thermal", "/api/thermal/status", "/api/battery/status"):
            res = await self.request_optional("GET", path)
            if isinstance(res, dict):
                return res
        return None

    # ------------------------------------------------------------------
    # Environments, GIS & Global Earth Thermal
    # ------------------------------------------------------------------

    async def list_environment_presets(self) -> Dict[str, Any]:
        return await self.get("/api/environments/presets")

    async def get_active_environment(self) -> Dict[str, Any]:
        return await self.get("/api/environments/active")

    async def set_active_environment(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return await self.put("/api/environments/active", json_body=payload)

    async def fetch_geo_environment(
        self,
        *,
        south: float,
        west: float,
        north: float,
        east: float,
        location_name: str = "Selected Region",
        zoom: int = 14,
    ) -> Dict[str, Any]:
        return await self.post(
            "/api/environments/fetch-geo",
            json_body={
                "south": south,
                "west": west,
                "north": north,
                "east": east,
                "location_name": location_name,
                "zoom": zoom,
            },
            timeout_s=45.0,
        )

    async def build_course(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return await self.post("/api/environments/build-course", json_body=payload)

    async def trigger_incident(
        self,
        *,
        incident_id: Optional[str] = None,
        incident_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        return await self.post(
            "/api/environments/incidents/trigger",
            json_body={"incident_id": incident_id, "incident_type": incident_type},
        )

    async def geo_search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        res = await self.get("/api/geo/search", params={"q": query, "limit": limit})
        return res if isinstance(res, list) else []

    async def geo_reverse(self, lat: float, lon: float) -> Dict[str, Any]:
        return await self.get("/api/geo/reverse", params={"lat": lat, "lon": lon})

    async def get_earth_thermal(
        self,
        lat: float,
        lon: float,
        *,
        altitude_m: Optional[float] = None,
        season: Optional[str] = None,
        time_of_day_h: Optional[float] = None,
        live: bool = True,
    ) -> Optional[Dict[str, Any]]:
        params: Dict[str, Any] = {"lat": lat, "lon": lon, "live": str(live).lower()}
        if altitude_m is not None:
            params["elevation_m"] = altitude_m
        if season is not None:
            day = {"spring": 105, "summer": 197, "autumn": 288, "winter": 15}.get(season)
            if day is None:
                raise ValueError("Choose spring, summer, autumn, or winter.")
            params["day_of_year"] = (day + 181) % 365 + 1 if lat < 0 else day
        if time_of_day_h is not None:
            params["local_solar_hour"] = time_of_day_h
        for path in ("/api/world/earth-thermal", "/api/physics/earth-thermal"):
            res = await self.request_optional("GET", path, params=params)
            if isinstance(res, dict):
                return res
        return None

    # ------------------------------------------------------------------
    # RL Models, Hardware Realism & Compute Budget
    # ------------------------------------------------------------------

    async def list_rl_models(self) -> Dict[str, Any]:
        res = await self.request_optional("GET", "/api/rl/models")
        if isinstance(res, dict) and isinstance(res.get("models"), list):
            return res
        return await self.get("/api/models/catalog")

    async def select_model(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return await self.post("/api/models/select", json_body=payload)

    async def validate_rl_config(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        res = await self.request_optional("POST", "/api/rl/validate-config", json_body=payload)
        return res if isinstance(res, dict) else None

    async def get_compute_budget(self) -> Optional[Dict[str, Any]]:
        res = await self.request_optional("GET", "/api/rl/compute-budget")
        return res if isinstance(res, dict) else None

    # ------------------------------------------------------------------
    # Tailored Reward Profiles & RL Training Lifecycle
    # ------------------------------------------------------------------

    async def list_reward_profiles(self) -> Optional[Dict[str, Any]]:
        res = await self.request_optional("GET", "/api/rl/reward-profiles")
        if isinstance(res, list):
            return {"profiles": res}
        return res if isinstance(res, dict) else None

    async def get_reward_profile(self, case_id: str) -> Optional[Dict[str, Any]]:
        res = await self.request_optional("GET", f"/api/rl/reward-profiles/{case_id}")
        return res if isinstance(res, dict) else None

    async def preview_reward(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        res = await self.request_optional("POST", "/api/rl/reward-preview", json_body=payload)
        return res if isinstance(res, dict) else None

    async def get_rl_config(self) -> Dict[str, Any]:
        return await self.get("/api/rl/config")

    async def update_rl_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        return await self.put("/api/rl/config", json_body=cfg)

    async def start_rl(self, override_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return await self.post("/api/rl/start", json_body=override_cfg)

    async def train_headless(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return await self.post("/api/rl/train-headless", json_body=payload)

    async def stop_rl(self) -> Dict[str, Any]:
        return await self.post("/api/rl/stop")

    async def pause_rl(self) -> Dict[str, Any]:
        return await self.post("/api/rl/pause")

    async def resume_rl(self) -> Dict[str, Any]:
        return await self.post("/api/rl/resume")

    async def preview_sim(self) -> Dict[str, Any]:
        return await self.post("/api/rl/sim/preview")

    async def new_simulation(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return await self.post("/api/rl/new-simulation", json_body=payload or {})

    async def get_rl_status(self) -> Dict[str, Any]:
        return await self.get("/api/rl/status")

    async def get_rl_job(self, job_id: str) -> Dict[str, Any]:
        return await self.get(f"/api/rl/jobs/{job_id}")

    async def get_control_status(self) -> Dict[str, Any]:
        return await self.get("/api/rl/control-status")

    async def control_nudge(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return await self.post("/api/rl/control-nudge", json_body=payload)

    # ------------------------------------------------------------------
    # Remote SSH Compute
    # ------------------------------------------------------------------

    async def ssh_status(self) -> Dict[str, Any]:
        return await self.get("/api/ssh/status")

    async def ssh_test(self, ssh_cfg: Dict[str, Any]) -> Dict[str, Any]:
        return await self.post("/api/ssh/test", json_body=ssh_cfg, timeout_s=30.0)

    async def ssh_connect(self, ssh_cfg: Dict[str, Any]) -> Dict[str, Any]:
        return await self.post("/api/ssh/connect", json_body=ssh_cfg, timeout_s=30.0)

    async def ssh_disconnect(self) -> Dict[str, Any]:
        return await self.post("/api/ssh/disconnect", timeout_s=30.0)

    async def ssh_sync_and_run(
        self,
        ssh_cfg: Dict[str, Any],
        rl_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"ssh": ssh_cfg}
        if rl_config is not None:
            payload["rl_config"] = rl_config
        return await self.post("/api/ssh/sync-and-run", json_body=payload, timeout_s=60.0)

    async def ssh_stop(self) -> Dict[str, Any]:
        return await self.post("/api/ssh/stop")

    async def ssh_pull(self) -> Dict[str, Any]:
        return await self.post("/api/ssh/import-data", timeout_s=60.0)

    # ------------------------------------------------------------------
    # Datasets & Lucia Copilot
    # ------------------------------------------------------------------

    async def get_dataset_summary(self) -> Dict[str, Any]:
        return await self.get("/api/dataset/summary")

    async def export_dataset(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        return await self.post("/api/dataset/export", json_body=cfg, timeout_s=60.0)

    async def lucia_status(self) -> Dict[str, Any]:
        return await self.get("/api/lucia/status")

    async def lucia_chat(
        self,
        message: str,
        *,
        session_id: str = "mcp-default",
        mode: str = "auto",
        effort: str = "high",
        attachments: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        return await self.stream_sse_events(
            "POST",
            "/api/lucia/chat",
            json_body={
                "session_id": session_id,
                "message": message,
                "mode": mode,
                "effort": effort,
                "attachments": attachments or [],
            },
            timeout_s=120.0,
        )

    # ------------------------------------------------------------------
    # Live Telemetry & Simulation Step Helpers
    # ------------------------------------------------------------------

    async def _fetch_ws_sim_snapshot(self, timeout_s: float = 2.5) -> Optional[Dict[str, Any]]:
        """Read a single initial SimFrame snapshot from /ws/sim on a live HTTP backend."""
        if self.is_embedded:
            return None
        try:
            import websockets
        except ImportError:
            return None

        parsed = urlparse(self.base_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        ws_url = f"{ws_scheme}://{parsed.netloc}/ws/sim"
        headers = {"X-DroneLab-Token": self.api_token} if self.api_token else None

        try:
            connect_kwargs: Dict[str, Any] = {"open_timeout": timeout_s, "close_timeout": 1.0}
            if headers:
                connect_kwargs["additional_headers"] = headers
            async with websockets.connect(ws_url, **connect_kwargs) as ws:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout_s)
                data = json.loads(raw)
                return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.debug("One-shot /ws/sim telemetry snapshot unavailable: %s", exc)
            return None

    async def get_telemetry_frame(self) -> Dict[str, Any]:
        """Retrieve a live SimFrame via dedicated REST endpoint, embedded engine, or /ws/sim."""
        for path in ("/api/sim/telemetry", "/api/physics/telemetry"):
            res = await self.request_optional("GET", path)
            if isinstance(res, dict) and ("state" in res or "position" in res or "pose" in res):
                return res

        app = self.embedded_app
        if app is not None and hasattr(app, "state") and hasattr(app.state, "physics_engine"):
            eng = app.state.physics_engine
            mgr = getattr(app.state, "rl_manager", None)
            st = mgr.get_status() if mgr is not None and hasattr(mgr, "get_status") else {}
            frame = eng.get_frame(
                mode=str(st.get("mode", "preview")),
                control_source="ai_policy" if st.get("mode") == "training" else "idle",
                step=int(st.get("step", 0)),
                episode=int(st.get("episode", 0)),
                episode_step=int(st.get("episode_step", 0)),
                reward=float(st.get("reward", 0.0)),
                episode_reward=float(st.get("episode_reward", 0.0)),
                total_transitions=int(st.get("total_transitions", 0)),
                human_transitions=int(st.get("human_transitions", 0)),
                policy_loss=float(st.get("policy_loss", 0.0)),
                value_loss=float(st.get("value_loss", 0.0)),
                bc_loss=float(st.get("bc_loss", 0.0)),
                fps=float(st.get("fps", 30.0)),
            )
            return frame

        ws_frame = await self._fetch_ws_sim_snapshot()
        if ws_frame is not None:
            return ws_frame

        # Fallback: assemble best-effort snapshot from REST status endpoints
        rl_status = await self.get_rl_status()
        robot = await self.get_active_robot()
        env = await self.get_active_environment()
        batt = robot.get("battery") or {}
        spawn = env.get("spawn_position") or [0.0, 0.0, 2.5]
        return {
            "type": "sim_frame",
            "mode": rl_status.get("mode", "stopped"),
            "step": rl_status.get("step", 0),
            "episode": rl_status.get("episode", 0),
            "episode_step": rl_status.get("episode_step", 0),
            "reward": rl_status.get("reward", 0.0),
            "episode_reward": rl_status.get("episode_reward", 0.0),
            "fps": rl_status.get("fps", 0.0),
            "state": {
                "t": 0.0,
                "position": spawn,
                "velocity": [0.0, 0.0, 0.0],
                "quaternion": [1.0, 0.0, 0.0, 0.0],
                "angular_velocity": [0.0, 0.0, 0.0],
                "battery_soc": 1.0,
                "battery_voltage_v": float(batt.get("max_voltage_v", 16.8)),
                "power_w": float(batt.get("avionics_power_w", 8.0)) + float(batt.get("compute_power_w", 10.0)),
                "wind_mps": (env.get("physics") or {}).get("wind_mps", [0.0, 0.0, 0.0]),
                "crashed": False,
                "crash_reason": "",
            },
            "source": "rest_composite_fallback",
        }

    async def step_simulation(
        self,
        *,
        steps: int = 1,
        manual_override: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Advance a stopped or paused simulator by a fixed number of steps."""
        return await self.post(
            "/api/sim/step",
            json_body={"steps": steps, "manual_override": manual_override},
        )
