"""Keeps other websites and local pages away from the desktop app's private server.

Without this, any page open in a browser could call the API on 127.0.0.1, including
endpoints that change where a saved API key is sent.
"""

from __future__ import annotations

import hmac
from http.cookies import SimpleCookie
from typing import Any, Awaitable, Callable, Dict, Set

TOKEN_COOKIE = "dronelab_token"
TOKEN_HEADER = b"x-dronelab-token"
DESKTOP_UPDATE_PATH = "/api/rl/prepare-desktop-update"
_PROTECTED_PREFIXES = ("/api", "/ws", "/docs", "/openapi.json", "/redoc")

Scope = Dict[str, Any]
Receive = Callable[[], Awaitable[Dict[str, Any]]]
Send = Callable[[Dict[str, Any]], Awaitable[None]]


class LocalAppGuard:
    def __init__(self, app: Any, *, token: str, port: int) -> None:
        self.app = app
        self.token = token
        self.hosts: Set[str] = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self.origins: Set[str] = {f"http://{h}" for h in self.hosts}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers") or []}
        host = headers.get(b"host", b"").decode("latin-1")
        origin = headers.get(b"origin", b"").decode("latin-1")
        # Host check defeats DNS rebinding; Origin check defeats cross-site requests.
        if host not in self.hosts or (origin and origin not in self.origins):
            await self._reject(scope, send, 403)
            return
        path = scope.get("path", "")
        if path.startswith(_PROTECTED_PREFIXES) and not self._authorized(headers):
            await self._reject(scope, send, 401)
            return
        state = getattr(scope.get("app"), "state", None)
        mutating = (scope["type"] == "http" and path.startswith("/api/") and path != DESKTOP_UPDATE_PATH
                    and scope.get("method") not in {"GET", "HEAD", "OPTIONS"})
        if not mutating or state is None:
            await self.app(scope, receive, send)
            return
        if getattr(state, "desktop_update_preparing", False):
            await self._reject(scope, send, 409)
            return
        state.desktop_active_mutations = getattr(state, "desktop_active_mutations", 0) + 1
        try:
            await self.app(scope, receive, send)
        finally:
            state.desktop_active_mutations -= 1

    def _authorized(self, headers: Dict[bytes, bytes]) -> bool:
        supplied = headers.get(TOKEN_HEADER, b"").decode("latin-1")
        if not supplied:
            cookie = SimpleCookie()
            try:
                cookie.load(headers.get(b"cookie", b"").decode("latin-1"))
            except Exception:
                return False
            morsel = cookie.get(TOKEN_COOKIE)
            supplied = morsel.value if morsel else ""
        return hmac.compare_digest(supplied.encode("utf-8", "replace"), self.token.encode("utf-8"))

    async def _reject(self, scope: Scope, send: Send, status: int) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = b'{"detail":"Not allowed"}'
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
