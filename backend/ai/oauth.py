"""OAuth 2.0 + PKCE (S256) loopback authentication manager for OpenAI Codex & Google Gemini."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from backend.config import AUTH_DIR

OPENAI_OAUTH_FILE = AUTH_DIR / "openai_oauth.json"
GOOGLE_OAUTH_FILE = AUTH_DIR / "google_oauth.json"

# Public desktop OAuth client defaults (override via env vars when registering custom apps)
OPENAI_CLIENT_ID = os.getenv("DRONELAB_OPENAI_OAUTH_CLIENT_ID", "app_EMoamEEZ73f0CkXaXp7hrann")
OPENAI_AUTHORIZE_URL = "https://auth.openai.com/oauth/authorize"
OPENAI_TOKEN_URL = "https://auth.openai.com/oauth/token"
OPENAI_CALLBACK_PORT = int(os.getenv("DRONELAB_OPENAI_OAUTH_PORT", "1455"))
OPENAI_CALLBACK_PATH = "/auth/callback"
OPENAI_SCOPES = "openid profile email offline_access"

GOOGLE_CLIENT_ID = os.getenv(
    "DRONELAB_GOOGLE_OAUTH_CLIENT_ID",
    "681255809395-oo8ft2oprdrnp9e3aqf6av3hmdib135j.apps.googleusercontent.com",
)
GOOGLE_CLIENT_SECRET = os.getenv("DRONELAB_GOOGLE_OAUTH_CLIENT_SECRET", "")
GOOGLE_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_CALLBACK_PORT = int(os.getenv("DRONELAB_GOOGLE_OAUTH_PORT", "8085"))
GOOGLE_CALLBACK_PATH = "/oauth2callback"
GOOGLE_SCOPES = "openid email profile https://www.googleapis.com/auth/cloud-platform"


def generate_pkce_pair() -> Tuple[str, str]:
    """Generate RFC 7636 PKCE (code_verifier, S256 code_challenge)."""
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _save_secure(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _extract_jwt_email(token: str) -> Optional[str]:
    if not token or token.count(".") < 2:
        return None
    try:
        part = token.split(".")[1]
        padded = part + "=" * (-len(part) % 4)
        claims = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        return claims.get("email") or claims.get("https://api.openai.com/profile", {}).get("email")
    except Exception:
        return None


def _parse_code_and_state(callback_url: Optional[str], code: Optional[str]) -> Tuple[str, str]:
    parsed_code = (code or "").strip()
    parsed_state = ""
    if callback_url:
        u = urlparse(callback_url.strip())
        qs = parse_qs(u.query)
        if qs.get("code"):
            parsed_code = qs["code"][0]
        if qs.get("state"):
            parsed_state = qs["state"][0]
        if not parsed_code and "code=" in callback_url:
            for seg in callback_url.split("?")[-1].split("&"):
                if seg.startswith("code="):
                    parsed_code = seg.split("=", 1)[1]
    return parsed_code, parsed_state


class _LoopbackCallbackServer:
    """One-shot loopback HTTP server capturing OAuth callback code/state."""

    def __init__(self, port: int, path: str) -> None:
        self.port = port
        self.path = path
        self.captured: Dict[str, str] = {}
        self.event = threading.Event()
        self.server: Optional[HTTPServer] = None
        self.thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                u = urlparse(self.path)
                if u.path != parent.path:
                    self.send_response(404)
                    self.end_headers()
                    return
                qs = parse_qs(u.query)
                if qs.get("code"):
                    parent.captured["code"] = qs["code"][0]
                if qs.get("state"):
                    parent.captured["state"] = qs["state"][0]
                if qs.get("error"):
                    parent.captured["error"] = qs["error"][0]
                parent.event.set()
                body = (
                    "<html><body style='background:#000;color:#f5f5f7;font-family:system-ui;padding:40px;'>"
                    "<h2>DroneLab OAuth Connected</h2>"
                    "<p>You may close this tab and return to DroneLab.</p>"
                    "</body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        try:
            self.server = HTTPServer(("127.0.0.1", self.port), Handler)
            self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.thread.start()
            return True
        except OSError:
            return False

    def stop(self) -> None:
        if self.server:
            try:
                self.server.shutdown()
                self.server.server_close()
            except Exception:
                pass
            self.server = None


class OAuthManager:
    """Manages PKCE login sessions, local explicit token import, refresh, and disconnect."""

    def __init__(self, auth_dir: Optional[Path] = None) -> None:
        self.auth_dir = auth_dir or AUTH_DIR
        self.openai_file = self.auth_dir / "openai_oauth.json"
        self.google_file = self.auth_dir / "google_oauth.json"
        self._pending: Dict[str, Dict[str, Any]] = {}
        self._servers: Dict[str, _LoopbackCallbackServer] = {}

    def _file_for(self, provider: str) -> Path:
        if provider == "openai_codex":
            return self.openai_file
        if provider == "google_gemini":
            return self.google_file
        raise ValueError(f"Unsupported OAuth provider: {provider}")

    def _stop_server(self, provider: str) -> None:
        srv = self._servers.pop(provider, None)
        if srv:
            srv.stop()

    def start_flow(self, provider: str) -> Dict[str, Any]:
        if provider not in ("openai_codex", "google_gemini"):
            return {"error": f"Unsupported OAuth provider: {provider}"}

        self._stop_server(provider)
        verifier, challenge = generate_pkce_pair()
        state = secrets.token_urlsafe(24)

        if provider == "openai_codex":
            port, cb_path = OPENAI_CALLBACK_PORT, OPENAI_CALLBACK_PATH
            redirect_uri = f"http://127.0.0.1:{port}{cb_path}"
            params = {
                "response_type": "code",
                "client_id": OPENAI_CLIENT_ID,
                "redirect_uri": redirect_uri,
                "scope": OPENAI_SCOPES,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": state,
                "codex_cli_simplified_flow": "true",
            }
            authorize_url = f"{OPENAI_AUTHORIZE_URL}?{urlencode(params)}"
            instructions = (
                "Complete sign-in in your browser. If the loopback listener on port 1455 cannot bind, "
                "copy the full redirected callback URL or authorization code and paste it below. "
                "You can also explicitly import ~/.codex/auth.json."
            )
        else:
            port, cb_path = GOOGLE_CALLBACK_PORT, GOOGLE_CALLBACK_PATH
            redirect_uri = f"http://127.0.0.1:{port}{cb_path}"
            params = {
                "response_type": "code",
                "client_id": GOOGLE_CLIENT_ID,
                "redirect_uri": redirect_uri,
                "scope": GOOGLE_SCOPES,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": state,
                "access_type": "offline",
                "prompt": "consent",
            }
            authorize_url = f"{GOOGLE_AUTHORIZE_URL}?{urlencode(params)}"
            instructions = (
                "Complete Google sign-in in your browser. If port 8085 is unavailable, "
                "paste the redirected callback URL/code below. "
                "You can also explicitly import ~/.gemini/oauth_creds.json."
            )

        srv = _LoopbackCallbackServer(port, cb_path)
        loopback_active = srv.start()
        if loopback_active:
            self._servers[provider] = srv

        self._pending[provider] = {
            "verifier": verifier,
            "challenge": challenge,
            "state": state,
            "redirect_uri": redirect_uri,
            "created_at": time.time(),
        }

        return {
            "provider": provider,
            "authorize_url": authorize_url,
            "auth_url": authorize_url,
            "state": state,
            "code_challenge_method": "S256",
            "redirect_uri": redirect_uri,
            "loopback_active": loopback_active,
            "instructions": instructions,
        }

    def _import_local_credentials(self, provider: str) -> Dict[str, Any]:
        if provider == "openai_codex":
            src = Path.home() / ".codex" / "auth.json"
            if not src.exists():
                return {"ok": False, "error": "Local ~/.codex/auth.json not found."}
            raw = _load_json(src)
            tokens = raw.get("tokens", {}) if isinstance(raw.get("tokens"), dict) else raw
            access = str(tokens.get("access_token") or raw.get("OPENAI_API_KEY") or "").strip()
            refresh = str(tokens.get("refresh_token") or "").strip()
            id_token = str(tokens.get("id_token") or "").strip()
            if not access:
                return {"ok": False, "error": "No valid access token found in ~/.codex/auth.json."}
            email = _extract_jwt_email(id_token or access)
            record = {
                "provider": provider,
                "access_token": access,
                "refresh_token": refresh,
                "id_token": id_token,
                "email": email,
                "account_label": email or "Codex Local Import",
                "expires_at": raw.get("expires_at") or (time.time() + 3600 * 6),
                "source": "imported_codex_cli",
            }
            _save_secure(self._file_for(provider), record)
            return {"ok": True, "connected": True, "email": email, "message": "Imported ~/.codex/auth.json (0600 stored)."}

        if provider == "google_gemini":
            src = Path.home() / ".gemini" / "oauth_creds.json"
            if not src.exists():
                return {"ok": False, "error": "Local ~/.gemini/oauth_creds.json not found."}
            raw = _load_json(src)
            access = str(raw.get("access_token") or "").strip()
            refresh = str(raw.get("refresh_token") or "").strip()
            id_token = str(raw.get("id_token") or "").strip()
            if not access and not refresh:
                return {"ok": False, "error": "No valid OAuth tokens found in ~/.gemini/oauth_creds.json."}
            email = _extract_jwt_email(id_token or access)
            expiry = raw.get("expiry_date")
            if isinstance(expiry, (int, float)) and expiry > 1e11:
                expiry = expiry / 1000.0
            record = {
                "provider": provider,
                "access_token": access,
                "refresh_token": refresh,
                "id_token": id_token,
                "email": email,
                "account_label": email or "Gemini CLI Local Import",
                "expires_at": expiry or (time.time() + 3600),
                "source": "imported_gemini_cli",
            }
            _save_secure(self._file_for(provider), record)
            return {"ok": True, "connected": True, "email": email, "message": "Imported ~/.gemini/oauth_creds.json (0600 stored)."}

        return {"ok": False, "error": f"Unsupported provider: {provider}"}

    async def complete_flow(
        self,
        provider: str,
        *,
        callback_url: Optional[str] = None,
        code: Optional[str] = None,
        import_local: bool = False,
    ) -> Dict[str, Any]:
        if provider not in ("openai_codex", "google_gemini"):
            return {"ok": False, "error": f"Unsupported OAuth provider: {provider}"}

        if import_local:
            self._stop_server(provider)
            return self._import_local_credentials(provider)

        # Pull captured loopback callback if available
        srv = self._servers.get(provider)
        parsed_code, parsed_state = _parse_code_and_state(callback_url, code)
        if not parsed_code and srv and srv.captured.get("code"):
            parsed_code = srv.captured["code"]
            parsed_state = srv.captured.get("state", "")
        if not parsed_code:
            return {"ok": False, "error": "Authorization code not received yet. Paste callback URL/code or import local CLI auth."}

        pending = self._pending.get(provider)
        if not pending:
            return {"ok": False, "error": "No active PKCE flow. Click Start Sign-In first."}
        if parsed_state and parsed_state != pending["state"]:
            return {"ok": False, "error": "OAuth state mismatch; please restart the sign-in flow."}

        token_url = OPENAI_TOKEN_URL if provider == "openai_codex" else GOOGLE_TOKEN_URL
        form: Dict[str, str] = {
            "grant_type": "authorization_code",
            "code": parsed_code,
            "redirect_uri": pending["redirect_uri"],
            "code_verifier": pending["verifier"],
            "client_id": OPENAI_CLIENT_ID if provider == "openai_codex" else GOOGLE_CLIENT_ID,
        }
        if provider == "google_gemini" and GOOGLE_CLIENT_SECRET:
            form["client_secret"] = GOOGLE_CLIENT_SECRET

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    token_url,
                    data=form,
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                resp.raise_for_status()
                tok = resp.json()
        except Exception as exc:
            return {"ok": False, "error": f"Token exchange failed: {str(exc)[:220]}"}
        finally:
            self._stop_server(provider)
            self._pending.pop(provider, None)

        access = str(tok.get("access_token") or "")
        refresh = str(tok.get("refresh_token") or "")
        id_token = str(tok.get("id_token") or "")
        if not access:
            return {"ok": False, "error": "Token response did not contain access_token."}

        expires_in = float(tok.get("expires_in", 3600))
        email = _extract_jwt_email(id_token or access)
        record = {
            "provider": provider,
            "access_token": access,
            "refresh_token": refresh,
            "id_token": id_token,
            "email": email,
            "account_label": email or provider,
            "expires_at": time.time() + expires_in,
            "source": "oauth_pkce",
        }
        _save_secure(self._file_for(provider), record)
        return {"ok": True, "connected": True, "email": email, "message": "OAuth PKCE session connected."}

    async def get_access_token(self, provider: str) -> Optional[str]:
        """Return a valid Bearer access token server-side ONLY, refreshing when near expiry."""
        try:
            path = self._file_for(provider)
        except ValueError:
            return None
        record = _load_json(path)
        access = str(record.get("access_token") or "")
        refresh = str(record.get("refresh_token") or "")
        expires_at = float(record.get("expires_at") or 0.0)
        if access and (expires_at == 0.0 or expires_at > time.time() + 60.0):
            return access
        if not refresh:
            return access or None

        token_url = OPENAI_TOKEN_URL if provider == "openai_codex" else GOOGLE_TOKEN_URL
        form = {
            "grant_type": "refresh_token",
            "refresh_token": refresh,
            "client_id": OPENAI_CLIENT_ID if provider == "openai_codex" else GOOGLE_CLIENT_ID,
        }
        if provider == "google_gemini" and GOOGLE_CLIENT_SECRET:
            form["client_secret"] = GOOGLE_CLIENT_SECRET
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(token_url, data=form)
                resp.raise_for_status()
                tok = resp.json()
            new_access = str(tok.get("access_token") or "")
            if new_access:
                record["access_token"] = new_access
                if tok.get("refresh_token"):
                    record["refresh_token"] = str(tok["refresh_token"])
                record["expires_at"] = time.time() + float(tok.get("expires_in", 3600))
                _save_secure(path, record)
                return new_access
        except Exception:
            pass
        return access or None

    def disconnect(self, provider: str) -> Dict[str, Any]:
        self._stop_server(provider)
        self._pending.pop(provider, None)
        path = self._file_for(provider)
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass
        return {"ok": True, "connected": False, "provider": provider}

    def get_public_status(self) -> Dict[str, Dict[str, Any]]:
        """Return safe status dicts — NEVER returning tokens."""
        out: Dict[str, Dict[str, Any]] = {}
        for provider in ("openai_codex", "google_gemini"):
            rec = _load_json(self._file_for(provider))
            has_tok = bool(rec.get("access_token") or rec.get("refresh_token"))
            out[provider] = {
                "connected": has_tok,
                "email": rec.get("email"),
                "account_label": rec.get("account_label"),
                "expires_at": rec.get("expires_at"),
                "source": rec.get("source") if has_tok else None,
            }
        return out


_oauth_singleton: Optional[OAuthManager] = None


def get_oauth_manager() -> OAuthManager:
    global _oauth_singleton
    if _oauth_singleton is None:
        _oauth_singleton = OAuthManager()
    return _oauth_singleton
