"""OAuth 2.0 + PKCE (S256) loopback authentication manager for OpenAI Codex & Google Gemini."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from backend.config import AUTH_DIR

OPENAI_OAUTH_FILE = AUTH_DIR / "openai_oauth.json"
GOOGLE_OAUTH_FILE = AUTH_DIR / "google_oauth.json"
OAUTH_CLIENTS_FILE = AUTH_DIR / "oauth_clients.json"

# Public desktop OAuth client defaults (override via env vars or oauth_clients.json; never hardcode secrets)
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


def _extract_jwt_claims(token: str) -> Dict[str, Any]:
    if not token or token.count(".") < 2:
        return {}
    try:
        part = token.split(".")[1]
        padded = part + "=" * (-len(part) % 4)
        claims = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        return claims if isinstance(claims, dict) else {}
    except Exception:
        return {}


def _extract_jwt_email(token: str) -> Optional[str]:
    claims = _extract_jwt_claims(token)
    if not claims:
        return None
    profile = claims.get("https://api.openai.com/profile")
    return claims.get("email") or (profile.get("email") if isinstance(profile, dict) else None)


def _extract_jwt_account_id(token: str) -> Optional[str]:
    claims = _extract_jwt_claims(token)
    if not claims:
        return None
    auth_claim = claims.get("https://api.openai.com/auth")
    if isinstance(auth_claim, dict) and auth_claim.get("chatgpt_account_id"):
        return str(auth_claim["chatgpt_account_id"]).strip()
    if claims.get("chatgpt_account_id"):
        return str(claims["chatgpt_account_id"]).strip()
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


def _activate_oauth_provider(provider: str) -> None:
    try:
        from backend.ai.providers import get_provider_store

        get_provider_store().update(mode="oauth", active_provider=provider)
    except Exception:
        pass


def _render_callback_html(ok: bool, provider: str, detail: str) -> bytes:
    label = "OpenAI Codex" if provider == "openai_codex" else "Google Gemini"
    accent = "#30d158" if ok else "#ff453a"
    icon = "&#10003;" if ok else "&#10005;"
    title = f"{html.escape(label)} Connected" if ok else f"{html.escape(label)} Sign-In Failed"
    subtitle = (
        html.escape(detail)
        if detail
        else ("You can close this tab and return to DroneLab." if ok else "Please return to DroneLab and try again.")
    )
    page = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{title}</title>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<style>"
        ":root{color-scheme:dark light;}"
        "body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;"
        "background:#000;color:#f5f5f7;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text',system-ui,sans-serif;"
        "letter-spacing:-0.01em;padding:24px;box-sizing:border-box;}"
        ".card{max-width:420px;width:100%;padding:32px 28px;border-radius:20px;"
        "background:rgba(28,28,30,0.86);border:1px solid rgba(255,255,255,0.12);"
        "box-shadow:0 24px 64px rgba(0,0,0,0.55);text-align:center;backdrop-filter:blur(24px);}"
        f".badge{{width:48px;height:48px;margin:0 auto 18px;border-radius:50%;display:flex;align-items:center;justify-content:center;"
        f"background:rgba(255,255,255,0.06);border:1px solid {accent};color:{accent};font-size:22px;font-weight:600;}}"
        "h1{margin:0 0 10px;font-size:21px;font-weight:600;letter-spacing:-0.02em;}"
        "p{margin:0;font-size:14px;line-height:1.5;color:rgba(245,245,247,0.72);}"
        ".hint{margin-top:20px;font-size:12px;color:rgba(245,245,247,0.45);}"
        "</style></head><body>"
        f"<div class='card'><div class='badge'>{icon}</div><h1>{title}</h1>"
        f"<p>{subtitle}</p>"
        "<p class='hint'>DroneLab &middot; Secure PKCE Loopback</p></div></body></html>"
    )
    return page.encode("utf-8")


class ReusableHTTPServer(HTTPServer):
    allow_reuse_address = True


class _LoopbackCallbackServer:
    """One-shot loopback HTTP server capturing and auto-exchanging OAuth callbacks."""

    def __init__(
        self,
        port: int,
        path: str,
        provider: str,
        on_callback: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
    ) -> None:
        self.port = port
        self.path = path
        self.provider = provider
        self.on_callback = on_callback
        self.captured: Dict[str, str] = {}
        self.event = threading.Event()
        self.server: Optional[ReusableHTTPServer] = None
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
                code = qs["code"][0] if qs.get("code") else ""
                state = qs["state"][0] if qs.get("state") else ""
                err = qs["error_description"][0] if qs.get("error_description") else (qs["error"][0] if qs.get("error") else "")
                if code:
                    parent.captured["code"] = code
                if state:
                    parent.captured["state"] = state
                if err:
                    parent.captured["error"] = err

                ok = False
                detail = ""
                if parent.on_callback is not None:
                    res = parent.on_callback(code, state, err)
                    ok = bool(res.get("ok"))
                    if ok:
                        email = res.get("email")
                        detail = (
                            f"Signed in as {email}. You may close this tab and return to DroneLab."
                            if email
                            else "OAuth session is now active in DroneLab. You may close this tab."
                        )
                    else:
                        detail = str(res.get("error") or "Authorization failed.")
                else:
                    ok = bool(code) and not err
                    detail = err if err else "You may close this tab and return to DroneLab."

                parent.event.set()
                body = _render_callback_html(ok, parent.provider, detail)
                self.send_response(200 if ok else 400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                if parent.on_callback is not None:
                    # Shut down asynchronously so the response flushes without deadlocking handle_request
                    threading.Thread(target=parent.stop, daemon=True).start()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        try:
            self.server = ReusableHTTPServer(("127.0.0.1", self.port), Handler)
            self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.thread.start()
            return True
        except OSError:
            return False

    def stop(self) -> None:
        srv = self.server
        self.server = None
        if srv:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass


class OAuthManager:
    """Manages PKCE login sessions, local explicit token import, refresh, and disconnect."""

    def __init__(self, auth_dir: Optional[Path] = None) -> None:
        self.auth_dir = auth_dir or AUTH_DIR
        self.openai_file = self.auth_dir / "openai_oauth.json"
        self.google_file = self.auth_dir / "google_oauth.json"
        self.clients_file = self.auth_dir / "oauth_clients.json"
        self._pending: Dict[str, Dict[str, Any]] = {}
        self._pending_results: Dict[str, Dict[str, Any]] = {}
        self._last_errors: Dict[str, str] = {}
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

    def get_client_config(self, provider: str = "google_gemini") -> Dict[str, str]:
        """Resolve OAuth client config from oauth_clients.json and env vars server-side ONLY."""
        if provider == "openai_codex":
            return {
                "client_id": os.getenv("DRONELAB_OPENAI_OAUTH_CLIENT_ID", OPENAI_CLIENT_ID).strip(),
                "client_secret": "",
                "project_id": "",
            }
        saved = _load_json(self.clients_file)
        env_id = (os.getenv("DRONELAB_GOOGLE_OAUTH_CLIENT_ID") or "").strip()
        env_secret = (os.getenv("DRONELAB_GOOGLE_OAUTH_CLIENT_SECRET") or "").strip()
        env_proj = (os.getenv("DRONELAB_GOOGLE_OAUTH_PROJECT_ID") or "").strip()
        return {
            "client_id": str(saved.get("google_client_id") or "").strip() or env_id or GOOGLE_CLIENT_ID,
            "client_secret": str(saved.get("google_client_secret") or "").strip() or env_secret,
            "project_id": str(saved.get("google_project_id") or "").strip() or env_proj,
        }

    def has_google_client_secret(self) -> bool:
        return bool(self.get_client_config("google_gemini").get("client_secret"))

    def set_google_client_config(
        self,
        *,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist optional user-provided Google OAuth client settings (0600); never return secrets."""
        current = _load_json(self.clients_file)
        if client_id is not None:
            cleaned = client_id.strip()
            if cleaned:
                current["google_client_id"] = cleaned
            else:
                current.pop("google_client_id", None)
        if client_secret is not None:
            cleaned = client_secret.strip()
            if cleaned == "":
                current.pop("google_client_secret", None)
            elif "***" not in cleaned:
                current["google_client_secret"] = cleaned
        if project_id is not None:
            cleaned = project_id.strip()
            if cleaned:
                current["google_project_id"] = cleaned
            else:
                current.pop("google_project_id", None)
        _save_secure(self.clients_file, current)
        cfg = self.get_client_config("google_gemini")
        return {
            "ok": True,
            "provider": "google_gemini",
            "client_id_configured": bool(cfg["client_id"]),
            "has_client_secret": bool(cfg["client_secret"]),
            "project_id": cfg["project_id"],
        }

    def _persist_token_response(
        self,
        provider: str,
        tok: Dict[str, Any],
        *,
        source: str = "oauth_pkce",
        activate: bool = True,
    ) -> Dict[str, Any]:
        access = str(tok.get("access_token") or "").strip()
        refresh = str(tok.get("refresh_token") or "").strip()
        id_token = str(tok.get("id_token") or "").strip()
        if not access:
            return {"ok": False, "error": "Token response did not contain access_token."}

        expires_in = float(tok.get("expires_in", 3600))
        email = _extract_jwt_email(id_token or access) or _extract_jwt_email(access)
        record: Dict[str, Any] = {
            "provider": provider,
            "access_token": access,
            "refresh_token": refresh,
            "id_token": id_token,
            "email": email,
            "account_label": email or provider,
            "expires_at": time.time() + expires_in,
            "source": source,
        }
        if provider == "openai_codex":
            account_id = _extract_jwt_account_id(access) or _extract_jwt_account_id(id_token)
            if account_id:
                record["account_id"] = account_id
        else:
            cfg = self.get_client_config("google_gemini")
            if cfg.get("project_id"):
                record["project_id"] = cfg["project_id"]
        _save_secure(self._file_for(provider), record)
        if activate:
            _activate_oauth_provider(provider)
        result = {"ok": True, "connected": True, "email": email, "message": "OAuth PKCE session connected."}
        self._pending_results[provider] = result
        self._last_errors.pop(provider, None)
        return result

    def _exchange_code_sync(self, provider: str, code: str, state: str) -> Dict[str, Any]:
        pending = self._pending.get(provider)
        if not pending:
            err = "No active PKCE flow. Click Start Sign-In first."
            self._last_errors[provider] = err
            res = {"ok": False, "error": err}
            self._pending_results[provider] = res
            return res
        if state and state != pending["state"]:
            err = "OAuth state mismatch; please restart the sign-in flow."
            self._last_errors[provider] = err
            res = {"ok": False, "error": err}
            self._pending_results[provider] = res
            return res

        cfg = self.get_client_config(provider)
        token_url = OPENAI_TOKEN_URL if provider == "openai_codex" else GOOGLE_TOKEN_URL
        form: Dict[str, str] = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": pending["redirect_uri"],
            "code_verifier": pending["verifier"],
            "client_id": cfg["client_id"],
        }
        if provider == "google_gemini" and cfg["client_secret"]:
            form["client_secret"] = cfg["client_secret"]

        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(
                    token_url,
                    data=form,
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                resp.raise_for_status()
                tok = resp.json()
        except Exception as exc:
            err = f"Token exchange failed: {str(exc)[:220]}"
            self._last_errors[provider] = err
            res = {"ok": False, "error": err}
            self._pending_results[provider] = res
            self._pending.pop(provider, None)
            self._servers.pop(provider, None)
            return res

        self._pending.pop(provider, None)
        self._servers.pop(provider, None)
        return self._persist_token_response(provider, tok, source="oauth_pkce", activate=True)

    def start_flow(self, provider: str) -> Dict[str, Any]:
        if provider not in ("openai_codex", "google_gemini"):
            return {"error": f"Unsupported OAuth provider: {provider}"}

        self._stop_server(provider)
        self._pending_results.pop(provider, None)
        self._last_errors.pop(provider, None)
        verifier, challenge = generate_pkce_pair()
        state = secrets.token_urlsafe(24)
        cfg = self.get_client_config(provider)

        if provider == "openai_codex":
            port, cb_path = OPENAI_CALLBACK_PORT, OPENAI_CALLBACK_PATH
            redirect_uri = f"http://localhost:{port}{cb_path}"
            params = {
                "response_type": "code",
                "client_id": cfg["client_id"],
                "redirect_uri": redirect_uri,
                "scope": OPENAI_SCOPES,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": state,
                "id_token_add_organizations": "true",
                "originator": "codex_cli_rs",
                "codex_cli_simplified_flow": "true",
            }
            authorize_url = f"{OPENAI_AUTHORIZE_URL}?{urlencode(params)}"
            instructions = (
                f"Complete sign-in in your browser. If the loopback listener on port {port} cannot bind, "
                "copy the full redirected callback URL or authorization code and paste it below. "
                "You can also explicitly import ~/.codex/auth.json."
            )
        else:
            port, cb_path = GOOGLE_CALLBACK_PORT, GOOGLE_CALLBACK_PATH
            redirect_uri = f"http://localhost:{port}{cb_path}"
            params = {
                "response_type": "code",
                "client_id": cfg["client_id"],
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
                f"Complete Google sign-in in your browser. If port {port} is unavailable, "
                "paste the redirected callback URL/code below. "
                "You can also explicitly import ~/.gemini/oauth_creds.json or gcloud ADC."
            )

        def _handle_callback(cb_code: str, cb_state: str, cb_error: str) -> Dict[str, Any]:
            if cb_error:
                err = f"OAuth callback error: {cb_error[:200]}"
                self._last_errors[provider] = err
                res = {"ok": False, "error": err}
                self._pending_results[provider] = res
                self._pending.pop(provider, None)
                self._servers.pop(provider, None)
                return res
            if not cb_code:
                err = "Authorization code missing from callback."
                self._last_errors[provider] = err
                res = {"ok": False, "error": err}
                self._pending_results[provider] = res
                return res
            return self._exchange_code_sync(provider, cb_code, cb_state)

        self._pending[provider] = {
            "verifier": verifier,
            "challenge": challenge,
            "state": state,
            "redirect_uri": redirect_uri,
            "created_at": time.time(),
        }

        srv = _LoopbackCallbackServer(port, cb_path, provider, on_callback=_handle_callback)
        loopback_active = srv.start()
        if loopback_active:
            self._servers[provider] = srv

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

    def _import_local_credentials(self, provider: str, *, activate: bool = True) -> Dict[str, Any]:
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
            email = _extract_jwt_email(id_token or access) or _extract_jwt_email(access)
            account_id = (
                str(tokens.get("account_id") or "").strip()
                or _extract_jwt_account_id(access)
                or _extract_jwt_account_id(id_token)
                or ""
            )
            jwt_exp = _extract_jwt_claims(access).get("exp")
            expires_at = raw.get("expires_at")
            if not expires_at and isinstance(jwt_exp, (int, float)) and jwt_exp > 0:
                expires_at = float(jwt_exp)
            record: Dict[str, Any] = {
                "provider": provider,
                "access_token": access,
                "refresh_token": refresh,
                "id_token": id_token,
                "email": email,
                "account_label": email or account_id or "Codex Local Import",
                "expires_at": expires_at or (time.time() + 3600 * 6),
                "source": "imported_codex_cli",
            }
            if account_id:
                record["account_id"] = account_id
            _save_secure(self._file_for(provider), record)
            if activate:
                _activate_oauth_provider(provider)
            self._last_errors.pop(provider, None)
            return {
                "ok": True,
                "connected": True,
                "email": email,
                "account_id": account_id or None,
                "message": "Imported ~/.codex/auth.json (0600 stored).",
            }

        if provider == "google_gemini":
            candidates = [
                (Path.home() / ".gemini" / "oauth_creds.json", "imported_gemini_cli", "~/.gemini/oauth_creds.json"),
                (
                    Path.home() / ".config" / "gcloud" / "application_default_credentials.json",
                    "imported_gcloud_adc",
                    "~/.config/gcloud/application_default_credentials.json",
                ),
            ]
            chosen: Optional[Tuple[Path, str, str, Dict[str, Any]]] = None
            for path, src_name, display in candidates:
                if not path.exists():
                    continue
                raw = _load_json(path)
                access = str(raw.get("access_token") or "").strip()
                refresh = str(raw.get("refresh_token") or "").strip()
                if access or refresh:
                    chosen = (path, src_name, display, raw)
                    break
            if chosen is None:
                return {
                    "ok": False,
                    "error": "No valid OAuth credentials found in ~/.gemini/oauth_creds.json or ~/.config/gcloud/application_default_credentials.json.",
                }
            _, src_name, display, raw = chosen
            access = str(raw.get("access_token") or "").strip()
            refresh = str(raw.get("refresh_token") or "").strip()
            id_token = str(raw.get("id_token") or "").strip()
            client_id = str(raw.get("client_id") or "").strip()
            client_secret = str(raw.get("client_secret") or "").strip()
            project_id = str(raw.get("project_id") or raw.get("quota_project_id") or "").strip()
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
                "account_label": email or project_id or ("Gemini CLI Local Import" if src_name == "imported_gemini_cli" else "gcloud ADC Import"),
                "expires_at": expiry or (0.0 if not access else time.time() + 3600),
                "source": src_name,
            }
            if client_id:
                record["client_id"] = client_id
            if client_secret:
                record["client_secret"] = client_secret
            if project_id:
                record["project_id"] = project_id
            _save_secure(self._file_for(provider), record)
            if activate:
                _activate_oauth_provider(provider)
            self._last_errors.pop(provider, None)
            return {
                "ok": True,
                "connected": True,
                "email": email,
                "project_id": project_id or None,
                "source": src_name,
                "message": f"Imported {display} (0600 stored).",
            }

        return {"ok": False, "error": f"Unsupported provider: {provider}"}

    async def complete_flow(
        self,
        provider: str,
        *,
        callback_url: Optional[str] = None,
        code: Optional[str] = None,
        import_local: bool = False,
        activate: bool = True,
    ) -> Dict[str, Any]:
        if provider not in ("openai_codex", "google_gemini"):
            return {"ok": False, "error": f"Unsupported OAuth provider: {provider}"}

        if import_local:
            self._stop_server(provider)
            self._pending.pop(provider, None)
            return self._import_local_credentials(provider, activate=activate)

        # Pull captured loopback callback or already auto-exchanged result if available
        srv = self._servers.get(provider)
        parsed_code, parsed_state = _parse_code_and_state(callback_url, code)
        if not parsed_code and provider in self._pending_results:
            prior = self._pending_results.pop(provider)
            if prior.get("ok") and activate:
                _activate_oauth_provider(provider)
            return prior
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

        cfg = self.get_client_config(provider)
        token_url = OPENAI_TOKEN_URL if provider == "openai_codex" else GOOGLE_TOKEN_URL
        form: Dict[str, str] = {
            "grant_type": "authorization_code",
            "code": parsed_code,
            "redirect_uri": pending["redirect_uri"],
            "code_verifier": pending["verifier"],
            "client_id": cfg["client_id"],
        }
        if provider == "google_gemini" and cfg["client_secret"]:
            form["client_secret"] = cfg["client_secret"]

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
            err = f"Token exchange failed: {str(exc)[:220]}"
            self._last_errors[provider] = err
            return {"ok": False, "error": err}
        finally:
            self._stop_server(provider)
            self._pending.pop(provider, None)

        return self._persist_token_response(provider, tok, source="oauth_pkce", activate=activate)

    async def get_access_token(self, provider: str, *, force_refresh: bool = False) -> Optional[str]:
        """Return a valid Bearer access token server-side ONLY, refreshing when near expiry or forced."""
        try:
            path = self._file_for(provider)
        except ValueError:
            return None
        record = _load_json(path)
        access = str(record.get("access_token") or "")
        refresh = str(record.get("refresh_token") or "")
        expires_at = float(record.get("expires_at") or 0.0)
        if not force_refresh and access and (expires_at == 0.0 or expires_at > time.time() + 60.0):
            return access
        if not refresh:
            if force_refresh:
                self._last_errors[provider] = "Sign-in expired and no refresh token is stored. Sign in again."
                return None
            return access or None

        cfg = self.get_client_config(provider)
        token_url = OPENAI_TOKEN_URL if provider == "openai_codex" else GOOGLE_TOKEN_URL
        form = {
            "grant_type": "refresh_token",
            "refresh_token": refresh,
            "client_id": str(record.get("client_id") or cfg["client_id"]).strip(),
        }
        if provider == "google_gemini":
            secret = str(record.get("client_secret") or cfg["client_secret"]).strip()
            if secret:
                form["client_secret"] = secret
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
                if tok.get("id_token"):
                    record["id_token"] = str(tok["id_token"])
                if provider == "openai_codex":
                    account_id = _extract_jwt_account_id(new_access) or _extract_jwt_account_id(str(record.get("id_token") or ""))
                    if account_id:
                        record["account_id"] = account_id
                record["expires_at"] = time.time() + float(tok.get("expires_in", 3600))
                _save_secure(path, record)
                self._last_errors.pop(provider, None)
                return new_access
        except Exception as exc:
            self._last_errors[provider] = f"Token refresh failed ({type(exc).__name__}). Sign in again."
            if force_refresh:
                return None
        return access or None

    def get_oauth_metadata(self, provider: str) -> Dict[str, Any]:
        """Return non-secret OAuth routing metadata server-side (never raw tokens or secrets)."""
        try:
            rec = _load_json(self._file_for(provider))
        except ValueError:
            return {"account_id": None, "project_id": None, "email": None, "source": None}
        account_id = str(rec.get("account_id") or "").strip() or None
        if provider == "openai_codex" and not account_id:
            account_id = _extract_jwt_account_id(str(rec.get("access_token") or "")) or _extract_jwt_account_id(str(rec.get("id_token") or ""))
        project_id = str(rec.get("project_id") or "").strip() or None
        if provider == "google_gemini" and not project_id:
            project_id = self.get_client_config("google_gemini").get("project_id") or None
        return {
            "account_id": account_id,
            "project_id": project_id,
            "email": rec.get("email"),
            "source": rec.get("source"),
        }

    def disconnect(self, provider: str) -> Dict[str, Any]:
        self._stop_server(provider)
        self._pending.pop(provider, None)
        self._pending_results.pop(provider, None)
        self._last_errors.pop(provider, None)
        path = self._file_for(provider)
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass
        return {"ok": True, "connected": False, "provider": provider}

    def get_provider_status(self, provider: str) -> Dict[str, Any]:
        """Return safe per-provider OAuth status — NEVER returning tokens or secrets."""
        from backend.ai.providers import get_provider_store

        rec = _load_json(self._file_for(provider))
        has_tok = bool(rec.get("access_token") or rec.get("refresh_token"))
        store = get_provider_store()
        return {
            "provider": provider,
            "connected": has_tok,
            "pending": provider in self._pending,
            "email": rec.get("email"),
            "account_label": rec.get("account_label"),
            "last_error": self._last_errors.get(provider),
            "active": store.get_mode() == "oauth" and store.get_active_provider() == provider,
            "has_client_secret": self.has_google_client_secret() if provider == "google_gemini" else False,
            "expires_at": rec.get("expires_at") if has_tok else None,
            "source": rec.get("source") if has_tok else None,
        }

    def get_public_status(self) -> Dict[str, Dict[str, Any]]:
        """Return safe status dicts — NEVER returning tokens or secrets."""
        return {
            provider: self.get_provider_status(provider)
            for provider in ("openai_codex", "google_gemini")
        }


_oauth_singleton: Optional[OAuthManager] = None


def get_oauth_manager() -> OAuthManager:
    global _oauth_singleton
    if _oauth_singleton is None:
        _oauth_singleton = OAuthManager()
    return _oauth_singleton
