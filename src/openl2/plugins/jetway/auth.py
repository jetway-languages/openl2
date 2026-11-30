from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlencode, urlparse

import httpx


OAUTH_CLIENT_ID = "jetway-openl2-cli"
OAUTH_SCOPE = "profile course:write course:publish"
CALLBACK_PATH = "/oauth/callback"
TOKEN_FILE = Path(os.environ.get("OPENL2_JETWAY_AUTH_FILE", "~/.openl2/jetway_auth.json")).expanduser()

ProgressCallback = Callable[[str], None]


def normalize_api_base_url(api_base_url: str) -> str:
    return api_base_url.rstrip("/")


def _api_path(api_base_url: str, path: str) -> str:
    return f"{api_base_url.rstrip('/')}/api/{path.lstrip('/')}"


def login(
    api_base_url: str,
    *,
    open_browser: bool = True,
    progress: ProgressCallback | None = None,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    api_base_url = normalize_api_base_url(api_base_url)
    verifier = secrets.token_urlsafe(64)
    challenge = _pkce_challenge(verifier)
    state = secrets.token_urlsafe(24)

    server = _CallbackServer(("127.0.0.1", 0), _OAuthCallbackHandler)
    redirect_uri = f"http://127.0.0.1:{server.server_port}{CALLBACK_PATH}"
    authorize_url = _authorization_url(
        api_base_url,
        redirect_uri=redirect_uri,
        state=state,
        code_challenge=challenge,
    )

    _emit(progress, "Opening Jetway login in your browser.")
    if not open_browser or not webbrowser.open(authorize_url):
        _emit(progress, f"Open this URL to continue: {authorize_url}")

    callback = _wait_for_callback(server, timeout_seconds=timeout_seconds)
    if callback.get("error"):
        raise ValueError(f"Jetway OAuth failed: {callback['error']}")
    if callback.get("state") != state:
        raise ValueError("Jetway OAuth failed: callback state did not match.")
    code = callback.get("code")
    if not code:
        raise ValueError("Jetway OAuth failed: no authorization code was returned.")

    token = _exchange_authorization_code(
        api_base_url,
        code=str(code),
        redirect_uri=redirect_uri,
        code_verifier=verifier,
    )
    saved = _save_token(api_base_url, token)
    _emit(progress, f"Saved Jetway OAuth login for {api_base_url}.")
    return saved


def get_access_token(api_base_url: str, *, progress: ProgressCallback | None = None) -> str | None:
    api_base_url = normalize_api_base_url(api_base_url)
    token = _load_token(api_base_url)
    if token is None:
        return None

    access_token = token.get("access_token")
    expires_at = token.get("expires_at")
    if isinstance(access_token, str) and isinstance(expires_at, (int, float)) and expires_at > time.time():
        return access_token

    refresh_token = token.get("refresh_token")
    if not isinstance(refresh_token, str):
        return None

    try:
        refreshed = _refresh_access_token(api_base_url, refresh_token=refresh_token)
    except ValueError as error:
        _emit(progress, f"Jetway OAuth refresh failed: {error}")
        return None

    saved = _save_token(api_base_url, refreshed)
    return str(saved["access_token"])


def logout(api_base_url: str) -> bool:
    api_base_url = normalize_api_base_url(api_base_url)
    store = _read_store()
    if api_base_url not in store:
        return False
    del store[api_base_url]
    _write_store(store)
    return True


def _authorization_url(
    api_base_url: str,
    *,
    redirect_uri: str,
    state: str,
    code_challenge: str,
) -> str:
    params = {
        "response_type": "code",
        "client_id": OAUTH_CLIENT_ID,
        "redirect_uri": redirect_uri,
        "scope": OAUTH_SCOPE,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "state": state,
    }
    return f"{_api_path(api_base_url, 'oauth/authorize')}?{urlencode(params)}"


def _exchange_authorization_code(
    api_base_url: str,
    *,
    code: str,
    redirect_uri: str,
    code_verifier: str,
) -> dict[str, Any]:
    payload = {
        "grant_type": "authorization_code",
        "client_id": OAUTH_CLIENT_ID,
        "code": code,
        "redirect_uri": redirect_uri,
        "code_verifier": code_verifier,
    }
    with httpx.Client(timeout=30.0) as client:
        response = client.post(_api_path(api_base_url, "oauth/token"), data=payload)
    _raise_for_status(response, action="Jetway OAuth token exchange")
    return response.json()


def _refresh_access_token(api_base_url: str, *, refresh_token: str) -> dict[str, Any]:
    payload = {
        "grant_type": "refresh_token",
        "client_id": OAUTH_CLIENT_ID,
        "refresh_token": refresh_token,
    }
    with httpx.Client(timeout=30.0) as client:
        response = client.post(_api_path(api_base_url, "oauth/token"), data=payload)
    _raise_for_status(response, action="Jetway OAuth token refresh")
    return response.json()


def _wait_for_callback(server: _CallbackServer, *, timeout_seconds: int) -> dict[str, str]:
    server.timeout = 1
    deadline = time.time() + timeout_seconds
    try:
        while time.time() < deadline and not server.callback:
            server.handle_request()
    finally:
        server.server_close()

    if not server.callback:
        raise ValueError("Jetway OAuth timed out waiting for browser login.")
    return server.callback


class _CallbackServer(HTTPServer):
    callback: dict[str, str] | None = None


class _OAuthCallbackHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != CALLBACK_PATH:
            self.send_response(404)
            self.end_headers()
            return

        query = parse_qs(parsed.query)
        self.server.callback = {key: values[0] for key, values in query.items() if values}  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"<html><body><h1>Jetway login complete</h1><p>You can close this window and return to OpenL2.</p></body></html>")

    def log_message(self, _format: str, *_args: Any) -> None:
        return


def _save_token(api_base_url: str, token: dict[str, Any]) -> dict[str, Any]:
    expires_in = token.get("expires_in")
    if not isinstance(expires_in, (int, float)):
        expires_in = 900
    saved = {
        "client_id": OAUTH_CLIENT_ID,
        "access_token": token["access_token"],
        "refresh_token": token.get("refresh_token"),
        "token_type": token.get("token_type", "Bearer"),
        "scope": token.get("scope", OAUTH_SCOPE),
        "expires_at": time.time() + max(0, float(expires_in) - 30),
    }
    store = _read_store()
    store[api_base_url] = saved
    _write_store(store)
    return saved


def _load_token(api_base_url: str) -> dict[str, Any] | None:
    token = _read_store().get(api_base_url)
    return token if isinstance(token, dict) else None


def _read_store() -> dict[str, Any]:
    if not TOKEN_FILE.is_file():
        return {}
    try:
        payload = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_store(store: dict[str, Any]) -> None:
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_text(json.dumps(store, indent=2, sort_keys=True), encoding="utf-8")
    try:
        TOKEN_FILE.chmod(0o600)
    except OSError:
        pass


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _raise_for_status(response: httpx.Response, *, action: str) -> None:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        detail = _response_error_detail(response)
        message = f"{action} failed: HTTP {response.status_code} {response.reason_phrase}"
        if detail:
            message = f"{message}: {detail}"
        raise ValueError(message) from error


def _response_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, dict):
            description = detail.get("error_description") or detail.get("error")
            if description:
                return str(description)
        if detail:
            return str(detail)
    text = response.text.strip()
    return text[:500]


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress:
        progress(message)
