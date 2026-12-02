"""Client for the deployed Meeting gateway: OAuth client-credentials token cache + exactly four GET routes
(pilot specification section 4). Never calls the video platform directly, never logs tokens or signed URLs.
Auth is the OAuth bearer JWT only: there is no X-Media-Key and no per-recording allowlist (retired by WP3).

    GET /v1/meetings
    GET /v1/recordings
    GET /v1/recordings/{id}/video        (Range ≤ 4 MiB, expects 206)
    GET /v1/recordings/{id}/transcript
"""
import json
import re
import time
from urllib.parse import quote

import requests

from ..core import config
from ..core.errors import GatewayError

MEETINGS_CAP = 2 * config.MIB
INVENTORY_CAP = 2 * config.MIB
TRANSCRIPT_CAP = 1 * config.MIB
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


def app_error_code(response) -> str | None:
    """Application error code of a JSON error body (e.g. MEDIA_RECORDING_UNAVAILABLE). Never the message text."""
    try:
        body = response.json()
    except Exception:   # noqa: BLE001 - empty or non-JSON body
        return None
    if not isinstance(body, dict):
        return None
    code = body.get("code")
    if code is None and isinstance(body.get("error"), dict):
        code = body["error"].get("code")
    if code is None and isinstance(body.get("error"), str):
        code = body["error"]
    return code if isinstance(code, str) and len(code) <= 80 else None


def classify(status: int, retry_after=None, app_code=None) -> GatewayError:
    if status == 401:
        return GatewayError("UNAUTHORIZED", "JWT rejected by the gateway", status)
    if status == 403:
        return GatewayError("FORBIDDEN", "access denied for this client or organization", status)
    if status == 404:
        if app_code == "MEDIA_RECORDING_UNAVAILABLE":
            return GatewayError("MEDIA_UNAVAILABLE", "catalogue entry exists but source detail does not resolve", status)
        return GatewayError("NOT_FOUND", "resource not found", status)
    if status == 429:
        return GatewayError("RATE_LIMITED", "rate limited", status, retry_after)
    if status >= 500:
        return GatewayError("UPSTREAM_ERROR", "gateway/upstream error", status)
    return GatewayError("BAD_RESPONSE", f"unexpected HTTP {status}", status)


def _network_error(exc) -> GatewayError:
    """Timeouts, connection resets and early stream closes are transient: retryable, never a source verdict."""
    return GatewayError("UPSTREAM_ERROR", f"network error ({type(exc).__name__})")


def read_capped(response, cap: int) -> bytes:
    """Read a streamed body in 64 KiB blocks and abort as soon as it exceeds `cap` (checked while streaming)."""
    chunks, size = [], 0
    for block in response.iter_content(chunk_size=64 * 1024):
        if not block:
            continue
        size += len(block)
        if size > cap:
            response.close()
            raise GatewayError("BAD_RESPONSE", f"response above the {cap} byte pilot cap")
        chunks.append(block)
    return b"".join(chunks)


class MediaGatewayClient:
    def __init__(self, env: dict | None = None, session=None, clock=time.monotonic):
        env = env or config.gateway_env()
        self.base = env["MEETING_GATEWAY_URL"].rstrip("/")
        self._token_url = f"https://{env['OAUTH_DOMAIN']}/oauth/token"
        self._audience = env["OAUTH_AUDIENCE"]
        self._client_id = env["OAUTH_CLIENT_ID"]
        self._client_secret = env["OAUTH_CLIENT_SECRET"]
        self.session = session or requests.Session()
        self.session.trust_env = False   # handle proxies explicitly; never disable TLS verification
        self._clock = clock
        self._token, self._expires = None, 0.0
        self.token_requests = 0          # observability: one token must serve many range calls
        self.requests = 0                # gateway HTTP requests made (for run summaries)
        self.last_range_meta = None      # flags + version headers of the last accepted 206 (never logged)

    # ---- auth ------------------------------------------------------------------------------------
    def token(self) -> str:
        if self._token and self._clock() < self._expires - 60:
            return self._token
        try:
            r = self.session.post(self._token_url, json={
                "grant_type": "client_credentials", "client_id": self._client_id,
                "client_secret": self._client_secret, "audience": self._audience,
            }, timeout=20, allow_redirects=False)
        except requests.RequestException as exc:
            raise _network_error(exc) from None
        self.token_requests += 1
        if r.status_code != 200:
            raise GatewayError("AUTH_TOKEN_FAILED", f"token endpoint returned HTTP {r.status_code}", r.status_code)
        try:
            payload = r.json()
            token, ttl = payload["access_token"], int(payload["expires_in"])
        except (ValueError, KeyError, TypeError, OverflowError):
            raise GatewayError("AUTH_TOKEN_FAILED", "token endpoint answer is not a valid token response", 200) from None
        if not isinstance(token, str) or not token or not 0 < ttl <= 30 * 86400:
            raise GatewayError("AUTH_TOKEN_FAILED", "token endpoint answer is not a valid token response", 200)
        self._token, self._expires = token, self._clock() + ttl
        return self._token

    def _headers(self, extra=None):
        headers = {"Authorization": f"Bearer {self.token()}", "Accept-Encoding": "identity"}
        headers.update(extra or {})
        return headers

    def _get(self, path, **kw):
        """GET with a streamed body; one JWT refresh on 401. Network errors become retryable GatewayErrors."""
        self.requests += 1
        extra = kw.pop("extra", None)
        try:
            r = self.session.get(self.base + path, headers=self._headers(extra), allow_redirects=False,
                                 stream=True, **kw)
            if r.status_code == 401:
                r.close()
                self._token = None
                r = self.session.get(self.base + path, headers=self._headers(extra), allow_redirects=False,
                                     stream=True, **kw)
            return r
        except requests.RequestException as exc:
            raise _network_error(exc) from None

    def _json(self, path, cap):
        r = self._get(path, timeout=30)
        try:
            if r.status_code != 200:
                raise classify(r.status_code, r.headers.get("Retry-After"), app_error_code(r))
            try:
                return json.loads(read_capped(r, cap).decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise GatewayError("BAD_RESPONSE", "response is not valid JSON") from exc
        except requests.RequestException as exc:
            raise _network_error(exc) from None

    # ---- the four routes -------------------------------------------------------------------------
    def get_meetings(self):
        return self._json("/v1/meetings", MEETINGS_CAP)

    def get_inventory(self):
        return self._json("/v1/recordings", INVENTORY_CAP)

    def get_transcript(self, recording_id) -> str:
        r = self._get(f"/v1/recordings/{quote(recording_id, safe='')}/transcript", timeout=30)
        try:
            if r.status_code != 200:
                raise classify(r.status_code, r.headers.get("Retry-After"), app_error_code(r))
            body = read_capped(r, TRANSCRIPT_CAP)
        except requests.RequestException as exc:
            raise _network_error(exc) from None
        try:
            return body.decode("utf-8-sig", errors="strict")
        except UnicodeDecodeError as exc:
            raise GatewayError("BAD_RESPONSE", "transcript is not valid UTF-8") from exc

    def video_range(self, recording_id, lo, hi, sink) -> int:
        """Write one verified range [lo, hi] to sink; return the full-file total from Content-Range.
        The caller stages each range in its own buffer/file before appending to a .part file."""
        if not (0 <= lo <= hi and hi - lo + 1 <= config.MAX_RANGE_BYTES):
            raise GatewayError("RANGE_INVALID", "range outside approved 4 MiB policy")
        path = f"/v1/recordings/{quote(recording_id, safe='')}/video"
        self.requests += 1
        self.last_range_meta = None
        try:
            for attempt in (0, 1):
                with self.session.get(self.base + path, headers=self._headers({"Range": f"bytes={lo}-{hi}"}),
                                      stream=True, timeout=(10, 60), allow_redirects=False) as r:
                    if r.status_code == 401 and attempt == 0:
                        self._token = None        # rejected JWT: drop it, fetch a new one, retry this range once
                        continue
                    return self._read_range(r, lo, hi, sink)
        except requests.RequestException as exc:
            raise _network_error(exc) from None

    def _read_range(self, r, lo, hi, sink) -> int:
        if r.status_code != 206:
            if r.status_code == 200:
                raise GatewayError("RANGE_INVALID", "HTTP 200 full response instead of 206", 200)
            raise classify(r.status_code, r.headers.get("Retry-After"), app_error_code(r))
        m = CONTENT_RANGE.fullmatch(r.headers.get("Content-Range", "").strip())
        if not m or (int(m[1]), int(m[2])) != (lo, hi):
            raise GatewayError("RANGE_INVALID", "incorrect upstream Content-Range")
        total = int(m[3])
        if hi >= total:
            raise GatewayError("RANGE_INVALID", "range exceeds upstream size")
        encoding = (r.headers.get("Content-Encoding") or "").strip().lower()
        if encoding not in ("", "identity"):
            raise GatewayError("MEDIA_ENCODING_REJECTED", "video range has a Content-Encoding other than identity")
        ctype = r.headers.get("Content-Type")
        if ctype is not None and ctype.split(";")[0].strip().lower() != "video/mp4":
            raise GatewayError("MEDIA_TYPE_REJECTED", "video range Content-Type is not video/mp4")
        remaining = hi - lo + 1
        for buf in r.iter_content(chunk_size=64 * 1024):
            if not buf:
                continue
            remaining -= len(buf)
            if remaining < 0:
                raise GatewayError("RANGE_INVALID", "upstream returned too many bytes")
            sink.write(buf)
        if remaining:
            raise GatewayError("RANGE_INVALID", "upstream returned too few bytes")
        self.last_range_meta = {"content_type_present": ctype is not None,
                                "etag": r.headers.get("ETag") or None,
                                "last_modified": r.headers.get("Last-Modified") or None}
        return total
