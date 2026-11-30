"""UC-17 (pilot specification section 7): OAuth token expiry mid-transfer. Fake clock + fake HTTP session, no network.

The fake gateway enforces what the real one would: a request is accepted only with the currently valid, unexpired
JWT; anything else answers 401. All token strings are fake and synthetic.
"""
import dataclasses
import hashlib
import io
import sys
import traceback
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.core import config  # noqa: E402
from meeting_rag.ingestion import downloader  # noqa: E402
from meeting_rag.connectors.media_gateway import MediaGatewayClient  # noqa: E402
from meeting_rag.core.errors import GatewayError  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

CLIENT_ID = "uc17-fake-client-id-AAAA"
CLIENT_SECRET = "uc17-fake-client-secret-ZZZZ"
ENV = {"MEETING_GATEWAY_URL": "https://gw.example", "OAUTH_DOMAIN": "tenant.example", "OAUTH_AUDIENCE": "aud",
       "OAUTH_CLIENT_ID": CLIENT_ID, "OAUTH_CLIENT_SECRET": CLIENT_SECRET, "MEETING_ORG_ID": "ORG"}
RID, ORG = "REC-1", "ORG"
KIB = 1024
MIB = 1024 * KIB


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Resp:
    def __init__(self, status=200, headers=None, body=b"", json_body=None):
        self.status_code, self.headers, self._body, self._json = status, headers or {}, body, json_body
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def close(self):
        self.closed = True

    def iter_content(self, chunk_size):
        yield self._body

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json


class FakeNet:
    """OAuth token endpoint + gateway video/transcript routes. The clock advances `step` seconds after each GET."""

    def __init__(self, clock, blob=b"", expires_in=1000, step=50, token_failures=None, force_401_on_get=()):
        self.clock, self.blob, self.expires_in, self.step = clock, blob, expires_in, step
        self.token_failures = list(token_failures or [])        # popped per POST: int status or an Exception
        self.force_401 = set(force_401_on_get)                  # 0-based GET indexes answered 401 regardless
        self.valid = {}                                         # jwt -> expiry (server side)
        self.posts, self.gets, self.post_bodies = [], [], []
        self.trust_env = True

    # token endpoint
    def post(self, url, json=None, **kw):
        self.posts.append({"t": self.clock.t, "headers": dict(kw.get("headers", {}))})
        self.post_bodies.append(json)
        if self.token_failures:
            item = self.token_failures.pop(0)
            if isinstance(item, Exception):
                raise item
            if item != 200:
                return Resp(item, json_body={"error": "denied", "error_description": "fake"})
        jwt = f"fake.jwt.{len(self.posts)}"
        self.valid[jwt] = self.clock.t + self.expires_in
        return Resp(200, json_body={"access_token": jwt, "expires_in": self.expires_in, "token_type": "Bearer"})

    # gateway
    def get(self, url, headers=None, **kw):
        headers = dict(headers or {})
        auth = [v for k, v in headers.items() if k.lower() == "authorization"]
        index = len(self.gets)
        token = auth[0].removeprefix("Bearer ") if len(auth) == 1 else None
        ok = token in self.valid and self.clock.t < self.valid[token] and index not in self.force_401
        self.gets.append({"t": self.clock.t, "url": url, "headers": headers, "auth_count": len(auth),
                          "token": token, "status": None})
        self.clock.t += self.step
        if not ok:
            self.gets[-1]["status"] = 401
            return Resp(401)
        if url.endswith("/transcript"):
            self.gets[-1]["status"] = 200
            return Resp(200, body=b"synthetic transcript text")
        lo, hi = (int(x) for x in headers["Range"].removeprefix("bytes=").split("-"))
        hi = min(hi, len(self.blob) - 1)
        self.gets[-1]["status"] = 206
        return Resp(206, {"Content-Range": f"bytes {lo}-{hi}/{len(self.blob)}"}, self.blob[lo:hi + 1])


def make_blob(size):
    head = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    body = bytes(range(251)) * ((size - len(head)) // 251 + 1)
    return head + body[:size - len(head)]


def build(blob=b"", **kw):
    clock = Clock()
    net = FakeNet(clock, blob=blob, **kw)
    return MediaGatewayClient(ENV, session=net, clock=clock), net, clock


@pytest.fixture(autouse=True)
def fast_container_check(monkeypatch):
    monkeypatch.setattr(downloader, "container_check", lambda path: "FTYP_ONLY")


@pytest.fixture
def manifest(tmp_path):
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "test", "first15")
    m.upsert_recording(RID, ORG, "s", 0, {})
    yield m
    m.close()


def pilot():
    return dataclasses.replace(config.load_pilot(), download_request_mib=1, size_probe_bytes=KIB, retry_limit=0)


def assert_single_authorization(net):
    for g in net.gets:
        assert g["auth_count"] == 1, "a gateway request must carry exactly one Authorization value"
    for p in net.posts:
        assert not any(k.lower() == "authorization" for k in p["headers"]), "the OAuth call carries no bearer"


# ---- reuse ----------------------------------------------------------------------------------------
def test_uc17_one_token_is_reused_for_many_ranges():
    blob = make_blob(10 * KIB)
    client, net, _ = build(blob)          # 10 ranges x 50 s = 500 s < 940 s window
    for i in range(10):
        client.video_range(RID, i * KIB, (i + 1) * KIB - 1, io.BytesIO())
    assert client.token_requests == 1 and len(net.posts) == 1
    assert {g["token"] for g in net.gets} == {"fake.jwt.1"} and all(g["status"] == 206 for g in net.gets)
    assert_single_authorization(net)


# ---- expiry during a multi-range download -----------------------------------------------------------
def test_uc17_token_expires_mid_download_one_refresh_and_correct_bytes(manifest, tmp_path):
    blob = make_blob(24 * MIB)            # 1 probe + 24 ranges = 25 GETs, 50 s each: crosses 1000 s once
    client, net, clock = build(blob, expires_in=1000, step=50)
    res = downloader.download(client, manifest, RID, pilot(), tmp_path, sleep=lambda s: None)
    assert res["status"] == "DOWNLOADED" and res["sha256"] == hashlib.sha256(blob).hexdigest()
    assert (tmp_path / "bronze" / "videos" / ORG / f"{RID}.mp4").read_bytes() == blob
    assert len(net.gets) == 25 and clock.t > 1000                      # the clock really passed the first expiry
    assert client.token_requests == 2 and len(net.posts) == 2          # exactly one new token
    # proactive refresh: inside the 60 s safety window, before the first token expired (expires at t=1000)
    assert 940 <= net.posts[1]["t"] < 1000
    assert all(g["status"] in (206,) for g in net.gets), "no request may have been rejected as expired"
    first, second = net.gets[0]["token"], net.gets[-1]["token"]
    assert first == "fake.jwt.1" and second == "fake.jwt.2"
    assert [g["token"] for g in net.gets].count("fake.jwt.1") == 19     # requests at t=0..900
    assert_single_authorization(net)


def test_uc17_stale_token_is_never_sent_after_the_window():
    blob = make_blob(2 * KIB)
    client, net, clock = build(blob, expires_in=1000, step=0)
    client.video_range(RID, 0, KIB - 1, io.BytesIO())
    clock.t = 939.0
    client.video_range(RID, 0, KIB - 1, io.BytesIO())
    assert client.token_requests == 1
    clock.t = 941.0                                                     # inside the 60 s window
    client.video_range(RID, 0, KIB - 1, io.BytesIO())
    assert client.token_requests == 2 and net.gets[-1]["token"] == "fake.jwt.2"


# ---- 401 handling -----------------------------------------------------------------------------------
def test_uc17_401_on_a_json_route_refreshes_once_and_retries_once():
    client, net, _ = build(force_401_on_get={0})
    assert client.get_transcript(RID) == "synthetic transcript text"
    assert client.token_requests == 2 and len(net.gets) == 2
    assert [g["status"] for g in net.gets] == [401, 200]
    assert net.gets[0]["token"] == "fake.jwt.1" and net.gets[1]["token"] == "fake.jwt.2"   # retry uses the new JWT
    assert_single_authorization(net)


def test_uc17_second_401_raises_unauthorized_without_looping():
    client, net, _ = build(force_401_on_get={0, 1, 2, 3})
    with pytest.raises(GatewayError) as e:
        client.get_transcript(RID)
    assert e.value.code == "UNAUTHORIZED" and not e.value.retryable
    assert len(net.gets) == 2 and client.token_requests == 2            # one retry, then stop
    assert_single_authorization(net)


def test_uc17_401_mid_video_transfer_refreshes_once_and_retries_once():
    blob = make_blob(4 * KIB)
    client, net, _ = build(blob, force_401_on_get={2})
    sink = io.BytesIO()
    for i in range(4):
        client.video_range(RID, i * KIB, (i + 1) * KIB - 1, sink)
    assert sink.getvalue() == blob
    assert client.token_requests == 2 and [g["status"] for g in net.gets].count(401) == 1


def test_uc17_two_401s_in_a_row_on_a_video_range_stop_with_unauthorized():
    """One refresh and one retry per range; a second 401 is classified UNAUTHORIZED (no loop)."""
    blob = make_blob(4 * KIB)
    client, net, _ = build(blob, force_401_on_get={1, 2})
    client.video_range(RID, 0, KIB - 1, io.BytesIO())
    with pytest.raises(GatewayError) as e:
        client.video_range(RID, KIB, 2 * KIB - 1, io.BytesIO())
    assert e.value.code == "UNAUTHORIZED" and not e.value.retryable and len(net.gets) == 3


def test_uc17_downloader_marks_auth_failed_and_resumes_after_401(manifest, tmp_path):
    blob = make_blob(6 * MIB)
    client, net, _ = build(blob, force_401_on_get={3, 4})               # probe, r0, r1 ok; r2 -> 401 twice (retry too)
    res = downloader.download(client, manifest, RID, pilot(), tmp_path, sleep=lambda s: None)
    assert res["status"] != "DOWNLOADED"
    row = manifest.recording(RID)
    assert row["media_status"] == "AUTH_FAILED"
    net.force_401.clear()
    res = downloader.download(client, manifest, RID, pilot(), tmp_path, sleep=lambda s: None)
    assert res["status"] == "DOWNLOADED" and res["sha256"] == hashlib.sha256(blob).hexdigest()
    assert_single_authorization(net)


# ---- token request failures ---------------------------------------------------------------------------
@pytest.mark.parametrize("failure,code,retryable", [
    (401, "AUTH_TOKEN_FAILED", False),
    (500, "AUTH_TOKEN_FAILED", False),
    (requests.Timeout("read timed out"), "UPSTREAM_ERROR", True),
    (requests.ConnectionError("reset by peer client_id=" + CLIENT_ID), "UPSTREAM_ERROR", True),
])
def test_uc17_token_request_failure_is_classified_and_leaks_nothing(failure, code, retryable):
    client, net, _ = build(token_failures=[failure])
    with pytest.raises(GatewayError) as e:
        client.get_meetings()
    assert e.value.code == code and e.value.retryable is retryable
    text = str(e.value) + repr(e.value) + "".join(traceback.format_exception(e.value))   # what logging would print
    assert CLIENT_ID not in text and CLIENT_SECRET not in text and "fake.jwt" not in text
    assert net.gets == []                                               # no gateway call without a token


def test_uc17_recovers_after_a_failed_token_request():
    client, net, _ = build(token_failures=[500])
    with pytest.raises(GatewayError):
        client.get_transcript(RID)
    assert client.get_transcript(RID) == "synthetic transcript text"
    assert_single_authorization(net)


def test_uc17_malformed_200_token_answer_is_classified():
    class Odd(FakeNet):
        def post(self, url, json=None, **kw):
            return Resp(200, json_body={"unexpected": True})
    clock = Clock()
    client = MediaGatewayClient(ENV, session=Odd(clock), clock=clock)
    with pytest.raises(GatewayError):
        client.get_meetings()


def test_uc17_secret_is_only_sent_to_the_token_endpoint_body():
    client, net, _ = build(make_blob(2 * KIB))
    client.video_range(RID, 0, KIB - 1, io.BytesIO())
    assert net.post_bodies[0]["client_secret"] == CLIENT_SECRET
    for g in net.gets:
        blob = repr(g["headers"]) + g["url"]
        assert CLIENT_SECRET not in blob and CLIENT_ID not in blob


def test_uc17_every_request_in_a_long_transfer_has_one_authorization(manifest, tmp_path):
    blob = make_blob(30 * MIB)
    client, net, _ = build(blob, expires_in=700, step=60)               # several refreshes
    res = downloader.download(client, manifest, RID, pilot(), tmp_path, sleep=lambda s: None)
    assert res["status"] == "DOWNLOADED" and client.token_requests >= 3
    assert_single_authorization(net)
    assert all(g["status"] == 206 for g in net.gets)
