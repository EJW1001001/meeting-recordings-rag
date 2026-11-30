"""UC-18 runtime (pilot specification section 7): no secret, JWT, signed URL or meeting text in logs, stdout/stderr, HTTP
bodies, events, metadata or reports. Complements scripts/check_no_secrets.py (static). Fake gateway, synthetic data only.

Every flow runs with fake secrets in the environment and a fake gateway that (a) returns a fake JWT, (b) puts a
signed-URL-looking value into the recordings payload, (c) answers errors with bodies that echo secrets and text.
"""
import dataclasses
import io
import json
import logging
import sqlite3
import sys
import traceback
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import api, cli  # noqa: E402
from meeting_rag.ingestion import batch, downloader, inventory  # noqa: E402
from meeting_rag.core import config  # noqa: E402
from meeting_rag.rag import evidence  # noqa: E402
from meeting_rag.connectors.media_gateway import MediaGatewayClient  # noqa: E402
from meeting_rag.core.errors import GatewayError  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from meeting_rag.ingestion.pipeline import index_transcript  # noqa: E402

CLIENT_ID = "uc18-fake-client-id-Q1w2E3"
CLIENT_SECRET = "uc18-fake-client-secret-Zx9Yw8"
JWT = "eyJuc18.fakejwt.payload-sig"
API_KEY = "uc18-fake-api-key-Kk77Pp"
WRONG_BEARER = "uc18-wrong-bearer-value-Bb55"
SIGNED_URL = "https://files.platform.example/dl/rec.mp4?X-Amz-Signature=uc18sigAAA&token=uc18tokBBB"
TEXT_MARK = "quokka-nebula-uc18-confidential"          # synthetic transcript text
ERR_MARK = "errbody-uc18-echo"                         # text an upstream error body might echo
SECRETS = [CLIENT_ID, CLIENT_SECRET, JWT, API_KEY, WRONG_BEARER, SIGNED_URL, "X-Amz-Signature", "uc18sigAAA",
           "uc18tokBBB"]
FORBIDDEN = SECRETS + [TEXT_MARK, ERR_MARK]
TEXT_TABLES = ("transcripts", "segments", "chunks", "summaries")      # legitimately hold meeting text (not secrets)
MIB = 1024 * 1024
TRANSCRIPT = f"Speaker one said the {TEXT_MARK} plan needs a budget review before Friday. " * 12

ENV = {"MEETING_GATEWAY_URL": "https://gw.example", "OAUTH_DOMAIN": "tenant.example", "OAUTH_AUDIENCE": "aud",
       "OAUTH_CLIENT_ID": CLIENT_ID, "OAUTH_CLIENT_SECRET": CLIENT_SECRET, "MEETING_ORG_ID": "ORG"}


def assert_clean(label, text, forbidden=FORBIDDEN):
    hits = [f for f in forbidden if f in text]
    assert not hits, f"{label} leaks {len(hits)} forbidden value(s): {[h[:12] + '...' for h in hits]}"


def tail(text):
    return text if len(text) < 4000 else text[-4000:]


# ---- fake network -------------------------------------------------------------------------------
class Resp:
    def __init__(self, status=200, headers=None, body=b"", json_body=None):
        self.status_code, self.headers, self._body, self._json = status, headers or {}, body, json_body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def close(self):
        pass

    def iter_content(self, chunk_size):
        yield self._body

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json


def make_blob(size):
    head = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    body = bytes(range(251)) * ((size - len(head)) // 251 + 1)
    return head + body[:size - len(head)]


BLOB = make_blob(MIB + MIB // 2)
RECORDINGS = {"recordings": [
    {"recordingId": rid, "meetingKey": f"MK-{rid}", "startTimeinMs": 1760000000000 + i, "duration": 600,
     "isTranscriptGenerated": flag, "isTranscriptionEnabled": True, "isSummaryGenerated": False,
     "downloadUrl": SIGNED_URL, "playbackUrl": SIGNED_URL + "&p=1", "shareUrl": SIGNED_URL + "&s=1"}
    for i, (rid, flag) in enumerate([("REC-A", True), ("REC-B", False), ("REC-C", True)])], "count": 3}
ERROR_BODY = {"code": "UPSTREAM_FAILURE", "message": f"{ERR_MARK} {JWT} {CLIENT_SECRET} {SIGNED_URL} {TEXT_MARK}"}
UNAVAILABLE_BODY = {"code": "MEDIA_RECORDING_UNAVAILABLE", "message": f"{ERR_MARK} {SIGNED_URL}"}


class FakeNet:
    """OAuth + gateway. A: everything works. B: media source unavailable. C: 500 with a body that echoes secrets."""

    def __init__(self, token_status=200, token_body_echo=True):
        self.token_status, self.echo = token_status, token_body_echo
        self.trust_env = True
        self.gets = []

    def post(self, url, json=None, **kw):
        if self.token_status != 200:
            body = {"error": "access_denied", "error_description": f"{ERR_MARK} {CLIENT_SECRET} {CLIENT_ID}"} \
                if self.echo else {"error": "access_denied"}
            return Resp(self.token_status, json_body=body)
        return Resp(200, json_body={"access_token": JWT, "expires_in": 86400, "token_type": "Bearer"})

    def get(self, url, headers=None, **kw):
        self.gets.append(url)
        if url.endswith("/v1/recordings"):
            return Resp(200, body=json.dumps(RECORDINGS).encode())
        if url.endswith("/v1/meetings"):
            return Resp(200, body=json.dumps({"meetings": [{"meetingKey": "MK-REC-A", "topic": "Synthetic sync"}]}).encode())
        rid = url.split("/v1/recordings/")[1].split("/")[0]
        if url.endswith("/transcript"):
            return {"REC-A": Resp(200, body=TRANSCRIPT.encode()),
                    "REC-B": Resp(404, json_body=UNAVAILABLE_BODY, body=json.dumps(UNAVAILABLE_BODY).encode()),
                    "REC-C": Resp(500, json_body=ERROR_BODY, body=json.dumps(ERROR_BODY).encode())}[rid]
        lo, hi = (int(x) for x in headers["Range"].removeprefix("bytes=").split("-"))
        if rid == "REC-B":
            return Resp(404, json_body=UNAVAILABLE_BODY, body=json.dumps(UNAVAILABLE_BODY).encode())
        if rid == "REC-C":
            return Resp(500, json_body=ERROR_BODY, body=json.dumps(ERROR_BODY).encode())
        hi = min(hi, len(BLOB) - 1)
        return Resp(206, {"Content-Range": f"bytes {lo}-{hi}/{len(BLOB)}"}, BLOB[lo:hi + 1])


class ExplodingNet(FakeNet):
    """Network-level failures whose messages (like requests' own) embed the URL / secrets."""

    def post(self, url, json=None, **kw):
        raise requests.ConnectionError(f"HTTPSConnectionPool: Max retries exceeded {SIGNED_URL} {CLIENT_SECRET}")

    def get(self, url, headers=None, **kw):
        raise requests.Timeout(f"read timed out {SIGNED_URL} Authorization: Bearer {JWT}")


# ---- fixtures -----------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def fake_env(monkeypatch, tmp_path):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("MEETING_API_KEY", API_KEY)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "state" / "meeting_rag.sqlite")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(downloader, "container_check", lambda path: "FTYP_ONLY")
    return tmp_path


@pytest.fixture
def pilot():
    return dataclasses.replace(config.load_pilot(), download_request_mib=1, retry_limit=1)


@pytest.fixture
def manifest(tmp_path):
    m = Manifest(tmp_path / "db" / "m.sqlite")
    yield m
    m.close()


def new_client(net=None):
    return MediaGatewayClient(config.gateway_env(), session=net or FakeNet())


def db_text(manifest, include_text_tables=False):
    """Every table of the manifest as one string. Tables that hold meeting text are skipped unless asked."""
    conn, parts = manifest.conn, []
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall():
        if not include_text_tables and (name in TEXT_TABLES or name.startswith("chunk_fts")):
            continue
        try:
            parts.append(name + ":" + repr([tuple(r) for r in conn.execute(f'SELECT * FROM "{name}"')]))
        except sqlite3.Error:
            continue
    return "\n".join(parts)


def file_texts(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in (".csv", ".json", ".jsonl", ".txt", ".log"):
            yield p, p.read_text(encoding="utf-8", errors="ignore")


def snapshot_world(manifest, pilot, tmp_path, caplog, **ingest_kw):
    """inventory (3 recordings) -> ingest (transcripts + 1 video) -> report. Returns captured JSON outputs."""
    client = new_client()
    sid, rows, summary = inventory.run(client, manifest, pilot, "ORG", limit=3, label="first15")
    out = batch.ingest(client, manifest, pilot, "first15", max_videos=1, root=tmp_path / "data",
                       sleep=lambda s: None, **ingest_kw)
    rep = batch.report(manifest, pilot, "first15", out_dir=tmp_path / "reports", with_idempotency=True)
    return {"inventory": summary, "rows": rows, "ingest": out, "report": rep}


# ---- positive control ----------------------------------------------------------------------------
def test_uc18_the_leak_checker_itself_detects_every_forbidden_value():
    for value in FORBIDDEN:
        with pytest.raises(AssertionError):
            assert_clean("control", f"prefix {value} suffix")
    assert_clean("control", "nothing sensitive here")


def test_uc18_fake_payload_really_contains_the_signed_url():
    """Guards the guard: if the fixture stopped carrying the signed URL, the 'not stored' checks would be vacuous."""
    assert SIGNED_URL in json.dumps(RECORDINGS) and SIGNED_URL in json.dumps(UNAVAILABLE_BODY)


# ---- client errors ---------------------------------------------------------------------------------
def test_uc18_client_errors_carry_no_body_text_or_secrets(caplog):
    caplog.set_level(logging.DEBUG)
    client = new_client()
    outputs = []
    for call in (lambda: client.get_transcript("REC-C"), lambda: client.get_transcript("REC-B")):
        with pytest.raises(GatewayError) as e:
            call()
        outputs += [str(e.value), repr(e.value), "".join(traceback.format_exception(e.value))]
    with pytest.raises(GatewayError) as e:
        client.video_range("REC-C", 0, 1023, io.BytesIO())
    outputs += [str(e.value), repr(e.value), "".join(traceback.format_exception(e.value))]
    assert_clean("client error text", "\n".join(outputs))
    assert_clean("logs", caplog.text)


@pytest.mark.parametrize("status", [401, 403, 500])
def test_uc18_oauth_failure_does_not_echo_client_credentials(status, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    client = new_client(FakeNet(token_status=status))
    with pytest.raises(GatewayError) as e:
        client.get_inventory()
    assert_clean("auth error", str(e.value) + repr(e.value) + "".join(traceback.format_exception(e.value)))
    out = capsys.readouterr()
    assert_clean("logs", caplog.text + out.out + out.err)


def test_uc18_network_exceptions_do_not_leak_urls_or_headers(caplog):
    caplog.set_level(logging.DEBUG)
    for net, call in ((ExplodingNet(), lambda c: c.get_inventory()), (ExplodingNet(), lambda c: c.get_transcript("REC-A"))):
        client = new_client(net)
        with pytest.raises(GatewayError) as e:
            call(client)
        assert e.value.retryable
        assert_clean("network error", str(e.value) + repr(e.value) + "".join(traceback.format_exception(e.value)))
    # the GET path (token already cached) as well
    client = new_client(FakeNet())
    client.token()
    client.session.get = ExplodingNet().get
    with pytest.raises(GatewayError) as e:
        client.video_range("REC-A", 0, 1023, io.BytesIO())
    assert_clean("video network error", str(e.value) + "".join(traceback.format_exception(e.value)))
    assert_clean("logs", caplog.text)


# ---- downloader failures ------------------------------------------------------------------------------
def test_uc18_downloader_failures_store_only_codes(manifest, pilot, tmp_path, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    client = new_client()
    inventory.run(client, manifest, pilot, "ORG", limit=3, label="first15")
    results = [downloader.download(client, manifest, rid, pilot, tmp_path / "data", sleep=lambda s: None)
               for rid in ("REC-B", "REC-C")]
    assert [r["status"] for r in results] == ["MEDIA_UNAVAILABLE_SOURCE_DETAIL", "RETRYABLE_ERROR"]
    assert_clean("download results", json.dumps(results, default=str))
    assert_clean("manifest (excluding transcript tables)", db_text(manifest))
    out = capsys.readouterr()
    assert_clean("logs/stdout", caplog.text + out.out + out.err)
    assert_clean("data dir files", "\n".join(t for _, t in file_texts(tmp_path / "data")))


# ---- batch.ingest, report, events, metadata -------------------------------------------------------------
def test_uc18_ingest_report_events_and_metadata_are_clean(manifest, pilot, tmp_path, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    world = snapshot_world(manifest, pilot, tmp_path, caplog)
    # sanity: the flows really ran (otherwise the checks below prove nothing)
    assert world["ingest"]["videos_downloaded"] == 1 and world["report"]["native_transcripts"] == 1
    assert manifest.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] > 0
    assert manifest.conn.execute("SELECT COUNT(*) FROM ingest_events").fetchone()[0] > 0
    assert_clean("inventory summary + rows", json.dumps(world["inventory"], default=str) + json.dumps(world["rows"], default=str))
    assert_clean("ingest output", json.dumps(world["ingest"], default=str))
    assert_clean("report summary", json.dumps(world["report"], default=str))
    assert_clean("manifest metadata/events/jobs", db_text(manifest))
    out = capsys.readouterr()
    assert_clean("logs/stdout/stderr", caplog.text + out.out + out.err)


def test_uc18_signed_url_fields_are_not_stored(manifest, pilot, tmp_path):
    snapshot_world(manifest, pilot, tmp_path, None)
    for row in manifest.conn.execute("SELECT recording_id, metadata_json FROM recordings"):
        meta = json.loads(row["metadata_json"])
        assert not {"downloadUrl", "playbackUrl", "shareUrl"} & set(meta), "URL-bearing fields must not be stored"
        assert "http" not in row["metadata_json"].lower()
    assert_clean("whole manifest including transcript tables (secrets only)", db_text(manifest, True), SECRETS)


def test_uc18_inventory_sanitize_drops_unmapped_url_fields():
    cfg = config.load_pilot()
    clean = inventory.sanitize(RECORDINGS["recordings"][0], cfg.gateway_mapping)
    assert_clean("sanitized row", json.dumps(clean, default=str))
    assert "downloadUrl" not in clean


def test_uc18_report_files_csv_and_json_are_clean(manifest, pilot, tmp_path):
    snapshot_world(manifest, pilot, tmp_path, None)
    files = dict(file_texts(tmp_path / "reports"))
    names = {p.name for p in files}
    assert {"pilot_inventory.csv", "pilot_run_summary.json"} <= names
    for path, text in files.items():
        assert_clean(f"report file {path.name}", text)
    assert_clean("data dir text files", "\n".join(t for _, t in file_texts(tmp_path / "data")), SECRETS)


def test_uc18_bronze_manifest_json_has_no_url_or_secret(manifest, pilot, tmp_path):
    snapshot_world(manifest, pilot, tmp_path, None)
    sidecars = [p for p in (tmp_path / "data").rglob("*.json")]
    assert sidecars, "the downloader writes a per-video manifest"
    for p in sidecars:
        assert_clean(str(p.name), p.read_text(encoding="utf-8"))


# ---- CLI --------------------------------------------------------------------------------------------
@pytest.fixture
def cli_world(monkeypatch):
    net = FakeNet()
    monkeypatch.setattr(cli, "_client", lambda: MediaGatewayClient(config.gateway_env(), session=net))
    return net


def test_uc18_cli_doctor_inventory_ingest_report_output_is_clean(cli_world, tmp_path, capfd, caplog):
    caplog.set_level(logging.DEBUG)
    codes = [cli.main(["doctor"]), cli.main(["doctor", "--live"]), cli.main(["inventory", "--limit", "3"]),
             cli.main(["ingest", "--snapshot", "first15", "--dry-run"]),
             cli.main(["ingest", "--snapshot", "first15", "--max-videos", "1"]),
             cli.main(["report", "--snapshot", "first15", "--verify-idempotency"])]
    assert all(c in (0, None) for c in codes)
    out = capfd.readouterr()
    assert out.out.count("{") >= 6, "each command printed its JSON"
    assert_clean("cli stdout", out.out)
    assert_clean("cli stderr", out.err)
    assert_clean("cli logs", caplog.text)
    assert_clean("cli report files", "\n".join(t for _, t in file_texts(tmp_path / "reports")))


def test_uc18_cli_auth_failure_traceback_is_clean(monkeypatch, capfd, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(cli, "_client", lambda: MediaGatewayClient(config.gateway_env(), session=FakeNet(token_status=401)))
    with pytest.raises(GatewayError) as e:
        cli.main(["doctor", "--live"])
    assert_clean("cli exception", str(e.value) + "".join(traceback.format_exception(e.value)))
    out = capfd.readouterr()
    assert_clean("cli output", out.out + out.err + caplog.text)


def test_uc18_doctor_prints_presence_flags_not_values(capfd):
    cli.main(["doctor"])
    out = capfd.readouterr().out
    assert_clean("doctor", out)
    assert json.loads(out)["env_present"]["OAUTH_CLIENT_SECRET"] is True


# ---- API error responses --------------------------------------------------------------------------------
@pytest.fixture
def app_client(tmp_path):
    m = Manifest(tmp_path / "api" / "m.sqlite")
    m.upsert_snapshot("s", 1, "h", "test", "first15")
    m.upsert_recording("REC-A", "ORG", "s", 0, {})
    index_transcript(m, "REC-A", "PLATFORM_NATIVE", TRANSCRIPT)
    app = api.create_app(m, api_key=API_KEY)
    yield TestClient(app, raise_server_exceptions=False), m
    m.close()


def test_uc18_api_401_does_not_echo_credentials(app_client, caplog):
    caplog.set_level(logging.DEBUG)
    client, _ = app_client
    for headers in ({}, {"Authorization": f"Bearer {WRONG_BEARER}"}, {"Authorization": f"Basic {WRONG_BEARER}"}):
        r = client.post("/search", json={"question": "budget review", "mode": "keyword"}, headers=headers)
        assert r.status_code == 401
        assert_clean("401 response", r.text + repr(dict(r.headers)))
    assert_clean("logs", caplog.text)


def test_uc18_api_500_is_generic_and_logs_only_the_class(app_client, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    client, _ = app_client

    def boom(*a, **k):
        raise RuntimeError(f"{TEXT_MARK} {CLIENT_SECRET} {JWT} {SIGNED_URL}")
    monkeypatch.setattr(evidence, "answer", boom)
    r = client.post("/search", json={"question": "budget review", "mode": "keyword"},
                    headers={"Authorization": f"Bearer {API_KEY}"})
    assert r.status_code == 500 and r.json() == {"detail": "internal error"}
    assert_clean("500 response", r.text + repr(dict(r.headers)))
    assert_clean("api logs", caplog.text)
    assert "RuntimeError" in caplog.text                      # the class is logged, nothing else


def test_uc18_api_health_and_validation_errors_carry_no_secrets(app_client):
    client, _ = app_client
    h = client.get("/health")
    assert h.status_code == 200
    assert_clean("health", h.text + repr(dict(h.headers)), SECRETS + [TEXT_MARK])
    bad = client.post("/search", json={"question": "", "top_k": "x"}, headers={"Authorization": f"Bearer {API_KEY}"})
    assert bad.status_code == 422
    assert_clean("422", bad.text, SECRETS + [TEXT_MARK])
    big = client.post("/search", content=b"x" * 5000, headers={"Authorization": f"Bearer {API_KEY}",
                                                              "content-type": "application/json"})
    assert big.status_code == 413
    assert_clean("413", big.text, SECRETS)
