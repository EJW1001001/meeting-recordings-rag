"""Offline tests for the request-side checks adopted from the gateway owner's reference client: Content-Type /
Content-Encoding, MP4 signature, ETag / Last-Modified pinning (also on resume), --chunk-kib and --pacing-seconds.
Fake sessions and clients only; sleep is injected. No network."""
import dataclasses
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import cli  # noqa: E402
from meeting_rag.connectors.media_gateway import MediaGatewayClient  # noqa: E402
from meeting_rag.core import config, statuses  # noqa: E402
from meeting_rag.core.errors import GatewayError  # noqa: E402
from meeting_rag.ingestion import downloader  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

RID, ORG = "REC-1", "ORG"
KIB = 1024
ENV = {"MEETING_GATEWAY_URL": "https://gw.example", "OAUTH_DOMAIN": "t.example", "OAUTH_AUDIENCE": "aud",
       "OAUTH_CLIENT_ID": "id", "OAUTH_CLIENT_SECRET": "secret", "MEETING_ORG_ID": "1"}


def make_blob(size):
    head = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    return head + bytes((i * 7) % 251 for i in range(size - len(head)))


# ---- gateway level: headers of a 206 ---------------------------------------------------------
class Resp:
    def __init__(self, headers, body=b"abcd", status=206):
        self.status_code, self.headers, self._body = status, headers, body

    def __enter__(self): return self
    def __exit__(self, *a): return False
    def iter_content(self, chunk_size): yield self._body


class Session:
    trust_env = True

    def __init__(self, resp):
        self.resp, self.gets = resp, 0

    def post(self, *a, **k):
        return type("T", (), {"status_code": 200, "json": lambda s: {"access_token": "t", "expires_in": 3600}})()

    def get(self, *a, **k):
        self.gets += 1
        return self.resp


def gw_call(extra_headers):
    session = Session(Resp({"Content-Range": "bytes 0-3/10", **extra_headers}))
    c, sink = MediaGatewayClient(ENV, session), io.BytesIO()
    return c, sink, session


def test_wrong_content_type_rejected_and_not_retryable():
    c, sink, session = gw_call({"Content-Type": "text/html"})
    with pytest.raises(GatewayError) as e:
        c.video_range("r", 0, 3, sink)
    assert e.value.code == "MEDIA_TYPE_REJECTED" and not e.value.retryable
    assert statuses.media_status(e.value) == statuses.SOURCE_INTEGRITY_ERROR
    assert session.gets == 1


def test_content_type_video_mp4_with_parameters_and_case_accepted():
    c, sink, _ = gw_call({"Content-Type": "Video/MP4; foo=bar"})
    assert c.video_range("r", 0, 3, sink) == 10 and c.last_range_meta["content_type_present"] is True


def test_missing_content_type_accepted_and_recorded_as_absent():
    c, sink, _ = gw_call({})
    assert c.video_range("r", 0, 3, sink) == 10
    assert c.last_range_meta == {"content_type_present": False, "etag": None, "last_modified": None}


@pytest.mark.parametrize("enc", ["gzip", "br", "deflate"])
def test_content_encoding_other_than_identity_rejected(enc):
    c, sink, _ = gw_call({"Content-Type": "video/mp4", "Content-Encoding": enc})
    with pytest.raises(GatewayError) as e:
        c.video_range("r", 0, 3, sink)
    assert e.value.code == "MEDIA_ENCODING_REJECTED" and not e.value.retryable


def test_identity_encoding_accepted_and_version_headers_captured():
    c, sink, _ = gw_call({"Content-Encoding": "identity", "ETag": '"v1"', "Last-Modified": "Mon, 01 Jan 2026"})
    c.video_range("r", 0, 3, sink)
    assert c.last_range_meta["etag"] == '"v1"' and c.last_range_meta["last_modified"] == "Mon, 01 Jan 2026"


# ---- downloader level ------------------------------------------------------------------------
class Client:
    """Fake client with the same surface as MediaGatewayClient.video_range + last_range_meta."""

    def __init__(self, blob, etag=None, last_modified=None, content_type="video/mp4", etag_after=None,
                 fail_from=None):
        self.blob, self.etag, self.lm, self.ctype = blob, etag, last_modified, content_type
        self.etag_after, self.fail_from = etag_after, fail_from       # etag_after = (request_no, new_etag)
        self.requests, self.log, self.last_range_meta = 0, [], None

    def video_range(self, rid, lo, hi, sink):
        self.requests += 1
        self.log.append((lo, hi))
        if self.fail_from is not None and lo >= self.fail_from:
            raise GatewayError("UPSTREAM_ERROR", "bad gateway", 502)
        if self.ctype not in (None, "video/mp4"):
            raise GatewayError("MEDIA_TYPE_REJECTED", "x")
        etag = self.etag
        if self.etag_after and self.requests > self.etag_after[0]:
            etag = self.etag_after[1]
        sink.write(self.blob[lo:hi + 1])
        self.last_range_meta = {"content_type_present": self.ctype is not None, "etag": etag,
                                "last_modified": self.lm}
        return len(self.blob)


@pytest.fixture(autouse=True)
def fast_container_check(monkeypatch):
    monkeypatch.setattr(downloader, "container_check", lambda path: "FTYP_ONLY")


@pytest.fixture
def env(tmp_path):
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "test", "first15")
    m.upsert_recording(RID, ORG, "s", 0, {})
    yield m, tmp_path
    m.close()


def pilot():
    return config.load_pilot()


def events(m, kind):
    import json
    rows = m.conn.execute("SELECT safe_details_json FROM ingest_events WHERE event_type=?", (kind,)).fetchall()
    return [json.loads(r[0]) for r in rows]


def run(m, root, client, **kw):
    return downloader.download(client, m, RID, pilot(), root, sleep=kw.pop("sleep", lambda s: None), **kw)


def test_first_range_without_ftyp_rejected_and_no_final_file(env):
    m, root = env
    res = run(m, root, Client(b"x" * 5000))
    assert res["status"] == statuses.SOURCE_INTEGRITY_ERROR and res["error_code"] == "MEDIA_MP4_SIGNATURE_MISSING"
    assert not (root / "bronze" / "videos" / ORG / f"{RID}.mp4").exists()
    assert not list((root / "bronze" / "partial" / ORG).glob("*"))
    assert m.recording(RID)["media_status"] == statuses.SOURCE_INTEGRITY_ERROR


def test_wrong_content_type_from_client_is_not_retried_by_the_downloader(env):
    m, root = env
    c, sleeps = Client(make_blob(5000), content_type="text/html"), []
    res = run(m, root, c, sleep=sleeps.append)
    assert res["error_code"] == "MEDIA_TYPE_REJECTED" and c.requests == 1 and sleeps == []


def test_same_etag_passes_and_flags_are_safe(env):
    m, root = env
    blob = make_blob(3 * 512 * KIB)
    res = run(m, root, Client(blob, etag='"v1"', last_modified="Mon"), chunk_kib=512)
    assert res["status"] == "DOWNLOADED"
    for d in events(m, "DOWNLOAD_STARTED") + events(m, "DOWNLOAD_COMPLETED"):
        assert d["content_type_ok"] is True and d["signature_ok"] is True and d["version_headers_present"] is True
        assert d["chunk_kib"] == 512
    assert '"v1"' not in str(events(m, "DOWNLOAD_COMPLETED")) and "Mon" not in str(events(m, "DOWNLOAD_STARTED"))


def test_etag_change_mid_transfer_quarantines(env):
    m, root = env
    blob = make_blob(4 * 512 * KIB)
    res = run(m, root, Client(blob, etag='"v1"', etag_after=(3, '"v2"')), chunk_kib=512)
    assert res["status"] == statuses.SOURCE_INTEGRITY_ERROR and res["error_code"] == "SOURCE_CHANGED_SUSPECTED"
    assert not (root / "bronze" / "videos" / ORG / f"{RID}.mp4").exists()
    assert (root / "quarantine" / ORG / f"{RID}.mp4.part").exists()
    assert m.source_version(RID) is None


def test_no_version_headers_behaves_as_before_and_records_the_flag(env):
    m, root = env
    blob = make_blob(2 * 512 * KIB)
    res = run(m, root, Client(blob), chunk_kib=512)
    assert res["status"] == "DOWNLOADED"
    started = events(m, "DOWNLOAD_STARTED")[0]
    assert started["version_headers_present"] is False and started["source_version_headers_present"] is False
    assert m.recording(RID)["source_consistency"] == "BEST_EFFORT_UNVERSIONED"


def test_resume_rechecks_the_stored_version(env):
    m, root = env
    blob = make_blob(4 * 512 * KIB)
    first = run(m, root, Client(blob, etag='"v1"', fail_from=512 * KIB), chunk_kib=512)
    assert first["status"] == statuses.RETRYABLE_ERROR and m.source_version(RID) == ('"v1"', None)
    changed = run(m, root, Client(blob, etag='"v2"'), chunk_kib=512)
    assert changed["error_code"] == "SOURCE_CHANGED_SUSPECTED"


def test_resume_with_same_version_completes(env):
    m, root = env
    blob = make_blob(4 * 512 * KIB)
    run(m, root, Client(blob, etag='"v1"', fail_from=512 * KIB), chunk_kib=512)
    done = run(m, root, Client(blob, etag='"v1"'), chunk_kib=512)
    assert done["status"] == "DOWNLOADED"


def test_512_kib_run_makes_the_right_requests_and_paces(env):
    m, root = env
    blob = make_blob(2 * 1024 * KIB)             # 2 MiB -> 4 ranges of 512 KiB
    c, sleeps = Client(blob), []
    res = run(m, root, c, chunk_kib=512, pacing_seconds=2, sleep=sleeps.append)
    assert res["status"] == "DOWNLOADED"
    assert c.log[0] == (0, 1023) and c.log[1:] == [(i * 512 * KIB, (i + 1) * 512 * KIB - 1) for i in range(4)]
    assert c.requests == 5 and sleeps == [2, 2, 2, 2]


def test_defaults_unchanged_no_pacing_sleep_and_4_mib_ranges(env):
    m, root = env
    blob = make_blob(5 * 1024 * KIB)
    c, sleeps = Client(blob), []
    res = run(m, root, c, sleep=sleeps.append)
    assert res["status"] == "DOWNLOADED" and sleeps == []
    assert c.log[1:] == [(0, 4096 * KIB - 1), (4096 * KIB, 5 * 1024 * KIB - 1)]
    assert events(m, "DOWNLOAD_STARTED")[0]["chunk_kib"] == 4096


@pytest.mark.parametrize("kib,pace", [(0, 0), (4097, 0), (-1, 0), (512, 16), (512, -1), (True, 0), (1.5, 0)])
def test_transfer_validation_rejects_bad_values(kib, pace):
    with pytest.raises(ValueError):
        config.validate_transfer(kib, pace)


def test_download_rejects_bad_transfer_values_before_any_request(env):
    m, root = env
    c = Client(make_blob(5000))
    with pytest.raises(ValueError):
        run(m, root, c, chunk_kib=4097)
    with pytest.raises(ValueError):
        run(m, root, c, pacing_seconds=16)
    assert c.requests == 0


@pytest.mark.parametrize("args", [["--chunk-kib", "0"], ["--chunk-kib", "4097"], ["--chunk-kib", "-5"],
                                  ["--chunk-kib", "abc"], ["--pacing-seconds", "16"], ["--pacing-seconds", "-1"],
                                  ["--pacing-seconds", "nan"]])
def test_cli_rejects_bad_options(args):
    with pytest.raises(SystemExit):
        cli._parser().parse_args(["ingest", *args])


def test_cli_defaults_and_valid_values():
    d = cli._parser().parse_args(["ingest"])
    assert d.chunk_kib is None and d.pacing_seconds == 0
    a = cli._parser().parse_args(["ingest", "--chunk-kib", "512", "--pacing-seconds", "1.5"])
    assert a.chunk_kib == 512 and a.pacing_seconds == 1.5
    assert cli._parser().parse_args(["ingest", "--chunk-kib", "4096", "--pacing-seconds", "15"]).chunk_kib == 4096
