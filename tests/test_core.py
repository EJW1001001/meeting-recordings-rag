"""Offline tests (pilot specification): fingerprints, chunking, manifest/ingest idempotency, inventory, config,
gateway client. No network. RAG tests live in test_search.py; downloader/transcript tests in test_download_transcript.py."""
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.rag import chunking  # noqa: E402
from meeting_rag.core import config, fingerprint, statuses  # noqa: E402
from meeting_rag.ingestion import inventory  # noqa: E402
from meeting_rag.connectors.media_gateway import MediaGatewayClient, classify  # noqa: E402
from meeting_rag.core.errors import GatewayError  # noqa: E402
from meeting_rag.connectors.fixture import FixtureSource  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from meeting_rag.ingestion.pipeline import index_transcript, ingest  # noqa: E402


@pytest.fixture
def manifest():
    m = Manifest(":memory:")
    yield m
    m.close()


def seed(m, rid="R1", org="ORG"):
    m.upsert_snapshot("s", 1, "h", "test")
    m.upsert_recording(rid, org, "s", 0, {})


# ---- fingerprint / chunking ------------------------------------------------------------------
def test_canonical_text_is_stable():
    assert fingerprint.canonical_text("a  \r\nb\r\n\r\n") == "a\nb"
    assert fingerprint.sha256_text("x") == fingerprint.sha256_text("x")


def test_ids_follow_the_v2_serialization():
    assert fingerprint.transcript_id("O", "R", "PLATFORM_NATIVE", "n") == fingerprint.key("O", "R", "PLATFORM_NATIVE", "n")
    assert fingerprint.chunk_id("T", 2, "c") == fingerprint.key("T", 2, "c")
    assert fingerprint.snapshot_id("2026-10-28T00:00:00Z", ["a", "b"]) == fingerprint.key("2026-10-28T00:00:00Z", "a", "b")
    assert fingerprint.transcript_id("O1", "R", "X", "n") != fingerprint.transcript_id("O2", "R", "X", "n")


def test_chunk_windows_and_overlap():
    words = [f"w{i}" for i in range(930)]
    ch = chunking.build_chunks("t", "r", text=" ".join(words), words_per=350, overlap=60)
    assert [len(c["body"].split()) for c in ch] == [350, 350, 350]
    assert ch[1]["body"].split()[0] == "w290" and ch[2]["body"].split()[0] == "w580"      # 60-word overlap
    assert [c["chunk_no"] for c in ch] == [0, 1, 2] and all(c["start_ms"] is None for c in ch)
    assert ch[0]["content_sha256"] == fingerprint.sha256_text(ch[0]["body"])


def test_chunks_take_times_only_from_segments():
    segs = [{"start_ms": 0, "end_ms": 1000, "text": "a b c"}, {"start_ms": 1000, "end_ms": 2000, "text": "d e f"}]
    ch = chunking.build_chunks("t", "r", segments=segs, words_per=4, overlap=1)
    assert ch[0]["start_ms"] == 0 and ch[0]["end_ms"] == 2000


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        chunking.build_chunks("t", "r", text="a b", words_per=5, overlap=5)


# ---- manifest: idempotency, versions, raw vs normalized (CT-07, UC-12, UC-15) ----------------
def test_ingest_twice_creates_nothing_new(manifest):
    first = ingest(manifest, FixtureSource())
    counts = manifest.counts()
    second = ingest(manifest, FixtureSource())
    assert first["INDEXED"] == 2 and first["WAITING_TRANSCRIPT"] == 1
    assert second["INDEXED"] == 0 and second["SKIPPED_UNCHANGED"] == 2 and second["chunks_written"] == 0
    assert {k: v for k, v in manifest.counts().items() if k != "ingest_events"} == \
           {k: v for k, v in counts.items() if k != "ingest_events"}
    assert manifest.integrity_problems() == []


def test_changed_transcript_retires_old_one_and_its_chunks(manifest):
    seed(manifest)
    t1, _, _ = index_transcript(manifest, "R1", "PLATFORM_NATIVE", "alpha beta gamma")
    t2, created, _ = index_transcript(manifest, "R1", "PLATFORM_NATIVE", "alpha beta changed")
    assert created and t1 != t2
    assert [r[0] for r in manifest.conn.execute("SELECT transcript_id FROM transcripts WHERE is_current=1")] == [t2]
    assert manifest.conn.execute("SELECT COUNT(*) FROM chunks WHERE transcript_id=?", (t1,)).fetchone()[0] == 0
    assert manifest.integrity_problems() == []


def test_raw_and_normalized_text_are_both_kept_with_hashes(manifest):
    seed(manifest)
    manifest.save_transcript("R1", "PLATFORM_NATIVE", "Hello   \r\nworld\r\n")
    row = manifest.conn.execute("SELECT raw_text, normalized_text, source_sha256, normalized_sha256 FROM transcripts").fetchone()
    assert row["raw_text"] == "Hello   \r\nworld\r\n" and row["normalized_text"] == "Hello\nworld"
    assert row["source_sha256"] == fingerprint.sha256_text(row["raw_text"])
    assert row["normalized_sha256"] == fingerprint.sha256_text(row["normalized_text"])


def test_empty_transcript_and_unknown_recording_rejected(manifest):
    seed(manifest)
    with pytest.raises(ValueError):
        manifest.save_transcript("R1", "PLATFORM_NATIVE", "   ")
    with pytest.raises(ValueError):
        manifest.save_transcript("NOPE", "PLATFORM_NATIVE", "text")


def test_origin_values_are_constrained(manifest):
    seed(manifest)
    with pytest.raises(Exception):
        manifest.save_transcript("R1", "NATIVE_PLATFORM", "text")      # v1 spelling is not valid in v2


def test_snapshot_label_resolves_to_newest(manifest):
    manifest.upsert_snapshot("a", 1, "h", "rule", "first15", "2026-10-28T10:00:00Z")
    manifest.upsert_snapshot("b", 1, "h", "rule", "first15", "2026-10-28T11:00:00Z")
    assert manifest.resolve_snapshot("first15") == "b" and manifest.resolve_snapshot("a") == "a"
    assert manifest.resolve_snapshot("nope") is None


# ---- inventory (UC-01, UC-02, UC-03, UC-16) --------------------------------------------------
def _pilot(**mapping_overrides):
    import dataclasses
    p = config.load_pilot()
    return dataclasses.replace(p, gateway_mapping={**p.gateway_mapping, **mapping_overrides})


def test_choose_first_15_distinct_in_order():
    rows = [{"id": f"r{i % 18}"} for i in range(20)]
    chosen = inventory.choose_first_n({"recs": rows}, "recs", "id", 15)
    assert [c["recording_id"] for c in chosen] == [f"r{i}" for i in range(15)]


def test_choose_fails_closed():
    with pytest.raises(ValueError):
        inventory.choose_first_n({"recordings": []}, "wrong", "id")
    with pytest.raises(ValueError):
        inventory.choose_first_n({"recs": [{"x": 1}]}, "recs", "id", 1)
    with pytest.raises(ValueError, match="SOURCE_COVERAGE_FAILURE"):
        inventory.choose_first_n({"recs": [{"id": "a"}]}, "recs", "id", 15)


def test_mapping_unknown_blocks_inventory():
    with pytest.raises(config.ConfigError):
        inventory.require_mapping(_pilot(recording_id_field="UNKNOWN"))
    inventory.require_mapping(config.load_pilot())      # NONE = verified absent passes


class FakeInventoryClient:
    def __init__(self, n=20, meetings=None):
        self.payload = {"recordings": [
            {"recordingId": f"E{i}", "meetingKey": f"M{i % 6}", "duration": 1000 + i, "startTimeinMs": 1_790_000_000_000 + i,
             "isTranscriptGenerated": i % 2 == 0, "isTranscriptionEnabled": True, "isSummaryGenerated": False,
             "downloadUrl": "https://signed.example/secret"} for i in range(n)], "count": n}
        self.meetings = meetings if meetings is not None else {"meetings": [
            {"meetingKey": "M0", "topic": "Weekly sync"}, {"meetingKey": "M1", "topic": "Dup"},
            {"meetingKey": "M1", "topic": "Dup again"}]}
        self.calls = []

    def get_inventory(self):
        self.calls.append("recordings")
        return self.payload

    def get_meetings(self):
        self.calls.append("meetings")
        return self.meetings


def test_live_inventory_freezes_15_sanitized_with_no_media_or_transcript_calls(manifest):
    client = FakeInventoryClient()
    snap, rows, summary = inventory.run(client, manifest, config.load_pilot(), "ORG", label="first15")
    assert client.calls == ["recordings", "meetings"] and summary["selected"] == 15 and summary["label"] == "first15"
    assert [r["recording_id"] for r in rows] == [f"E{i}" for i in range(15)]
    stored = manifest.conn.execute("SELECT * FROM recordings WHERE recording_id='E2'").fetchone()
    assert "signed.example" not in stored["metadata_json"] and "downloadUrl" not in stored["metadata_json"]
    assert (stored["flag_transcript_generated"], stored["flag_transcription_enabled"], stored["flag_summary_generated"]) == (1, 1, 0)
    assert stored["verified_size_bytes"] is None and stored["org_id"] == "ORG"      # size unknown, never guessed
    assert stored["media_status"] == statuses.DISCOVERED and stored["transcript_status"] == "NOT_CHECKED"
    assert manifest.resolve_snapshot("first15") == snap


def test_titles_only_for_unambiguous_meeting_keys(manifest):
    inventory.run(FakeInventoryClient(), manifest, config.load_pilot(), "ORG")
    titles = {r["meeting_key"]: r["title"] for r in manifest.conn.execute("SELECT meeting_key, title FROM recordings")}
    assert titles["M0"] == "Weekly sync"          # appears once in the meetings list
    assert titles["M1"] is None                   # recurring key listed twice: ambiguous, no title
    assert titles["M3"] is None                   # key absent from the meetings list


def test_reinventory_is_idempotent_and_preserves_state(manifest):
    inventory.run(FakeInventoryClient(), manifest, config.load_pilot(), "ORG", label="first15")
    manifest.set_recording_status("E1", media_status=statuses.MEDIA_DOWNLOADED, video_sha256="x")
    inventory.run(FakeInventoryClient(), manifest, config.load_pilot(), "ORG", label="first15")
    assert manifest.conn.execute("SELECT COUNT(*) FROM recordings").fetchone()[0] == 15
    row = manifest.recording("E1")
    assert row["media_status"] == statuses.MEDIA_DOWNLOADED and row["video_sha256"] == "x"


def test_live_inventory_fails_closed_with_too_few_or_wrong_shape(manifest):
    with pytest.raises(ValueError):
        inventory.run(FakeInventoryClient(n=10), manifest, config.load_pilot(), "ORG")
    bad = FakeInventoryClient()
    bad.payload = {"items": []}
    with pytest.raises(ValueError):
        inventory.run(bad, manifest, config.load_pilot(), "ORG")


def test_meetings_failure_does_not_break_inventory(manifest):
    class Boom(FakeInventoryClient):
        def get_meetings(self):
            raise GatewayError("UPSTREAM_ERROR", "x", 503)
    assert inventory.run(Boom(), manifest, config.load_pilot(), "ORG")[2]["selected"] == 15


# ---- config ----------------------------------------------------------------------------------
LEGACY = ["MEETING_CLIENT_ID", "MEETING_CLIENT_SECRET", "MEETING_AUTH_TOKEN_URL", "MEETING_AUTH_AUDIENCE"]


def test_pilot_yaml_loads_and_validates():
    p = config.load_pilot()
    assert p.download_request_bytes == 4 * 1024 * 1024 and p.external_llm_enabled is False and p.size_probe_bytes == 1024


def test_missing_env_names_variables_not_values(monkeypatch):
    for n in list(config.GATEWAY_ENV) + LEGACY:
        monkeypatch.delenv(n, raising=False)
    with pytest.raises(config.ConfigError) as e:
        config.gateway_env()
    assert "OAUTH_CLIENT_SECRET" in str(e.value) and "MEDIA" not in str(e.value)


def test_v2_names_and_legacy_aliases_both_work(monkeypatch):
    for n in list(config.GATEWAY_ENV) + LEGACY:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("MEETING_GATEWAY_URL", "https://gw.example")
    monkeypatch.setenv("MEETING_ORG_ID", "1")
    monkeypatch.setenv("MEETING_CLIENT_ID", "legacy-id")
    monkeypatch.setenv("MEETING_CLIENT_SECRET", "legacy-secret")
    monkeypatch.setenv("MEETING_AUTH_AUDIENCE", "https://aud.example")
    monkeypatch.setenv("MEETING_AUTH_TOKEN_URL", "https://tenant.example/oauth/token")
    env = config.gateway_env()
    assert env["OAUTH_CLIENT_ID"] == "legacy-id" and env["OAUTH_DOMAIN"] == "tenant.example"
    monkeypatch.setenv("OAUTH_CLIENT_ID", "v2-id")
    assert config.gateway_env()["OAUTH_CLIENT_ID"] == "v2-id"      # v2 name wins
    assert set(config.env_presence()) == set(config.GATEWAY_ENV)


def test_synced_folder_is_flagged():
    assert config.private_dir_problem(Path("C:/Users/x/OneDrive/data"))
    assert config.private_dir_problem(Path("C:/secure/data")) is None


# ---- gateway client (fake HTTP, no network) --------------------------------------------------
class FakeResp:
    def __init__(self, status=206, headers=None, body=b"", json_body=None):
        self.status_code, self.headers, self._body, self._json = status, headers or {}, body, json_body
        self.content = body

    def __enter__(self): return self
    def __exit__(self, *a): return False
    def iter_content(self, chunk_size): yield self._body

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json


class FakeSession:
    trust_env = True

    def __init__(self, resp):
        self.resp, self.posts, self.sent_headers = resp, 0, []

    def post(self, *a, **k):
        self.posts += 1
        return type("T", (), {"status_code": 200, "json": lambda s: {"access_token": "t", "expires_in": 3600}})()

    def get(self, *a, **k):
        self.sent_headers.append(dict(k.get("headers", {})))
        return self.resp


ENV = {"MEETING_GATEWAY_URL": "https://gw.example", "OAUTH_DOMAIN": "t.example", "OAUTH_AUDIENCE": "aud",
       "OAUTH_CLIENT_ID": "id", "OAUTH_CLIENT_SECRET": "secret", "MEETING_ORG_ID": "1"}


def client(resp):
    return MediaGatewayClient(ENV, FakeSession(resp))


def test_valid_206_accepted_and_total_parsed():
    c, sink = client(FakeResp(206, {"Content-Range": "bytes 0-3/10"}, b"abcd")), io.BytesIO()
    assert c.video_range("r1", 0, 3, sink) == 10 and sink.getvalue() == b"abcd"


@pytest.mark.parametrize("resp", [
    FakeResp(200, {}, b"abcd"),                                         # full file instead of range
    FakeResp(206, {}, b"abcd"),                                         # missing Content-Range
    FakeResp(206, {"Content-Range": "bytes 0-4/10"}, b"abcde"),         # wrong end
    FakeResp(206, {"Content-Range": "bytes 0-3/3"}, b"abcd"),           # range exceeds total
    FakeResp(206, {"Content-Range": "bytes 0-3/10"}, b"abc"),           # too few bytes
    FakeResp(206, {"Content-Range": "bytes 0-3/10"}, b"abcde"),         # too many bytes
])
def test_invalid_ranges_rejected(resp):
    with pytest.raises(GatewayError):
        client(resp).video_range("r1", 0, 3, io.BytesIO())


def test_range_above_4mib_refused_before_any_request():
    c = client(FakeResp())
    with pytest.raises(GatewayError):
        c.video_range("r1", 0, 4 * 1024 * 1024, io.BytesIO())
    assert c.requests == 0


def test_no_media_key_header_is_ever_sent():
    c = client(FakeResp(206, {"Content-Range": "bytes 0-3/10"}, b"abcd"))
    c.video_range("r1", 0, 3, io.BytesIO())
    sent = c.session.sent_headers[0]
    assert "X-Media-Key" not in sent and sent["Authorization"] == "Bearer t" and sent["Range"] == "bytes=0-3"


def test_one_token_serves_many_calls_and_403_is_not_retryable():
    c = client(FakeResp(403))
    for _ in range(3):
        with pytest.raises(GatewayError) as e:
            c.get_transcript("r1")
    assert c.token_requests == 1 and e.value.code == "FORBIDDEN" and not e.value.retryable and c.requests == 3


def test_media_recording_unavailable_is_a_source_problem_not_an_auth_problem():
    c = client(FakeResp(404, json_body={"code": "MEDIA_RECORDING_UNAVAILABLE"}))
    with pytest.raises(GatewayError) as e:
        c.get_transcript("r1")
    assert e.value.code == "MEDIA_UNAVAILABLE" and e.value.http_status == 404 and not e.value.retryable
    assert classify(404).code == "NOT_FOUND"


def test_redirects_are_not_followed_and_requests_have_timeouts():
    c = client(FakeResp(206, {"Content-Range": "bytes 0-3/10"}, b"abcd"))
    seen = {}
    orig = c.session.get
    c.session.get = lambda *a, **k: (seen.update(k), orig(*a, **k))[1]
    c.video_range("r1", 0, 3, io.BytesIO())
    assert seen["allow_redirects"] is False and seen["timeout"]
