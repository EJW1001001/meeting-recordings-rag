"""Regression tests for the independent review of 2026-10-28 (each test names the finding it pins down)."""
import dataclasses
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.ingestion import asr as asr_module  # noqa: E402
from meeting_rag.ingestion import batch, downloader, inventory  # noqa: E402
from meeting_rag import cli  # noqa: E402
from meeting_rag.core import config, statuses  # noqa: E402
from meeting_rag.rag import keyword as rag  # noqa: E402
from meeting_rag.connectors.media_gateway import MediaGatewayClient  # noqa: E402
from meeting_rag.core.errors import GatewayError  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from meeting_rag.ingestion.pipeline import index_transcript  # noqa: E402
from meeting_rag.ingestion.transcript import NoAudio, run_asr  # noqa: E402
from test_download_transcript import C, CountingAsr, FakeGateway, blobs, cohort_env, make_blob, pilot  # noqa: E402

ORG = "ORG"


@pytest.fixture(autouse=True)
def fast_container_check(monkeypatch):
    monkeypatch.setattr(downloader, "container_check", lambda path: "FTYP_ONLY")


# ---- finding 1: LocalTranscriber must read a real sqlite Row (column is video_path) ------------------------------
def test_local_transcriber_reads_video_path_from_a_real_row(tmp_path, monkeypatch):
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "t")
    m.upsert_recording("R1", ORG, "s", 0, {})
    m.set_recording_status("R1", video_path=str(tmp_path / "v.mp4"))
    seen = {}

    class FakeModel:
        def transcribe(self, path):
            seen["path"] = path
            seg = [{"start": 0.0, "end": 1.5, "text": "hello world"}, {"start": 1.5, "end": 2.0, "text": "  "}]
            return SimpleNamespace(segments=seg, language="en")

    t = asr_module.LocalTranscriber("tiny")
    monkeypatch.setattr(t, "_load", lambda: FakeModel())
    out = t(m.recording("R1"))
    assert seen["path"] == str(tmp_path / "v.mp4")
    assert out["segments"] == [{"start_ms": 0, "end_ms": 1500, "speaker": None, "text": "hello world"}]
    assert out["language"] == "en" and out["model_name"] == "faster-whisper:tiny"
    m.upsert_recording("R2", ORG, "s", 1, {})
    with pytest.raises(NoAudio):
        t(m.recording("R2"))                                   # no local video -> not eligible, not a crash


# ---- finding 2: a transient failure must resume on the next ingest -----------------------------------------------
def test_rerun_after_retryable_failure_resumes_the_download(tmp_path):
    m = cohort_env(tmp_path, 1)
    blob = make_blob(3 * C + 5)
    gw = FakeGateway({"REC-1": blob}, fail_once={("REC-1", 2 * C): GatewayError("UPSTREAM_ERROR", "boom", 503)})
    first = batch.ingest(gw, m, pilot(retry_limit=0), "first15", max_videos=1, root=tmp_path, sleep=lambda s: None)
    assert first["per_recording"]["REC-1"]["video"] == statuses.RETRYABLE_ERROR
    assert m.get_job("REC-1", "VIDEO_DOWNLOAD")["next_offset"] == 2 * C
    before = len(gw.log)
    second = batch.ingest(gw, m, pilot(), "first15", max_videos=1, root=tmp_path, sleep=lambda s: None)
    assert second["videos_downloaded"] == 1
    assert min(lo for _, lo, _ in gw.log[before:]) >= 2 * C - 1024            # resumed, not restarted
    assert (tmp_path / "bronze" / "videos" / ORG / "REC-1.mp4").read_bytes() == blob


def test_auth_failed_is_retried_on_the_next_run(tmp_path):
    m = cohort_env(tmp_path, 1)
    gw = FakeGateway({"REC-1": make_blob(5000)}, video_errors={"REC-1": GatewayError("UNAUTHORIZED", "x", 401)},
                     transcripts={"REC-1": GatewayError("UNAUTHORIZED", "x", 401)})
    batch.ingest(gw, m, pilot(), "first15", max_videos=1, root=tmp_path, sleep=lambda s: None)
    assert m.recording("REC-1")["media_status"] == statuses.AUTH_FAILED
    assert m.recording("REC-1")["transcript_status"] == statuses.AUTH_FAILED
    gw.video_errors.clear()
    gw.transcripts["REC-1"] = "now the credentials work"
    out = batch.ingest(gw, m, pilot(), "first15", max_videos=1, root=tmp_path, sleep=lambda s: None)
    assert out["videos_downloaded"] == 1 and out["per_recording"]["REC-1"]["transcript"] == statuses.NATIVE_AVAILABLE


# ---- finding 8: blocked items are skipped by default and retried only on request -----------------------------------
def test_denied_items_are_retried_only_with_retry_failed(tmp_path):
    m = cohort_env(tmp_path, 1)
    gw = FakeGateway({"REC-1": make_blob(5000)}, video_errors={"REC-1": GatewayError("FORBIDDEN", "x", 403)},
                     transcripts={"REC-1": GatewayError("FORBIDDEN", "x", 403)})
    batch.ingest(gw, m, pilot(), "first15", max_videos=1, root=tmp_path, sleep=lambda s: None)
    gw.video_errors.clear()
    gw.transcripts["REC-1"] = "permission fixed"
    skipped = batch.ingest(gw, m, pilot(), "first15", max_videos=1, root=tmp_path, sleep=lambda s: None)
    assert skipped["videos_downloaded"] == 0 and skipped["per_recording"]["REC-1"]["video"] == "SKIPPED_ACCESS_DENIED"
    retried = batch.ingest(gw, m, pilot(), "first15", max_videos=1, root=tmp_path, sleep=lambda s: None, retry_failed=True)
    assert retried["videos_downloaded"] == 1 and retried["per_recording"]["REC-1"]["transcript"] == statuses.NATIVE_AVAILABLE


# ---- finding 3: probes never downgrade a stored video; interrupted bookkeeping is repaired -------------------------
def test_dry_run_after_download_does_not_force_a_redownload(tmp_path):
    m = cohort_env(tmp_path, 1)
    gw = FakeGateway({"REC-1": make_blob(5 * 1024 * 1024)})
    batch.ingest(gw, m, pilot(), "first15", max_videos=1, root=tmp_path, sleep=lambda s: None)
    final = tmp_path / "bronze" / "videos" / ORG / "REC-1.mp4"
    stamp = final.stat().st_mtime_ns
    n = len(gw.log)
    batch.ingest(gw, m, pilot(), "first15", dry_run=True, root=tmp_path, sleep=lambda s: None)
    assert m.recording("REC-1")["media_status"] == statuses.MEDIA_DOWNLOADED and len(gw.log) == n   # no new request
    third = batch.ingest(gw, m, pilot(), "first15", max_videos=1, root=tmp_path, sleep=lambda s: None)
    assert third["videos_downloaded"] == 0 and len(gw.log) == n and final.stat().st_mtime_ns == stamp


def test_download_repairs_status_when_the_final_file_already_exists(tmp_path):
    m = cohort_env(tmp_path, 1)
    gw = FakeGateway({"REC-1": make_blob(2 * 1024 * 1024)})
    downloader.download(gw, m, "REC-1", pilot(), tmp_path)
    m.set_recording_status("REC-1", media_status=statuses.MEDIA_RESOLVED, video_sha256=None)   # crash / old downgrade
    n = len(gw.log)
    assert downloader.download(gw, m, "REC-1", pilot(), tmp_path)["status"] == "ALREADY_DOWNLOADED"
    row = m.recording("REC-1")
    assert len(gw.log) == n and row["media_status"] == statuses.MEDIA_DOWNLOADED and row["video_sha256"]


# ---- finding 4: the cited excerpt must show the matched terms ------------------------------------------------------
def test_excerpt_is_the_window_with_the_query_terms():
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "t")
    m.upsert_recording("R1", ORG, "s", 0, {})
    body = " ".join(["filler"] * 150) + " the budget approval was delayed again " + " ".join(["more"] * 100)
    index_transcript(m, "R1", "PLATFORM_NATIVE", body)
    ev = rag.answer(m.conn, "budget approval delayed")["evidence"][0]
    assert {"budget", "approval", "delayed"} <= set(ev["excerpt"].split()) and len(ev["excerpt"].split()) <= 60
    stored = m.conn.execute("SELECT body FROM chunks WHERE chunk_id=?", (ev["chunk_id"],)).fetchone()[0]
    assert ev["excerpt"] in stored


# ---- finding 5: never write transcripts/media/exports inside a synced folder -------------------------------------------
@pytest.fixture
def synced(tmp_path, monkeypatch):
    base = tmp_path / "OneDrive" / "data"
    monkeypatch.setattr(config, "DATA_DIR", base)
    monkeypatch.setattr(config, "DB_PATH", base / "state" / "pilot.sqlite")
    monkeypatch.setattr(cli, "_client", lambda: (_ for _ in ()).throw(AssertionError("no client may be created")))
    return base


@pytest.mark.parametrize("argv", [["ingest", "--snapshot", "first15"], ["ingest", "--snapshot", "first15", "--max-videos", "1"],
                                  ["transcribe", "--snapshot", "first15", "--only-verified-missing"]])
def test_commands_that_store_content_refuse_a_synced_folder(synced, argv, capsys):
    assert cli.main(argv) == 2
    assert "synced folder" in capsys.readouterr().err


def test_export_refuses_a_synced_output_path(synced, tmp_path, capsys):
    assert cli.main(["export", "--out", str(tmp_path / "OneDrive" / "chunks.jsonl")]) == 2


def test_dry_run_is_allowed_in_a_synced_folder(synced, monkeypatch):
    monkeypatch.setattr(cli, "_client", lambda: FakeGateway())
    with pytest.raises(ValueError, match="Unknown snapshot"):      # got past the guard and reached the batch code
        cli.main(["ingest", "--snapshot", "first15", "--dry-run"])


# ---- finding 6: caps are enforced while streaming ----------------------------------------------------------------------
class StreamResp:
    def __init__(self, status=200, blocks=0, block=b"x" * 65536, headers=None):
        self.status_code, self.headers, self.blocks, self.block, self.read, self.closed = status, headers or {}, blocks, block, 0, False

    def iter_content(self, chunk_size):
        for _ in range(self.blocks):
            self.read += 1
            yield self.block

    def close(self):
        self.closed = True

    def json(self):
        raise ValueError("no json")


class StreamSession:
    trust_env = True

    def __init__(self, resp=None, exc=None):
        self.resp, self.exc = resp, exc

    def post(self, *a, **k):
        if self.exc and k.get("json"):
            raise self.exc
        return SimpleNamespace(status_code=200, json=lambda: {"access_token": "t", "expires_in": 3600})

    def get(self, *a, **k):
        if self.exc:
            raise self.exc
        return self.resp


ENV = {"MEETING_GATEWAY_URL": "https://gw.example", "OAUTH_DOMAIN": "t.example", "OAUTH_AUDIENCE": "aud",
       "OAUTH_CLIENT_ID": "id", "OAUTH_CLIENT_SECRET": "secret", "MEETING_ORG_ID": "1"}


@pytest.mark.parametrize("method,cap_blocks", [("get_inventory", 32), ("get_meetings", 32), ("get_transcript", 16)])
def test_oversized_bodies_abort_while_streaming(method, cap_blocks):
    resp = StreamResp(blocks=10_000)
    c = MediaGatewayClient(ENV, StreamSession(resp))
    with pytest.raises(GatewayError) as e:
        getattr(c, method)(*(["r1"] if method == "get_transcript" else []))
    assert e.value.code == "BAD_RESPONSE" and resp.read <= cap_blocks + 1 and resp.closed


# ---- finding 7: network failures are transient, never fatal to a batch -----------------------------------------------------
@pytest.mark.parametrize("exc", [requests.ConnectionError("reset"), requests.Timeout("slow"),
                                 requests.exceptions.ChunkedEncodingError("early close")])
def test_network_errors_become_retryable_gateway_errors(exc):
    c = MediaGatewayClient(ENV, StreamSession(exc=exc))
    c._token, c._expires = "t", 10 ** 9                           # skip the token call; test the data routes
    for call in (lambda: c.get_inventory(), lambda: c.get_transcript("r"), lambda: c.video_range("r", 0, 9, io.BytesIO())):
        with pytest.raises(GatewayError) as e:
            call()
        assert e.value.code == "UPSTREAM_ERROR" and e.value.retryable
    c2 = MediaGatewayClient(ENV, StreamSession(exc=exc))
    with pytest.raises(GatewayError) as e:
        c2.token()
    assert e.value.code == "UPSTREAM_ERROR"


def test_mid_stream_close_is_retried_by_the_downloader(tmp_path):
    m = cohort_env(tmp_path, 1)
    gw = FakeGateway({"REC-1": make_blob(C + 10)}, fail_once={("REC-1", C): GatewayError("UPSTREAM_ERROR", "network error", None)})
    assert downloader.download(gw, m, "REC-1", pilot(), tmp_path, sleep=lambda s: None)["status"] == "DOWNLOADED"


def test_one_probe_failure_never_stops_the_probe_loop(tmp_path):
    m = cohort_env(tmp_path, 3)
    gw = FakeGateway({"REC-1": make_blob(5000), "REC-3": make_blob(6000)},
                     video_errors={"REC-2": GatewayError("UPSTREAM_ERROR", "network error")})
    counts = inventory.probe_media(gw, m, ["REC-1", "REC-2", "REC-3"], pilot(), sleep=lambda s: None)
    assert counts == {statuses.MEDIA_RESOLVED: 2, statuses.RETRYABLE_ERROR: 1}


# ---- finding 9: fail-fast config ---------------------------------------------------------------------------------------------
def test_gateway_url_must_be_https_and_domain_must_be_a_host(monkeypatch):
    for name, value in {"MEETING_GATEWAY_URL": "https://gw.example", "OAUTH_DOMAIN": "t.example", "OAUTH_AUDIENCE": "a",
                        "OAUTH_CLIENT_ID": "i", "OAUTH_CLIENT_SECRET": "s", "MEETING_ORG_ID": "1"}.items():
        monkeypatch.setenv(name, value)
    assert config.gateway_env()["MEETING_GATEWAY_URL"] == "https://gw.example"
    monkeypatch.setenv("MEETING_GATEWAY_URL", "http://gw.example")
    with pytest.raises(config.ConfigError, match="https"):
        config.gateway_env()
    monkeypatch.setenv("MEETING_GATEWAY_URL", "https://gw.example")
    monkeypatch.setenv("OAUTH_DOMAIN", "https://t.example/path")
    with pytest.raises(config.ConfigError, match="bare host"):
        config.gateway_env()


# ---- --smallest-first: the first download is the cheapest known recording ------------------------------------------------
def test_smallest_first_downloads_the_smallest_known_recording_first(tmp_path):
    m = cohort_env(tmp_path, 3)
    sizes = {"REC-1": 9000, "REC-2": 4000, "REC-3": 6000}
    gw = FakeGateway({rid: make_blob(n) for rid, n in sizes.items()})
    inventory.probe_media(gw, m, list(sizes), pilot(), sleep=lambda s: None)
    out = batch.ingest(gw, m, pilot(), "first15", max_videos=1, root=tmp_path, sleep=lambda s: None, smallest_first=True)
    assert [r for r, v in out["per_recording"].items() if v.get("video") == "DOWNLOADED"] == ["REC-2"]
    assert list(out["per_recording"])[0] == "REC-2"


# ---- live finding 2026-10-28: a real recording had an audio track that was pure silence ------------------------------------
def test_silent_audio_track_is_not_eligible_and_no_text_is_invented(tmp_path):
    """Whisper hallucinates text on silence when its voice filter is off (32 fake segments on the real file).
    The pilot must report no speech instead of storing invented words."""
    import subprocess
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    pytest.importorskip("faster_whisper")
    video = tmp_path / "silent.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=black:s=64x64:d=6", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "6",
                    "-c:v", "libx264", "-c:a", "aac", "-shortest", str(video)], check=True)
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "t")
    m.upsert_recording("R1", ORG, "s", 0, {}, flag_transcript_generated=0)
    m.set_recording_status("R1", media_status=statuses.MEDIA_DOWNLOADED, video_path=str(video),
                           transcript_status=statuses.NATIVE_UNAVAILABLE)
    try:
        result = run_asr(m, "R1", asr_module.LocalTranscriber("tiny"), pilot())
    except OSError:
        pytest.skip("Whisper model is not available offline")
    assert result["status"] == statuses.ASR_NOT_ELIGIBLE
    assert m.conn.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0] == 0


def test_needs_asr_filter_touches_only_recordings_waiting_for_asr(tmp_path):
    m = cohort_env(tmp_path, 3)
    gw = FakeGateway(blobs(3))
    inventory.probe_media(gw, m, ["REC-1", "REC-2", "REC-3"], pilot(), sleep=lambda s: None)
    m.set_recording_status("REC-1", transcript_status=statuses.NATIVE_AVAILABLE)
    m.set_recording_status("REC-2", transcript_status=statuses.WAITING_FOR_VIDEO)
    m.set_recording_status("REC-3", transcript_status=statuses.TRANSCRIPT_UNRESOLVED)
    asr = CountingAsr()
    out = batch.ingest(gw, m, pilot(), "first15", max_videos=5, root=tmp_path, sleep=lambda s: None, asr=asr,
                       needs_asr_only=True)
    assert list(out["per_recording"]) == ["REC-2"] and out["videos_downloaded"] == 1
    assert out["per_recording"]["REC-2"]["asr"] == statuses.ASR_AVAILABLE and asr.calls == 1
    assert m.recording("REC-1")["media_status"] == statuses.MEDIA_RESOLVED        # untouched
