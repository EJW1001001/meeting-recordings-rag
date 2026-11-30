"""Offline tests (pilot specification): bounded resumable download (UC-06/07/08), status classification (UC-05, UC-11),
transcript routing (UC-09/10), batch ingest/report (UC-15/16/20). Fake gateway, no network."""
import dataclasses
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.ingestion import batch, downloader, inventory  # noqa: E402
from meeting_rag.core import config, statuses  # noqa: E402
from meeting_rag.core.errors import GatewayError  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from meeting_rag.ingestion.transcript import NoAudio, NoSpeech, fetch_native, process_transcript, run_asr  # noqa: E402

C = 4 * 1024 * 1024
RID, ORG = "REC-1", "ORG"
FIXTURE_MP4 = Path(__file__).resolve().parents[1] / "fixtures" / "asr_eval" / "en_onboarding_meeting.mp4"


def make_blob(size):
    head = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    return head + bytes((i * 7) % 251 for i in range(size - len(head)))


class FakeGateway:
    """In-memory video_range / get_transcript with failure injection and request counting."""

    def __init__(self, blobs=None, transcripts=None, video_errors=None, fail_once=None, change_total_after=None,
                 tamper_first_bytes=False):
        self.blobs, self.transcripts = blobs or {}, transcripts or {}
        self.video_errors, self.fail_once = video_errors or {}, dict(fail_once or {})
        self.change_total_after, self.tamper = change_total_after, tamper_first_bytes
        self.log, self.requests, self.transcript_calls = [], 0, 0

    def video_range(self, rid, lo, hi, sink):
        if hi - lo + 1 > C:
            raise GatewayError("RANGE_INVALID", "too large")
        self.requests += 1
        self.log.append((rid, lo, hi))
        if rid in self.video_errors:
            raise self.video_errors[rid]
        if (rid, lo) in self.fail_once:
            raise self.fail_once.pop((rid, lo))
        blob = self.blobs[rid]
        data = bytearray(blob[lo:hi + 1])
        if self.tamper and lo < 100:
            data[0] ^= 0xFF
        sink.write(bytes(data))
        total = len(blob)
        if self.change_total_after is not None and len(self.log) > self.change_total_after:
            total += 1
        return total

    def get_transcript(self, rid):
        self.requests += 1
        self.transcript_calls += 1
        value = self.transcripts.get(rid, GatewayError("NOT_FOUND", "x", 404))
        if isinstance(value, GatewayError):
            raise value
        return value


@pytest.fixture(autouse=True)
def fast_container_check(monkeypatch, request):
    """Fake blobs are not decodable MP4s: use the ftyp-only result unless a test needs the real check."""
    if "real_container" not in request.keywords:
        monkeypatch.setattr(downloader, "container_check", lambda path: "FTYP_ONLY")


@pytest.fixture
def env(tmp_path):
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "test", "first15")
    m.upsert_recording(RID, ORG, "s", 0, {})
    yield m, tmp_path
    m.close()


def pilot(**kw):
    return dataclasses.replace(config.load_pilot(), **kw)


def add_recordings(m, n):
    for i in range(1, n):
        m.upsert_recording(f"REC-{i + 1}", ORG, "s", i, {})


def chunk_log(gw):
    return [(lo, hi) for _, lo, hi in gw.log if hi - lo + 1 > 1024 or lo > 0]


# ---- UC-06 bounded transfer --------------------------------------------------------------------
def test_uc06_9mib_plus_1_uses_three_exact_ranges_hashes_and_org_paths(env):
    m, root = env
    blob = make_blob(9 * 1024 * 1024 + 1)
    gw = FakeGateway({RID: blob})
    res = downloader.download(gw, m, RID, pilot(), root, sleep=lambda s: None)
    assert res["status"] == "DOWNLOADED" and res["sha256"] == hashlib.sha256(blob).hexdigest()
    assert [(lo, hi) for lo, hi in chunk_log(gw)] == [(0, C - 1), (C, 2 * C - 1), (2 * C, 9 * 1024 * 1024)]
    assert gw.log[0] == (RID, 0, 1023) and all(hi - lo + 1 <= C for _, lo, hi in gw.log)   # size probe first
    final = root / "bronze" / "videos" / ORG / f"{RID}.mp4"
    assert final.read_bytes() == blob
    ranges = m.chunk_ranges(RID)
    assert [(r["start_byte"], r["end_byte"]) for r in ranges] == [(0, C - 1), (C, 2 * C - 1), (2 * C, 9 * 1024 * 1024)]
    assert ranges[0]["chunk_sha256"] == hashlib.sha256(blob[:C]).hexdigest()
    row = m.recording(RID)
    assert (row["media_status"], row["source_consistency"], row["verified_size_bytes"]) == \
           (statuses.MEDIA_DOWNLOADED, "BEST_EFFORT_UNVERSIONED", len(blob))
    manifest_json = json.loads((root / "bronze" / "manifests" / ORG / f"{RID}.json").read_text())
    assert manifest_json["source_version_status"] == "BEST_EFFORT_UNVERSIONED" and manifest_json["container_check"]
    assert not list((root / "bronze" / "partial").rglob("*.*"))        # no .part/.chunk left behind


def test_uc15_second_run_does_not_download_again(env):
    m, root = env
    gw = FakeGateway({RID: make_blob(2 * 1024 * 1024)})
    downloader.download(gw, m, RID, pilot(), root)
    n = len(gw.log)
    assert downloader.download(gw, m, RID, pilot(), root)["status"] == "ALREADY_DOWNLOADED" and len(gw.log) == n


# ---- UC-08 after the download: the gateway's total no longer matches ----------------------------
def test_uc08_recheck_flags_a_downloaded_video_whose_size_changed_and_keeps_the_file(env):
    m, root = env
    blob = make_blob(2 * 1024 * 1024)
    gw = FakeGateway({RID: blob})
    downloader.download(gw, m, RID, pilot(), root, sleep=lambda s: None)
    assert inventory.recheck_sources(gw, m, pilot(), sleep=lambda s: None) == \
        {"checked": 1, "unchanged": 1, "changed": 0, "unreachable": 0}
    assert m.recording(RID)["source_consistency"] == "BEST_EFFORT_UNVERSIONED"
    gw.blobs[RID] = blob + b"x"                                           # the source grew
    n = gw.requests
    assert inventory.recheck_sources(gw, m, pilot(), sleep=lambda s: None)["changed"] == 1
    assert gw.requests == n + 1 and max(hi - lo + 1 for _, lo, hi in gw.log[-1:]) <= C      # one small ranged request, no download
    row = m.recording(RID)
    assert row["source_consistency"] == inventory.SOURCE_CHANGED and row["media_status"] == statuses.MEDIA_DOWNLOADED
    assert (root / "bronze" / "videos" / ORG / f"{RID}.mp4").read_bytes() == blob       # nothing deleted or replaced


def test_uc08_recheck_counts_unreachable_and_changes_nothing(env):
    m, root = env
    gw = FakeGateway({RID: make_blob(1024 * 1024)})
    downloader.download(gw, m, RID, pilot(), root, sleep=lambda s: None)
    gw.video_errors[RID] = GatewayError("BAD_GATEWAY", "x", 502)
    assert inventory.recheck_sources(gw, m, pilot(), sleep=lambda s: None) == \
        {"checked": 0, "unchanged": 0, "changed": 0, "unreachable": 1}
    assert m.recording(RID)["source_consistency"] == "BEST_EFFORT_UNVERSIONED"


# ---- UC-07 interruption and resume ----------------------------------------------------------------
def interrupted(env, blob, at, **kw):
    m, root = env
    gw = FakeGateway({RID: blob}, fail_once={(RID, at): GatewayError("UPSTREAM_ERROR", "boom", 502)}, **kw)
    first = downloader.download(gw, m, RID, pilot(retry_limit=0), root, sleep=lambda s: None)
    return m, root, gw, first


def test_uc07_failure_keeps_checkpoint_and_resume_requests_only_missing_ranges(env):
    blob = make_blob(3 * C + 5)
    m, root, gw, first = interrupted(env, blob, 2 * C)
    assert first["status"] == statuses.RETRYABLE_ERROR and first["next_offset"] == 2 * C
    assert (root / "bronze" / "partial" / ORG / f"{RID}.mp4.part").stat().st_size == 2 * C
    assert m.get_job(RID, "VIDEO_DOWNLOAD")["next_offset"] == 2 * C and len(m.chunk_ranges(RID)) == 2
    before = len(gw.log)
    assert downloader.download(gw, m, RID, pilot(), root, sleep=lambda s: None)["status"] == "DOWNLOADED"
    resumed = gw.log[before:]
    assert min(lo for _, lo, _ in resumed) >= 2 * C - 1024                  # never re-requests committed ranges
    assert (root / "bronze" / "videos" / ORG / f"{RID}.mp4").read_bytes() == blob
    assert len(m.chunk_ranges(RID)) == 4


def test_retry_after_is_honored(env):
    m, root = env
    gw = FakeGateway({RID: make_blob(C + 10)}, fail_once={(RID, C): GatewayError("RATE_LIMITED", "slow", 429, "3")})
    sleeps = []
    assert downloader.download(gw, m, RID, pilot(), root, sleep=sleeps.append)["status"] == "DOWNLOADED"
    assert sleeps == [3.0]


def test_crash_after_append_before_checkpoint_never_double_appends(env):
    blob = make_blob(3 * C + 100)
    m, root, gw, _ = interrupted(env, blob, 2 * C)
    part = root / "bronze" / "partial" / ORG / f"{RID}.mp4.part"
    with part.open("ab") as f:
        f.write(blob[2 * C:3 * C])                                         # appended, but checkpoint never written
    assert downloader.download(gw, m, RID, pilot(), root)["status"] == "DOWNLOADED"
    assert (root / "bronze" / "videos" / ORG / f"{RID}.mp4").read_bytes() == blob


def test_torn_trailing_bytes_are_truncated_on_restart(env):
    blob = make_blob(2 * C + 100)
    m, root, gw, _ = interrupted(env, blob, C)
    with (root / "bronze" / "partial" / ORG / f"{RID}.mp4.part").open("ab") as f:
        f.write(b"garbage-from-a-crash")
    assert downloader.download(gw, m, RID, pilot(), root)["status"] == "DOWNLOADED"
    assert (root / "bronze" / "videos" / ORG / f"{RID}.mp4").read_bytes() == blob


# ---- UC-08 corrupted source / changed size -> quarantine ---------------------------------------------
def test_size_change_between_chunks_quarantines(env):
    m, root = env
    res = downloader.download(FakeGateway({RID: make_blob(3 * C)}, change_total_after=2), m, RID, pilot(), root,
                              sleep=lambda s: None)
    assert res["status"] == statuses.SOURCE_INTEGRITY_ERROR
    assert (root / "quarantine" / ORG / f"{RID}.mp4.part").exists()
    assert not (root / "bronze" / "videos" / ORG / f"{RID}.mp4").exists()
    assert m.recording(RID)["media_status"] == statuses.SOURCE_INTEGRITY_ERROR and m.chunk_ranges(RID) == []


def test_resume_detects_changed_source_bytes_in_overlap(env):
    blob = make_blob(2 * C + 10)
    m, root, gw, _ = interrupted(env, blob, C)
    changed = bytearray(blob)
    changed[C - 10] ^= 0xFF
    res = downloader.download(FakeGateway({RID: bytes(changed)}), m, RID, pilot(), root)
    assert res["status"] == statuses.SOURCE_INTEGRITY_ERROR and res["error_code"] == "SOURCE_CHANGED_SUSPECTED"


def test_resume_detects_corruption_of_last_committed_chunk(env):
    blob = make_blob(2 * C + 10)
    m, root, gw, _ = interrupted(env, blob, C)
    part = root / "bronze" / "partial" / ORG / f"{RID}.mp4.part"
    raw = bytearray(part.read_bytes())
    raw[100] ^= 0xFF                                                       # far from the overlap window
    part.write_bytes(bytes(raw))
    res = downloader.download(gw, m, RID, pilot(), root)
    assert res["status"] == statuses.SOURCE_INTEGRITY_ERROR and res["error_code"] == "LAST_CHUNK_HASH_MISMATCH"


def test_part_shorter_than_checkpoint_is_quarantined(env):
    blob = make_blob(2 * C + 10)
    m, root, gw, _ = interrupted(env, blob, C)
    part = root / "bronze" / "partial" / ORG / f"{RID}.mp4.part"
    part.write_bytes(part.read_bytes()[:C - 5])
    assert downloader.download(gw, m, RID, pilot(), root)["error_code"] == "PART_SHORTER_THAN_CHECKPOINT"


def test_non_mp4_is_never_published(env, monkeypatch):
    m, root = env
    monkeypatch.undo()                                                    # use the real container check
    res = downloader.download(FakeGateway({RID: b"\x00\x00\x00\x18ftypmp42" + b"x" * 5000}), m, RID, pilot(), root)   # ftyp ok, not decodable
    assert res["status"] == statuses.SOURCE_INTEGRITY_ERROR and res["error_code"] == "NOT_A_READABLE_MP4"
    assert not (root / "bronze" / "videos" / ORG / f"{RID}.mp4").exists()


@pytest.mark.real_container
@pytest.mark.skipif(not FIXTURE_MP4.exists(), reason="fixture video missing")
def test_real_mp4_passes_the_ffmpeg_container_check(env):
    m, root = env
    blob = FIXTURE_MP4.read_bytes()
    res = downloader.download(FakeGateway({RID: blob}), m, RID, pilot(), root)
    assert res["status"] == "DOWNLOADED" and res["container_check"] in ("OK_FFMPEG", "FTYP_ONLY")
    assert res["sha256"] == hashlib.sha256(blob).hexdigest()


# ---- UC-05 source inconsistency, policy and budgets ---------------------------------------------------
@pytest.mark.parametrize("err,status,retries", [
    (GatewayError("FORBIDDEN", "no", 403), statuses.ACCESS_DENIED, 1),
    (GatewayError("MEDIA_UNAVAILABLE", "x", 404), statuses.MEDIA_UNAVAILABLE, 1),
    (GatewayError("UNAUTHORIZED", "x", 401), statuses.AUTH_FAILED, 1),
])
def test_failures_are_classified_saved_nothing_and_not_retried(env, err, status, retries):
    m, root = env
    gw = FakeGateway(video_errors={RID: err})
    res = downloader.download(gw, m, RID, pilot(), root)
    assert res["status"] == status and len(gw.log) == retries
    assert not any((root / "bronze").rglob("*.mp4")) and m.recording(RID)["media_status"] == status


def test_too_large_and_low_disk_are_refused_after_the_probe(env):
    m, root = env
    gw = FakeGateway({RID: make_blob(3 * 1024 * 1024)})
    assert downloader.download(gw, m, RID, pilot(max_single_video_mib=2), root)["status"] == "SKIPPED_TOO_LARGE"
    assert len(gw.log) == 1 and m.recording(RID)["verified_size_bytes"] == 3 * 1024 * 1024
    gw2 = FakeGateway({RID: make_blob(3 * 1024 * 1024)})
    res = downloader.download(gw2, m, RID, pilot(), root, disk_free=lambda d: 1024)
    assert res["status"] == "SKIPPED_INSUFFICIENT_DISK" and len(gw2.log) == 1


def test_unknown_recording_is_refused(env):
    m, root = env
    with pytest.raises(ValueError):
        downloader.download(FakeGateway(), m, "NOPE", pilot(), root)


# ---- statuses (v2 section 4.2) ------------------------------------------------------------------------
def test_media_and_transcript_error_classification():
    ge = GatewayError
    assert statuses.media_status(ge("NOT_FOUND", "x", 404)) == statuses.MEDIA_UNAVAILABLE
    assert statuses.media_status(ge("RATE_LIMITED", "x", 429)) == statuses.RETRYABLE_ERROR
    assert statuses.media_status(ge("RANGE_INVALID", "x")) == statuses.SOURCE_INTEGRITY_ERROR
    assert statuses.transcript_status(ge("NOT_FOUND", "x", 404)) == statuses.TRANSCRIPT_UNRESOLVED
    resolved = statuses.MEDIA_RESOLVED
    assert statuses.transcript_status(ge("NOT_FOUND", "x", 404), 404, 0, resolved) == statuses.NATIVE_UNAVAILABLE
    assert statuses.transcript_status(ge("NOT_FOUND", "x", 404), 404, 0, statuses.MEDIA_DOWNLOADED) == statuses.NATIVE_UNAVAILABLE
    assert statuses.transcript_status(ge("NOT_FOUND", "x", 404), 404) == statuses.TRANSCRIPT_UNRESOLVED       # no flag/media evidence
    assert statuses.transcript_status(ge("NOT_FOUND", "x", 404), 404, 1, resolved) == statuses.TRANSCRIPT_UNRESOLVED  # flag says it exists
    assert statuses.transcript_status(ge("NOT_FOUND", "x", 404), 404, None, resolved) == statuses.TRANSCRIPT_UNRESOLVED
    assert statuses.transcript_status(ge("NOT_FOUND", "x", 404), 404, 0, statuses.DISCOVERED) == statuses.TRANSCRIPT_UNRESOLVED
    assert statuses.transcript_status(ge("NOT_FOUND", "x", 404), None, 0, resolved) == statuses.TRANSCRIPT_UNRESOLVED   # mapping UNKNOWN
    assert statuses.transcript_status(ge("MEDIA_UNAVAILABLE", "x", 404), 404, 0, resolved) == statuses.TRANSCRIPT_UNRESOLVED
    assert statuses.transcript_status(ge("FORBIDDEN", "x", 403), 403) == statuses.ACCESS_DENIED


# ---- transcript routing (UC-09/10/11) --------------------------------------------------------------------
def asr_ok(row):
    return {"text": "spoken words here", "segments": [{"start_ms": 0, "end_ms": 900, "text": "spoken words here"}],
            "language": "en", "model_name": "fake"}


class CountingAsr:
    def __init__(self, fn=asr_ok):
        self.fn, self.calls = fn, 0

    def __call__(self, row):
        self.calls += 1
        return self.fn(row)


def with_video(m, flag=0):
    m.upsert_recording(RID, ORG, "s", 0, {}, flag_transcript_generated=flag)
    m.set_recording_status(RID, media_status=statuses.MEDIA_DOWNLOADED, video_path="x")


def test_uc09_native_text_is_stored_and_asr_not_called(env):
    m, _ = env
    asr = CountingAsr()
    out = process_transcript(FakeGateway(transcripts={RID: "Native words about milestones."}), m, RID, pilot(), asr)
    assert out["status"] == statuses.NATIVE_AVAILABLE and asr.calls == 0
    assert m.conn.execute("SELECT origin FROM transcripts WHERE is_current=1").fetchone()[0] == "PLATFORM_NATIVE"
    assert m.conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 0          # no timestamps invented


@pytest.mark.parametrize("err,status", [
    (GatewayError("UNAUTHORIZED", "x", 401), statuses.AUTH_FAILED),
    (GatewayError("FORBIDDEN", "x", 403), statuses.ACCESS_DENIED),
    (GatewayError("RATE_LIMITED", "x", 429), statuses.RETRYABLE_ERROR),
    (GatewayError("UPSTREAM_ERROR", "x", 503), statuses.RETRYABLE_ERROR),
    (GatewayError("NOT_FOUND", "x", 404), statuses.TRANSCRIPT_UNRESOLVED),            # mapping UNKNOWN: never "missing"
    (GatewayError("MEDIA_UNAVAILABLE", "x", 404), statuses.TRANSCRIPT_UNRESOLVED),
])
def test_uc11_failures_never_trigger_asr(env, err, status):
    m, _ = env
    with_video(m)
    asr = CountingAsr()
    out = process_transcript(FakeGateway(transcripts={RID: err}), m, RID, pilot(transcript_missing_http="UNKNOWN"), asr)
    assert out["status"] == status and asr.calls == 0 and m.conn.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0] == 0


def test_media_resolution_404_is_not_missing_even_if_404_is_configured_as_missing(env):
    m, _ = env
    with_video(m)
    asr = CountingAsr()
    gw = FakeGateway(transcripts={RID: GatewayError("MEDIA_UNAVAILABLE", "x", 404)})
    assert process_transcript(gw, m, RID, pilot(transcript_missing_http=404), asr)["status"] == statuses.TRANSCRIPT_UNRESOLVED
    assert asr.calls == 0


def test_uc10_verified_missing_plus_video_runs_asr_with_segments(env):
    m, _ = env
    with_video(m)
    gw = FakeGateway(transcripts={RID: GatewayError("NOT_FOUND", "x", 404)})
    out = process_transcript(gw, m, RID, pilot(transcript_missing_http=404), asr_ok)
    assert out == {"status": statuses.ASR_AVAILABLE, "origin": "LOCAL_ASR"}
    row = m.conn.execute("SELECT origin, asr_model FROM transcripts WHERE is_current=1").fetchone()
    assert tuple(row) == ("LOCAL_ASR", "fake")
    assert m.conn.execute("SELECT end_ms FROM segments").fetchone()[0] == 900 and m.conn.execute("SELECT end_ms FROM chunks").fetchone()[0] == 900


def test_verified_missing_without_video_waits(env):
    m, _ = env
    m.upsert_recording(RID, ORG, "s", 0, {}, flag_transcript_generated=0)
    m.set_recording_status(RID, media_status=statuses.MEDIA_RESOLVED)
    gw = FakeGateway(transcripts={RID: GatewayError("NOT_FOUND", "x", 404)})
    assert fetch_native(gw, m, RID, pilot(transcript_missing_http=404))["status"] == statuses.NATIVE_UNAVAILABLE
    assert run_asr(m, RID, asr_ok, pilot())["status"] == statuses.WAITING_FOR_VIDEO


@pytest.mark.parametrize("exc,status", [(NoAudio, statuses.ASR_NOT_ELIGIBLE), (NoSpeech, statuses.ASR_NOT_ELIGIBLE),
                                        (RuntimeError, statuses.ASR_FAILED)])
def test_uc11_asr_outcomes_never_invent_a_transcript(env, exc, status):
    m, _ = env
    with_video(m)
    m.set_recording_status(RID, transcript_status=statuses.NATIVE_UNAVAILABLE)

    def broken(row):
        raise exc()
    assert run_asr(m, RID, broken, pilot())["status"] == status
    assert m.conn.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0] == 0


def test_asr_refuses_when_a_native_transcript_exists(env):
    m, _ = env
    with_video(m)
    fetch_native(FakeGateway(transcripts={RID: "native text"}), m, RID, pilot())
    asr = CountingAsr()
    assert run_asr(m, RID, asr, pilot())["status"] == "ASR_SKIPPED" and asr.calls == 0


def test_empty_native_body_is_unresolved_not_missing(env):
    m, _ = env
    assert fetch_native(FakeGateway(transcripts={RID: "   "}), m, RID, pilot(transcript_missing_http=404))["status"] == \
           statuses.TRANSCRIPT_UNRESOLVED


def test_transcript_step_is_idempotent(env):
    m, _ = env
    gw = FakeGateway(transcripts={RID: "Same native text twice."})
    fetch_native(gw, m, RID, pilot())
    before = m.counts()
    again = fetch_native(gw, m, RID, pilot())
    assert again["skipped"] is True and gw.transcript_calls == 1 and m.counts() == before and m.integrity_problems() == []


# ---- batch: probe / ingest / failure isolation / budget / idempotency / report ---------------------------
def cohort_env(tmp_path, n=4):
    m = Manifest(":memory:")
    m.upsert_snapshot("s", n, "h", "test", "first15")
    for i in range(n):
        m.upsert_recording(f"REC-{i + 1}", ORG, "s", i, {"start_time": 1_790_000_000_000 + i, "duration": 1000},
                           flag_transcript_generated=1)
    return m


def blobs(n, size=300 * 1024):
    return {f"REC-{i + 1}": make_blob(size + i) for i in range(n)}


def test_dry_run_only_probes_sizes(tmp_path):
    m = cohort_env(tmp_path)
    gw = FakeGateway(blobs(4), transcripts={"REC-1": "text"})
    out = batch.ingest(gw, m, pilot(), "first15", dry_run=True, root=tmp_path, sleep=lambda s: None)
    assert out["probe"] == {statuses.MEDIA_RESOLVED: 4} and gw.transcript_calls == 0
    assert all(hi - lo + 1 == 1024 for _, lo, hi in gw.log) and len(gw.log) == 4
    assert out["planned_download_bytes"] == sum(len(b) for b in gw.blobs.values())
    assert m.conn.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0] == 0 and not list(tmp_path.rglob("*.mp4"))


def test_uc16_one_failing_recording_does_not_stop_the_batch(tmp_path):
    m = cohort_env(tmp_path)
    gw = FakeGateway(blobs(4), transcripts={f"REC-{i}": f"native text {i}" for i in range(1, 5)},
                     video_errors={"REC-2": GatewayError("MEDIA_UNAVAILABLE", "x", 404)})
    out = batch.ingest(gw, m, pilot(), "first15", max_videos=4, root=tmp_path, sleep=lambda s: None)
    assert out["videos_downloaded"] == 3 and out["per_recording"]["REC-2"]["video"] == "SKIPPED_" + statuses.MEDIA_UNAVAILABLE   # found by the early size probe
    assert m.recording("REC-2")["media_status"] == statuses.MEDIA_UNAVAILABLE
    assert [m.recording(f"REC-{i}")["media_status"] for i in (1, 3, 4)] == [statuses.MEDIA_DOWNLOADED] * 3


def test_exceptions_are_isolated_per_recording(tmp_path):
    m = cohort_env(tmp_path)
    gw = FakeGateway(blobs(4))
    gw.get_transcript = lambda rid: (_ for _ in ()).throw(RuntimeError("boom")) if rid == "REC-1" else "ok text"
    out = batch.ingest(gw, m, pilot(), "first15", root=tmp_path, sleep=lambda s: None)
    assert out["per_recording"]["REC-1"] == {"error": "RuntimeError"}
    assert out["per_recording"]["REC-2"]["transcript"] == statuses.NATIVE_AVAILABLE


def test_max_videos_and_total_budget_are_never_exceeded(tmp_path):
    m = cohort_env(tmp_path)
    gw = FakeGateway(blobs(4, size=600 * 1024))
    out = batch.ingest(gw, m, pilot(max_total_download_mib=1, max_single_video_mib=1), "first15", max_videos=4,
                       root=tmp_path, sleep=lambda s: None)
    assert out["videos_downloaded"] == 1 and out["bytes_downloaded"] <= 1024 * 1024
    assert out["per_recording"]["REC-2"]["video"] == "SKIPPED_TOTAL_BUDGET"
    m2 = cohort_env(tmp_path)
    out2 = batch.ingest(FakeGateway(blobs(4)), m2, pilot(), "first15", max_videos=2, root=tmp_path / "b", sleep=lambda s: None)
    assert out2["videos_downloaded"] == 2


def test_uc15_second_batch_run_creates_nothing_and_verifies_idempotent(tmp_path):
    m = cohort_env(tmp_path)
    gw = FakeGateway(blobs(4), transcripts={f"REC-{i}": f"native text {i} here" for i in range(1, 5)},
                     video_errors={"REC-4": GatewayError("FORBIDDEN", "x", 403)})
    first = batch.ingest(gw, m, pilot(), "first15", max_videos=4, root=tmp_path, sleep=lambda s: None)
    assert batch.verify_idempotency(m)["verified"] is False                       # needs two runs
    second = batch.ingest(gw, m, pilot(), "first15", max_videos=4, root=tmp_path, sleep=lambda s: None)
    assert first["videos_downloaded"] == 3 and second["videos_downloaded"] == 0 and second["bytes_downloaded"] == 0
    assert second["requests"] == 0                                              # known states are not re-requested
    verdict = batch.verify_idempotency(m)
    assert verdict["verified"] is True and verdict["second_run_downloaded_nothing"] is True


def test_batch_runs_asr_only_for_verified_missing_with_local_video(tmp_path):
    m = cohort_env(tmp_path, 2)
    m.upsert_recording("REC-1", ORG, "s", 0, {}, flag_transcript_generated=0)        # source says: no transcript
    gw = FakeGateway(blobs(2), transcripts={"REC-1": GatewayError("NOT_FOUND", "x", 404), "REC-2": "native text here"})
    asr = CountingAsr()
    out = batch.ingest(gw, m, pilot(transcript_missing_http=404), "first15", max_videos=2, root=tmp_path,
                       sleep=lambda s: None, asr=asr)
    assert out["per_recording"]["REC-1"]["asr"] == statuses.ASR_AVAILABLE and "asr" not in out["per_recording"]["REC-2"]
    assert asr.calls == 1


def test_report_is_aggregate_redacted_and_honest(tmp_path):
    m = cohort_env(tmp_path)
    gw = FakeGateway(blobs(4), transcripts={"REC-1": "SECRET MEETING WORDS here"},
                     video_errors={"REC-3": GatewayError("MEDIA_UNAVAILABLE", "x", 404)})
    batch.ingest(gw, m, pilot(), "first15", max_videos=0, root=tmp_path, sleep=lambda s: None)
    summary = batch.report(m, pilot(), "first15", out_dir=tmp_path / "rep")
    assert summary["selected"] == 4 and summary["downloaded_videos"] == 0
    assert summary["live_media_coverage"] == "LIVE_MEDIA_COVERAGE_UNVERIFIED"
    assert summary["source_consistency"] == "BEST_EFFORT_UNVERSIONED" and summary["native_transcripts"] == 1
    text = (tmp_path / "rep" / "pilot_inventory.csv").read_text() + (tmp_path / "rep" / "pilot_run_summary.json").read_text()
    assert "SECRET MEETING WORDS" not in text and "secret" not in text.lower().replace("secret meeting", "")
    header = (tmp_path / "rep" / "pilot_inventory.csv").read_text().splitlines()[0].split(",")
    assert header == batch.CSV_COLUMNS and len(header) == 15


def test_report_flags_downloaded_media_as_verified(tmp_path):
    m = cohort_env(tmp_path, 2)
    batch.ingest(FakeGateway(blobs(2)), m, pilot(), "first15", max_videos=1, root=tmp_path, sleep=lambda s: None)
    summary = batch.report(m, pilot(), "first15", out_dir=tmp_path / "rep")
    assert summary["live_media_coverage"] == "VERIFIED" and summary["downloaded_bytes"] > 0
    assert summary["media_status"][statuses.MEDIA_DOWNLOADED] == 1


def test_reindex_rebuilds_chunks_deterministically(tmp_path):
    m = cohort_env(tmp_path, 1)
    fetch_native(FakeGateway(transcripts={"REC-1": " ".join(f"w{i}" for i in range(800))}), m, "REC-1", pilot())
    before = {r[0] for r in m.conn.execute("SELECT chunk_id FROM chunks")}
    assert batch.reindex(m, pilot(chunk_words=100, overlap_words=20), "first15")["chunks_written"] > 0
    assert {r[0] for r in m.conn.execute("SELECT chunk_id FROM chunks")} != before
    assert m.integrity_problems() == []
    again = batch.reindex(m, pilot(chunk_words=100, overlap_words=20), "first15")
    assert again["chunks_written"] == 0                                         # same window: nothing changes


def test_probe_media_classifies_each_recording_independently(tmp_path):
    m = cohort_env(tmp_path, 3)
    gw = FakeGateway({"REC-1": make_blob(5000), "REC-3": make_blob(6000)},
                     video_errors={"REC-2": GatewayError("MEDIA_UNAVAILABLE", "x", 404)})
    counts = inventory.probe_media(gw, m, ["REC-1", "REC-2", "REC-3"], pilot(), sleep=lambda s: None)
    assert counts == {statuses.MEDIA_RESOLVED: 2, statuses.MEDIA_UNAVAILABLE: 1}
    assert (m.recording("REC-1")["verified_size_bytes"], m.recording("REC-2")["verified_size_bytes"]) == (5000, None)


def test_unknown_snapshot_is_refused(tmp_path):
    with pytest.raises(ValueError):
        batch.report(cohort_env(tmp_path), pilot(), "nope", out_dir=tmp_path)


def test_flag_says_transcript_exists_but_404_stays_unresolved_and_never_runs_asr(env):
    m, _ = env
    with_video(m, flag=1)                                                    # contradiction: flag true, answer 404
    asr = CountingAsr()
    out = process_transcript(FakeGateway(transcripts={RID: GatewayError("NOT_FOUND", "x", 404)}), m, RID,
                             pilot(transcript_missing_http=404), asr)
    assert out["status"] == statuses.TRANSCRIPT_UNRESOLVED and asr.calls == 0


def test_missing_needs_resolvable_media(env):
    m, _ = env
    m.upsert_recording(RID, ORG, "s", 0, {}, flag_transcript_generated=0)    # media still only DISCOVERED
    asr = CountingAsr()
    out = process_transcript(FakeGateway(transcripts={RID: GatewayError("NOT_FOUND", "x", 404)}), m, RID,
                             pilot(transcript_missing_http=404), asr)
    assert out["status"] == statuses.TRANSCRIPT_UNRESOLVED and asr.calls == 0


def test_shipped_pilot_yaml_uses_the_observed_missing_status():
    assert config.load_pilot().transcript_missing_http == 404
