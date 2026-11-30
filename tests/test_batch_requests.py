"""A repeated batch must not keep asking for things that are known to be unavailable at the source (idempotent AND quiet)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.ingestion import batch  # noqa: E402
from meeting_rag.core import statuses  # noqa: E402
from meeting_rag.core.errors import GatewayError  # noqa: E402
from test_download_transcript import FakeGateway, blobs, cohort_env, pilot  # noqa: E402


def counting_gateway():
    gw = FakeGateway(blobs(3), transcripts={"REC-1": "native text for recording one", "REC-2": GatewayError("MEDIA_UNAVAILABLE", "x", 404),
                                            "REC-3": GatewayError("MEDIA_UNAVAILABLE", "x", 404)},
                     video_errors={"REC-2": GatewayError("MEDIA_UNAVAILABLE", "x", 404), "REC-3": GatewayError("MEDIA_UNAVAILABLE", "x", 404)})
    return gw


def test_second_run_does_not_ask_again_for_unavailable_recordings(tmp_path):
    m = cohort_env(tmp_path, 3)
    gw = counting_gateway()
    batch.ingest(gw, m, pilot(), "first15", max_videos=3, root=tmp_path, sleep=lambda s: None)
    first_requests = gw.requests
    assert m.recording("REC-2")["transcript_status"] == statuses.TRANSCRIPT_UNRESOLVED
    before = gw.requests
    second = batch.ingest(gw, m, pilot(), "first15", max_videos=3, root=tmp_path, sleep=lambda s: None)
    assert second["requests"] == 0 and gw.requests == before          # nothing is requested again
    assert first_requests > 0 and batch.verify_idempotency(m)["verified"] is True


def test_retry_failed_asks_again(tmp_path):
    m = cohort_env(tmp_path, 3)
    gw = counting_gateway()
    batch.ingest(gw, m, pilot(), "first15", max_videos=3, root=tmp_path, sleep=lambda s: None)
    before = gw.requests
    batch.ingest(gw, m, pilot(), "first15", max_videos=3, root=tmp_path, sleep=lambda s: None, retry_failed=True)
    assert gw.requests > before


def test_a_quiet_second_run_says_how_many_it_skipped_and_retry_failed_recovers(tmp_path):
    m = cohort_env(tmp_path, 3)
    gw = counting_gateway()
    batch.ingest(gw, m, pilot(), "first15", max_videos=3, root=tmp_path, sleep=lambda s: None)
    second = batch.ingest(gw, m, pilot(), "first15", max_videos=3, root=tmp_path, sleep=lambda s: None)
    assert second["skipped_known_unavailable"] == 2 and second["requests"] == 0
    assert second["per_recording"]["REC-2"]["transcript"] == "SKIPPED_KNOWN_UNAVAILABLE"
    gw.transcripts["REC-2"] = "now the native transcript exists"              # the source recovers
    third = batch.ingest(gw, m, pilot(), "first15", max_videos=3, root=tmp_path, sleep=lambda s: None, retry_failed=True)
    assert third["skipped_known_unavailable"] == 0 and third["requests"] > 0
    assert m.recording("REC-2")["transcript_status"] != statuses.TRANSCRIPT_UNRESOLVED
