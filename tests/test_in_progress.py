"""Recordings still in progress (listing duration = -1) are not requested; a later refresh with the real duration processes them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.core import config  # noqa: E402
from meeting_rag.ingestion import batch  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402


class CountingClient:
    requests = 0

    def video_range(self, *a, **k):
        self.requests += 1
        raise AssertionError("no request expected")

    def get_transcript(self, *a, **k):
        self.requests += 1
        raise AssertionError("no request expected")


def setup(duration):
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "test", "first15")
    m.upsert_recording("REC-1", "ORG", "s", 0, {"duration": duration})
    return m


def test_is_in_progress_only_for_negative_numbers():
    m = setup(-1)
    assert batch.is_in_progress(m.recording("REC-1"))
    for ok in (0, 1800000, None, "-1"):
        m.close()
        m = setup(ok)
        assert not batch.is_in_progress(m.recording("REC-1"))
    m.close()


def test_ingest_skips_in_progress_without_any_request():
    m, gw = setup(-1), CountingClient()
    out = batch.ingest(gw, m, config.load_pilot(), "first15", max_videos=1)
    assert gw.requests == 0
    assert out["skipped_in_progress"] == 1 and out["per_recording"]["REC-1"] == {"recording": "SKIPPED_IN_PROGRESS"}
    m.close()
