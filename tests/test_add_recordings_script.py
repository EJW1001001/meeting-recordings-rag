"""scripts/add_recordings.py: add chosen recordings next to a frozen cohort without moving it."""
import importlib.util
from pathlib import Path

from test_download_transcript import FakeGateway, blobs, cohort_env, pilot

spec = importlib.util.spec_from_file_location("add_recordings", Path(__file__).resolve().parents[1] / "scripts" / "add_recordings.py")
add_recordings = importlib.util.module_from_spec(spec)
spec.loader.exec_module(add_recordings)


class ListingGateway(FakeGateway):
    """The gateway list now has two NEW recordings on top of the 3 old ones (REC-1..3)."""

    def get_inventory(self):
        self.requests += 1
        ids = ["NEW-1", "NEW-2", "REC-1", "REC-2", "REC-3"]
        return {"recordings": [{"recordingId": i, "meetingKey": "mk" + i, "startTimeinMs": 1_790_000_000_000 + n, "duration": 60000,
                                "isTranscriptGenerated": True, "isTranscriptionEnabled": True, "isSummaryGenerated": False}
                               for n, i in enumerate(ids)], "count": 5}


def gateway():
    b = blobs(3)
    b.update({"NEW-1": b["REC-1"], "NEW-2": b["REC-2"]})
    return ListingGateway(b, transcripts={"NEW-1": "A new native transcript about budgets. " * 20, "NEW-2": "Another one about hiring. " * 20})


def test_new_recordings_are_added_with_their_transcripts_and_the_cohort_does_not_move(tmp_path):
    m = cohort_env(tmp_path, 3)
    before = {r["recording_id"]: (r["snapshot_id"], r["selection_index"]) for r in m.conn.execute("SELECT * FROM recordings")}
    out = add_recordings.add(gateway(), m, pilot(), ["NEW-1", "NEW-2"], "extra", "ORG", sleep=lambda s: None)
    assert out["added"] == 2 and out["already_known"] == 0 and out["not_in_gateway_list"] == 0
    assert set(out["transcripts_now"].values()) == {"NATIVE_AVAILABLE"}
    after = {r["recording_id"]: (r["snapshot_id"], r["selection_index"]) for r in m.conn.execute("SELECT * FROM recordings")}
    assert all(after[k] == v for k, v in before.items())                                  # frozen cohort untouched
    assert min(after["NEW-1"][1], after["NEW-2"][1]) >= add_recordings.FIRST_INDEX          # after the old ones: aliases do not shift
    assert len(m.snapshot_recordings(m.resolve_snapshot("first15"))) == 3 and len(m.snapshot_recordings(m.resolve_snapshot("extra"))) == 2
    assert m.conn.execute("SELECT COUNT(*) FROM transcripts WHERE is_current=1").fetchone()[0] == 2


def test_known_and_unlisted_ids_are_reported_not_re_added(tmp_path):
    m = cohort_env(tmp_path, 3)
    out = add_recordings.add(gateway(), m, pilot(), ["REC-1", "GHOST"], "extra", "ORG", sleep=lambda s: None)
    assert out == {"requested": 2, "added": 0, "already_known": 1, "not_in_gateway_list": 1}
    assert m.resolve_snapshot("extra") is None


def test_it_downloads_no_video(tmp_path):
    m = cohort_env(tmp_path, 3)
    gw = gateway()
    add_recordings.add(gw, m, pilot(), ["NEW-1"], "extra", "ORG", sleep=lambda s: None)
    assert all(hi - lo + 1 <= 1024 for _, lo, hi in gw.log)                                  # only the 1 KiB size probe
