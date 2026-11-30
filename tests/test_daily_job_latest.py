"""`job --latest N` (ingestion/job.py): only the N most recent listed recordings are considered. Offline, fixture gateway."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from meeting_rag import cli
from meeting_rag.connectors.fixture import FixtureGateway
from meeting_rag.core import config
from meeting_rag.ingestion import job
from meeting_rag.rag.embedding import HashEmbedder
from meeting_rag.storage.manifest import Manifest

T0 = datetime(2026, 11, 2, 6, 0, 0, tzinfo=timezone.utc)
ALL = (1, 2, 3)          # 4 + 21 = 25 synthetic recordings; 005 has no start time; 024 and 025 tie


def run(data_dir, days=ALL, day=0, client=None, **kw):
    kw.setdefault("embedder_factory", HashEmbedder)
    kw.setdefault("index_name", "hash-dummy")
    client = client or FixtureGateway(days=days)
    rec = job.run_job(client, data_dir, config.load_pilot(), "fixture-org", mode="dummy",
                      clock=lambda: T0 + timedelta(days=day), **kw)
    return rec, client


def known(data_dir):
    m = Manifest(data_dir / "state" / "meeting_rag.sqlite")
    try:
        return {r["recording_id"]: r["selection_index"] for r in m.conn.execute("SELECT * FROM recordings")}
    finally:
        m.close()


def test_latest_10_of_25_adds_exactly_10_newest_and_second_run_adds_nothing(tmp_path):
    out, _ = run(tmp_path, latest=10)
    d = out["steps"]["inventory_delta"]
    assert out["exit_code"] == 0 and (d["listed"], d["considered"], d["added"], d["skipped_older"]) == (25, 10, 10, 15)
    expected = {f"DUMMY-REC-{i:03d}" for i in range(16, 26)}        # start times grow with the number
    assert set(known(tmp_path)) == expected
    assert out["steps"]["ingest"]["processed"] == 10 and out["steps"]["embed"]["embedded"] > 0
    again, client = run(tmp_path, latest=10, day=1)
    assert again["steps"]["inventory_delta"]["added"] == 0 and again["steps"]["ingest"]["processed"] == 0
    assert again["steps"]["embed"]["embedded"] == 0 and client.requests == 1 and set(known(tmp_path)) == expected


def test_older_recordings_never_enter_the_manifest(tmp_path):
    run(tmp_path, latest=3)
    ids = set(known(tmp_path))
    assert ids == {"DUMMY-REC-023", "DUMMY-REC-024", "DUMMY-REC-025"}
    assert not ids & {"DUMMY-REC-001", "DUMMY-REC-005", "DUMMY-REC-022"}


def test_ties_keep_list_order_and_are_all_taken_when_room(tmp_path):
    out, _ = run(tmp_path, latest=1)                                # 024 and 025 tie: first in the list wins, deterministic
    assert set(known(tmp_path)) == {"DUMMY-REC-024"} and out["steps"]["inventory_delta"]["skipped_older"] == 24
    out2, _ = run(tmp_path, latest=2, day=1)
    assert set(known(tmp_path)) == {"DUMMY-REC-024", "DUMMY-REC-025"} and out2["steps"]["inventory_delta"]["added"] == 1


def test_missing_start_time_sorts_last_and_is_counted(tmp_path):
    out, _ = run(tmp_path, latest=25)
    d = out["steps"]["inventory_delta"]
    assert d["added"] == 25 and d["listed_without_start_time"] == 1 and d["considered_without_start_time"] == 1
    out2, _ = run(tmp_path / "b", latest=24)
    d2 = out2["steps"]["inventory_delta"]
    assert "DUMMY-REC-005" not in known(tmp_path / "b")             # the undated one is the one left out, and it is counted
    assert (d2["considered"], d2["skipped_older"], d2["listed_without_start_time"], d2["considered_without_start_time"]) == (24, 1, 1, 0)


def test_unusable_start_times_count_as_missing():
    mapping = config.load_pilot().gateway_mapping
    f = mapping["start_time_field"]
    listed = {k: {"metadata": {f: v}} for k, v in [("a", "abc"), ("b", 0), ("c", True), ("d", None), ("e", 5), ("f", "7")]}
    ids, counts = job.select_latest(listed, mapping, 3)
    assert ids == ["f", "e", "a"] and counts["considered_without_start_time"] == 1 and counts["listed_without_start_time"] == 4


def test_combines_with_simulate_new_day_by_day(tmp_path):
    out, _ = run(tmp_path, days=(1,), latest=10)
    assert out["steps"]["inventory_delta"]["added"] == 3
    out2, _ = run(tmp_path, days=(1, 2), latest=10, day=1)          # CLI --simulate-new = days (1, 2)
    d = out2["steps"]["inventory_delta"]
    assert (d["listed"], d["added"], d["already_known"], d["skipped_older"]) == (4, 1, 3, 0)


def test_combines_with_max_videos_zero_downloads_nothing(tmp_path):
    out, client = run(tmp_path, latest=5, max_videos=0)
    assert out["exit_code"] == 0 and out["steps"]["inventory_delta"]["added"] == 5
    assert out["requests"] == client.requests == 1 + 5 * 2          # list + (size probe, transcript) per recording; no media


@pytest.mark.parametrize("bad", [0, -1, 101, True, 2.5, "10"])
def test_run_job_rejects_bad_latest(tmp_path, bad):
    with pytest.raises(ValueError):
        run(tmp_path, latest=bad)
    assert not (tmp_path / "runs").exists()


def test_cli_validates_latest(tmp_path, capsys):
    for bad in ("0", "101", "-3"):
        assert cli.main(["job", "--mode", "dummy", "--data-dir", str(tmp_path), "--latest", bad]) == job.EXIT_CONFIG
    assert not (tmp_path / "runs").exists()
    capsys.readouterr()
    assert cli.main(["job", "--mode", "dummy", "--data-dir", str(tmp_path), "--simulate-many", "--latest", "10"]) == 0
    assert len(known(tmp_path)) == 10


def test_frozen_first15_rows_never_move_with_latest(tmp_path):
    m = Manifest(tmp_path / "state" / "meeting_rag.sqlite")
    m.upsert_snapshot("snap-old", 1, "h", "test", "first15")
    m.upsert_recording("OLD-1", "fixture-org", "snap-old", 0, {})
    m.close()
    run(tmp_path, latest=10)
    after = known(tmp_path)
    assert after["OLD-1"] == 0 and len(after) == 11
    assert all(v >= 100 for k, v in after.items() if k != "OLD-1") and len(set(after.values())) == 11


def test_run_record_shows_latest_and_counts(tmp_path):
    out, _ = run(tmp_path, latest=10)
    path = next((tmp_path / "runs").glob("job-*.json"))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["latest"] == 10 and saved["latest_counts"] == {
        "listed": 25, "listed_without_start_time": 1, "considered": 10, "considered_without_start_time": 0, "skipped_older": 15}
    assert saved["steps"]["inventory_delta"]["skipped_older"] == 15 and "DUMMY-REC" not in path.read_text(encoding="utf-8")
    plain, _ = run(tmp_path / "plain", days=(1,), all_records=True)          # changed: no cap now needs the explicit --all
    assert plain["latest"] is None and plain["all"] is True and "skipped_older" not in plain["steps"]["inventory_delta"]


def test_dry_run_with_latest_counts_only_the_considered(tmp_path):
    out, _ = run(tmp_path, latest=10, dry_run=True)
    d = out["steps"]["inventory_delta"]
    assert (d["listed"], d["would_add"], d["skipped_older"]) == (25, 10, 15) and not (tmp_path / "state").exists()


# ---- default max-records = 10, --all opt-out ------------------------------------------------------
def test_bare_run_adds_only_the_10_newest_of_25_and_records_the_default(tmp_path):
    out, _ = run(tmp_path)
    assert len(known(tmp_path)) == 10 and out["latest"] == 10 and out["all"] is False
    assert out["steps"]["inventory_delta"]["added"] == 10 and out["steps"]["inventory_delta"]["skipped_older"] == 15


def test_all_removes_the_cap_and_is_recorded(tmp_path):
    out, _ = run(tmp_path, all_records=True)
    assert len(known(tmp_path)) == 25 and out["latest"] is None and out["all"] is True


def test_all_with_latest_fails_closed(tmp_path, capsys):
    with pytest.raises(ValueError):
        run(tmp_path, latest=5, all_records=True)
    with pytest.raises(SystemExit) as exc:                                   # argparse mutually exclusive group
        cli.main(["job", "--mode", "dummy", "--data-dir", str(tmp_path), "--all", "--latest", "5"])
    assert exc.value.code == 2
    assert cli.main(["job", "--mode", "dummy", "--data-dir", str(tmp_path), "--simulate-many", "--all"]) == 0
    assert len(known(tmp_path)) > 10                                         # --simulate-many lists more than the default cap
    assert cli.main(["job", "--mode", "dummy", "--data-dir", str(tmp_path / "d"), "--simulate-many"]) == 0
    assert len(known(tmp_path / "d")) == 10                                  # bare CLI run: default 10
