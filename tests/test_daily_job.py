"""Daily ingestion job (src/meeting_rag/ingestion/job.py): offline, fixture gateway, fake clock, no network."""
import dataclasses
import json
from datetime import datetime, timedelta, timezone

import pytest

from meeting_rag import cli
from meeting_rag.connectors.fixture import FixtureGateway
from meeting_rag.core import config
from meeting_rag.core.errors import GatewayError
from meeting_rag.ingestion import job
from meeting_rag.rag.embedding import HashEmbedder
from meeting_rag.storage.manifest import Manifest

T0 = datetime(2026, 11, 2, 6, 0, 0, tzinfo=timezone.utc)


def run(data_dir, days=(1,), clock=lambda: T0, client=None, **kw):
    client = client or FixtureGateway(days=days)
    kw.setdefault("embedder_factory", HashEmbedder)
    kw.setdefault("index_name", "hash-dummy")
    rec = job.run_job(client, data_dir, config.load_pilot(), "fixture-org", mode="dummy", clock=clock, **kw)
    return rec, client


def rows(data_dir):
    m = Manifest(data_dir / "state" / "meeting_rag.sqlite")
    try:
        return {r["recording_id"]: (r["snapshot_id"], r["selection_index"]) for r in m.conn.execute("SELECT * FROM recordings")}
    finally:
        m.close()


def test_dummy_run_twice_second_adds_nothing_and_fetches_nothing(tmp_path):
    first, _ = run(tmp_path)
    assert first["exit_code"] == 0 and first["steps"]["inventory_delta"]["added"] == 3
    assert first["steps"]["embed"]["embedded"] > 0
    second, client = run(tmp_path, clock=lambda: T0 + timedelta(days=1))
    assert second["exit_code"] == 0 and second["steps"]["inventory_delta"]["added"] == 0
    assert second["steps"]["ingest"]["processed"] == 0 and second["steps"]["embed"]["embedded"] == 0
    assert second["requests"] == 1 and client.requests == 1          # only the list call; no probe, transcript or embedding work


def test_new_recording_next_day_adds_only_it_and_embeds_only_its_chunks(tmp_path):
    run(tmp_path)
    idx = tmp_path / "index" / "hash-dummy.sqlite"
    from meeting_rag.rag.vector_index import LocalVectorIndex
    before = set(LocalVectorIndex(idx).ids())
    out, _ = run(tmp_path, days=(1, 2), clock=lambda: T0 + timedelta(days=1))
    assert out["steps"]["inventory_delta"] == {**out["steps"]["inventory_delta"], "listed": 4, "added": 1, "already_known": 3}
    assert out["label"] == "daily-20261103" and out["steps"]["ingest"]["processed"] == 1
    after = set(LocalVectorIndex(idx).ids())
    assert before < after and out["steps"]["embed"]["embedded"] == len(after - before) > 0
    assert out["steps"]["embed"]["deleted"] == 0
    again, _ = run(tmp_path, days=(1, 2), clock=lambda: T0 + timedelta(days=2))
    assert again["steps"]["inventory_delta"]["added"] == 0 and again["requests"] == 1


def test_frozen_first15_rows_never_move(tmp_path):
    m = Manifest(tmp_path / "state" / "meeting_rag.sqlite")
    m.upsert_snapshot("snap-old", 1, "h", "test", "first15")
    m.upsert_recording("OLD-1", "fixture-org", "snap-old", 0, {})
    m.close()
    before = rows(tmp_path)["OLD-1"]
    run(tmp_path)
    after = rows(tmp_path)
    assert after["OLD-1"] == before == ("snap-old", 0)
    assert all(v[1] >= 100 for k, v in after.items() if k != "OLD-1")
    assert len({v[1] for v in after.values()}) == len(after)


def test_lock_blocks_overlap_and_stale_lock_is_recovered(tmp_path):
    lock = tmp_path / job.LOCK_NAME
    lock.write_text((T0 - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ"), encoding="utf-8")
    busy, client = run(tmp_path)
    assert busy["exit_code"] == 3 and client.requests == 0 and not (tmp_path / "runs").exists() and lock.exists()
    lock.write_text((T0 - timedelta(hours=7)).strftime("%Y-%m-%dT%H:%M:%SZ"), encoding="utf-8")
    ok, _ = run(tmp_path)
    assert ok["exit_code"] == 0 and ok["stale_lock_recovered"] is True and not lock.exists()


def test_lock_is_released_after_a_normal_run_and_garbled_lock_counts_as_stale(tmp_path):
    run(tmp_path)
    assert not (tmp_path / job.LOCK_NAME).exists()
    (tmp_path / job.LOCK_NAME).write_text("???", encoding="utf-8")
    assert run(tmp_path)[0]["exit_code"] == 0


class NoTranscriptGateway(FixtureGateway):
    def get_transcript(self, recording_id):
        self.requests += 1
        raise GatewayError("UPSTREAM_ERROR", "boom", 502)


class NoListGateway(FixtureGateway):
    def get_inventory(self):
        self.requests += 1
        raise GatewayError("UPSTREAM_ERROR", "boom", 502)


def test_exit_code_1_when_recordings_stay_unavailable(tmp_path):
    out, _ = run(tmp_path, client=NoTranscriptGateway(days=(1,)))
    assert out["exit_code"] == 1 and out["steps"]["ingest"]["unavailable"] == 3


def test_exit_code_2_on_unknown_gateway_mapping(tmp_path):
    pilot = config.load_pilot()
    bad = dataclasses.replace(pilot, gateway_mapping={**pilot.gateway_mapping, "recording_id_field": "UNKNOWN"})
    out = job.run_job(FixtureGateway(), tmp_path, bad, "fixture-org", mode="dummy", clock=lambda: T0)
    assert out["exit_code"] == 2 and not (tmp_path / job.LOCK_NAME).exists()


def test_failed_step_is_recorded_and_later_safe_steps_still_run(tmp_path):
    def boom():
        raise RuntimeError("model download failed https://secret.example/x")
    out, _ = run(tmp_path, embedder_factory=boom)
    assert out["exit_code"] == 1 and out["steps"]["embed"] == {"status": "FAILED", "error": "RuntimeError", "seconds": out["steps"]["embed"]["seconds"]}
    assert out["steps"]["report"]["recordings"] == 3                        # report ran after the failure
    assert "secret.example" not in json.dumps(out)
    out2, _ = run(tmp_path, client=NoListGateway(), clock=lambda: T0 + timedelta(days=1))
    assert out2["steps"]["inventory_delta"]["status"] == "FAILED" and out2["steps"]["ingest"]["status"] == "OK"
    assert out2["steps"]["embed"]["status"] == "OK" and out2["exit_code"] == 1


def test_inventory_failure_does_not_block_retry_of_pending_recordings(tmp_path):
    run(tmp_path, client=NoTranscriptGateway(days=(1,)))                     # 3 recordings known, transcripts pending
    out, _ = run(tmp_path, client=NoListGateway(days=(1,)), clock=lambda: T0 + timedelta(days=1))
    assert out["steps"]["inventory_delta"]["status"] == "FAILED"          # list is down, yet the pending ones are retried
    assert out["steps"]["ingest"]["transcript_status"] == {"NATIVE_AVAILABLE": 3} and out["exit_code"] == 1


def test_dry_run_writes_nothing(tmp_path):
    target = tmp_path / "fresh"
    out, client = run(target, dry_run=True)
    assert out["dry_run"] and out["steps"]["inventory_delta"] == {**out["steps"]["inventory_delta"], "listed": 3, "would_add": 3}
    assert not target.exists() and client.requests == 1
    run(tmp_path / "real")
    def tree():
        return sorted((str(p.relative_to(tmp_path)), p.stat().st_size) for p in (tmp_path / "real").rglob("*")
                      if p.is_file() and not p.name.endswith(("-shm", "-wal")))
    snapshot = tree()
    out2, _ = run(tmp_path / "real", days=(1, 2), dry_run=True)
    assert out2["steps"]["inventory_delta"]["would_add"] == 1
    assert tree() == snapshot


def test_run_record_has_statuses_and_counts_but_no_ids_or_text(tmp_path):
    run(tmp_path)
    files = list((tmp_path / "runs").glob("job-*.json"))
    assert [f.name for f in files] == ["job-20261102T060000Z.json"]
    text = files[0].read_text(encoding="utf-8")
    rec = json.loads(text)
    assert {"steps", "requests", "duration_s", "exit_code", "mode"} <= set(rec)
    assert "DUMMY-REC" not in text and "Synthetic sentence" not in text


def test_cli_dummy_twice_and_simulate_new(tmp_path, capsys):
    base = ["job", "--mode", "dummy", "--data-dir", str(tmp_path)]
    assert cli.main(base) == 0
    assert cli.main(base) == 0
    assert cli.main(base + ["--simulate-new"]) == 0
    last = json.loads(capsys.readouterr().out.split("\n}\n")[-2] + "\n}")
    assert last["steps"]["inventory_delta"]["added"] == 1


def test_cli_live_without_environment_is_a_config_problem(tmp_path, monkeypatch, capsys):
    def missing():
        raise config.ConfigError("Missing environment variables: X")
    monkeypatch.setattr(config, "gateway_env", missing)
    assert cli.main(["job", "--mode", "live", "--data-dir", str(tmp_path), "--dry-run"]) == 2
    assert cli.main(["job", "--mode", "dummy", "--max-videos", "-1"]) == 2
