"""scripts/make_snapshot_manifest.py on a synthetic temp SQLite manifest: numbers and hashes only, read-only."""
import importlib.util
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meeting_rag.ingestion.pipeline import index_transcript  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

spec = importlib.util.spec_from_file_location("snapshot_manifest_t", ROOT / "scripts" / "make_snapshot_manifest.py")
sm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sm)

TITLE = "CONFIDENTIAL-TITLE-SENTINEL"
BODY = "BODY-TEXT-SENTINEL " + " ".join(f"word{i}" for i in range(40))


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "m.sqlite"
    m = Manifest(path)
    m.upsert_snapshot("s", 3, "h", "t")
    m.upsert_recording("rec-1", "ORG-1", "s", 0, {"start_time": 1700000000000}, title=TITLE)
    m.upsert_recording("rec-2", "ORG-1", "s", 1, {"start_time": 1700000000000 + 3 * 86400000}, title=TITLE)
    m.upsert_recording("rec-3", "ORG-2", "s", 2, {}, title=TITLE)                      # no transcript: excluded
    index_transcript(m, "rec-1", "PLATFORM_NATIVE", BODY, words_per=10, overlap=2)          # several chunks
    index_transcript(m, "rec-2", "LOCAL_ASR", "short synthetic text", words_per=10, overlap=2)
    m.close()
    return path


def build(db, **kw):
    conn = sm.open_ro(db)
    try:
        return sm.build_manifest(conn, now=datetime(2026, 11, 5, 12, 0, tzinfo=timezone.utc), **kw)
    finally:
        conn.close()


def test_counts_distribution_dates_and_exclusions(db):
    m = build(db)
    assert m["video_count"] == 2 and m["excluded_recordings_count"] == 1 and m["generated_at_utc"] == "2026-11-05T12:00:00Z"
    assert m["chunk_count"] == sum(m["chunks_per_video_values"]) and len(m["chunks_per_video_values"]) == 2
    assert m["chunks_per_video"]["min"] == 1 and m["chunks_per_video"]["max"] == max(m["chunks_per_video_values"]) > 1
    assert m["date_range_utc"] == {"first": "2023-11-14", "last": "2023-11-17", "videos_with_date": 2}
    assert m["transcript_origin_counts"] == {"PLATFORM_NATIVE": 1, "LOCAL_ASR": 1}
    assert m["tenants"]["count"] == 1 and list(m["tenants"]["videos_per_tenant_hash"].values()) == [2]
    assert m["embedding_model_id"] == "sentence-transformers/all-MiniLM-L6-v2" and m["embedding_dimension"] == 384
    assert m["embedding_dimension_source"] == "known_model_table"
    assert build(db, embedding_dim=768)["embedding_dimension_source"] == "cli"
    assert m["snapshot_id"] == f"snap-{m['corpus_hash'][:12]}" and build(db, snapshot_id="S1")["snapshot_id"] == "S1"


def test_ids_are_hashed_and_no_text_leaks(db):
    text = json.dumps(build(db))
    for forbidden in ("rec-1", "rec-2", "rec-3", "ORG-1", TITLE, "BODY-TEXT-SENTINEL", "word1", "short synthetic"):
        assert forbidden not in text
    assert sm.hid("rec-1") in text and len(sm.hid("rec-1")) == sm.HASH_LEN


def test_corpus_hash_is_stable(db):
    assert build(db)["corpus_hash"] == build(db)["corpus_hash"]


def test_corpus_hash_differs_after_a_transcript_change(db):
    before = build(db)["corpus_hash"]
    m = Manifest(db)
    index_transcript(m, "rec-2", "LOCAL_ASR", "a different synthetic transcript now", words_per=10, overlap=2)
    m.close()
    assert build(db)["corpus_hash"] != before


def test_read_only_connection(db):
    conn = sm.open_ro(db)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("UPDATE recordings SET title='x'")
    conn.close()
    with pytest.raises(ValueError):
        sm.open_ro(db.with_name("nope.sqlite"))


def test_empty_corpus_has_none_statistics(tmp_path):
    path = tmp_path / "e.sqlite"
    Manifest(path).close()
    m = build(path)
    assert m["video_count"] == 0 and m["chunk_count"] == 0 and m["chunks_per_video"]["median"] is None
    assert m["date_range_utc"]["first"] is None


def test_baseline_config_reads_code_defaults():
    cfg = sm.build_baseline_config()
    assert cfg["retrieval"]["rrf_k"] == 60 and cfg["retrieval"]["candidate_pool"] == 20 and cfg["retrieval"]["max_passages"] == 5
    assert cfg["thresholds"]["dense_strong"] == 0.50 and cfg["thresholds"]["dense_weak"] == 0.35
    assert cfg["chunking"]["chunker_version"] == "tok-v1" and cfg["chunking"]["overlap_ratio"] == 0.15
    assert cfg["chunking"]["target_tokens_for_minilm"] == 200
    assert cfg["embedder"]["model_id"] == "sentence-transformers/all-MiniLM-L6-v2" and cfg["embedder"]["dimension"] == 384
    assert cfg["flags"]["external_llm_enabled"] is False
    json.dumps(cfg)


def test_cli_writes_both_files_and_prints_counts_only(db, tmp_path, capsys):
    out, base = tmp_path / "snapshot_manifest.json", tmp_path / "baseline_config.yaml"
    assert sm.main(["--out", str(out), "--baseline-config", str(base), "--db", str(db)]) == 0
    printed = capsys.readouterr().out
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["video_count"] == 2 and json.loads(base.read_text(encoding="utf-8"))["retrieval"]["rrf_k"] == 60
    assert TITLE not in printed and "rec-1" not in printed and json.loads(printed)["videos"] == 2
    assert sm.main(["--out", str(out), "--db", str(tmp_path / "missing.sqlite")]) == 2
