"""Offline tests: dummy RAG contract and abstention, handoff export/validate/import, retrieval evaluation
(pilot specification sections 6.1, 6.2, UC-12/13/14/19). Synthetic fixtures only."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.rag import export, keyword as rag  # noqa: E402
from meeting_rag.core import fingerprint  # noqa: E402
from meeting_rag.evaluation import retrieval_eval  # noqa: E402
from meeting_rag.connectors.fixture import FixtureSource  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from meeting_rag.ingestion.pipeline import index_transcript, ingest  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
QUERIES = FIXTURES / "qa" / "labeled_queries.json"
CONTRACT_KEYS = {"query", "status", "answer_type", "evidence"}
EVIDENCE_KEYS = {"recording_id", "transcript_origin", "chunk_id", "excerpt", "start_ms", "end_ms"}


def _build(m):
    ingest(m, FixtureSource())
    ingest(m, FixtureSource(FIXTURES / "qa" / "transcripts"), snapshot_id="fixture-qa")
    return m


@pytest.fixture
def manifest():
    m = _build(Manifest(":memory:"))
    yield m
    m.close()


@pytest.fixture
def exported(manifest, tmp_path):
    path = tmp_path / "chunks.v1.jsonl"
    export.export_chunks_jsonl(manifest, path, "example-org")
    return path


def _ids(result):
    return [e["chunk_id"] for e in result["evidence"]]


# ---- contract, evidence, abstention ------------------------------------------------------------
def test_contract_shape_with_evidence(manifest):
    r = rag.answer(manifest.conn, "What margin floor was agreed?")
    assert set(r) == CONTRACT_KEYS
    assert r["query"] == "What margin floor was agreed?"
    assert r["status"] == "EVIDENCE_FOUND" and r["answer_type"] == "EXTRACTIVE_DUMMY_RAG"
    assert all(set(e) == EVIDENCE_KEYS for e in r["evidence"])


def test_evidence_cites_recording_origin_and_real_chunk(manifest):
    r = rag.answer(manifest.conn, "What margin floor was agreed?")
    ev = r["evidence"][0]
    body = manifest.conn.execute("SELECT body FROM chunks WHERE chunk_id=?", (ev["chunk_id"],)).fetchone()[0]
    assert ev["recording_id"] == "SYN-001" and ev["transcript_origin"] == "PLATFORM_NATIVE"
    assert "margin floor" in ev["excerpt"] and ev["excerpt"] in body


def test_timestamps_only_when_chunk_has_them(manifest):
    native = rag.answer(manifest.conn, "margin floor")["evidence"][0]
    asr = rag.answer(manifest.conn, "tax identifiers before billing")["evidence"][0]
    assert native["start_ms"] is None and native["end_ms"] is None      # native text: never estimated
    assert (asr["start_ms"], asr["end_ms"]) == (0, 42000) and asr["transcript_origin"] == "LOCAL_ASR"


def test_refund_question_finds_the_refund_review(manifest):
    r = rag.answer(manifest.conn, "What was agreed about support refunds?")
    assert [e["recording_id"] for e in r["evidence"]] == ["SYN-003"]


def test_abstains_when_nothing_matches(manifest):
    r = rag.answer(manifest.conn, "Which unmentioned budget was approved?")
    assert r == {"query": "Which unmentioned budget was approved?", "status": "INSUFFICIENT_EVIDENCE",
                 "answer_type": "EXTRACTIVE_DUMMY_RAG", "evidence": []}


def test_single_shared_word_does_not_make_a_weak_match(manifest):
    # "policy" occurs in SYN-001, but vacation/budget do not: 1 of 3 terms is below the relevance gate.
    r = rag.answer(manifest.conn, "What was the policy on the vacation budget?")
    assert r["status"] == "INSUFFICIENT_EVIDENCE" and r["evidence"] == []
    assert rag.answer(manifest.conn, "delegation policy")["status"] == "EVIDENCE_FOUND"


def test_only_stopwords_abstains(manifest):
    assert rag.answer(manifest.conn, "what is the")["status"] == "INSUFFICIENT_EVIDENCE"


# ---- injection safety, limits ------------------------------------------------------------------
def test_query_building_is_injection_safe(manifest):
    hostile = 'margin" OR chunk_id:* ; DROP TABLE chunks; --'
    expr = rag.safe_fts_query(hostile)
    assert set(expr.replace('"', " ").split()) <= {"margin", "OR", "chunk_id", "drop", "table", "chunks"}
    assert '"margin"' in expr and "*" not in expr and ";" not in expr
    rag.answer(manifest.conn, hostile)                                  # must not raise or alter the DB
    assert manifest.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 3
    assert rag.answer(manifest.conn, "NEAR(a b) OR *")["status"] == "INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize("bad", [0, 21, -1])
def test_top_k_outside_limits_rejected(manifest, bad):
    with pytest.raises(ValueError):
        rag.answer(manifest.conn, "onboarding", top_k=bad)


def test_top_k_limits_result_count(manifest):
    assert len(rag.answer(manifest.conn, "onboarding", top_k=20)["evidence"]) == 2
    assert len(rag.answer(manifest.conn, "onboarding", top_k=1)["evidence"]) == 1


def test_default_top_k_comes_from_pilot_config(manifest):
    many = [{"chunk_id": f"c{i}", "transcript_id": "t", "recording_id": "SYN-001", "chunk_no": 100 + i,
             "body": "onboarding filler", "content_sha256": fingerprint.sha256_text("onboarding filler"),
             "start_ms": None, "end_ms": None} for i in range(8)]
    tid = manifest.conn.execute("SELECT transcript_id FROM transcripts WHERE recording_id='SYN-001'").fetchone()[0]
    for c in many:
        c["transcript_id"] = tid
    with manifest.tx() as conn:
        for c in many:
            conn.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)", (c["chunk_id"], tid, "SYN-001", c["chunk_no"],
                         c["body"], c["content_sha256"], None, None))
            conn.execute("INSERT INTO chunk_fts (chunk_id, body) VALUES (?,?)", (c["chunk_id"], c["body"]))
    assert len(rag.answer(manifest.conn, "onboarding")["evidence"]) == 5      # pilot.yaml top_k
    assert len(rag.answer(manifest.conn, "onboarding", top_k=10)["evidence"]) == 10


def test_retired_transcript_is_not_searchable(manifest):
    assert rag.answer(manifest.conn, "margin floor")["status"] == "EVIDENCE_FOUND"
    index_transcript(manifest, "SYN-001", "PLATFORM_NATIVE", "A completely different topic about holiday rotas.")
    assert rag.answer(manifest.conn, "margin floor")["status"] == "INSUFFICIENT_EVIDENCE"
    assert rag.answer(manifest.conn, "holiday rotas")["status"] == "EVIDENCE_FOUND"
    assert manifest.integrity_problems() == []


def test_retired_but_undeleted_chunks_are_filtered_by_query(manifest):
    # Defence in depth: even if a retired transcript's chunks were left behind, retrieval ignores them.
    manifest.conn.execute("UPDATE transcripts SET is_current=0 WHERE recording_id='SYN-001'")
    assert rag.answer(manifest.conn, "margin floor")["status"] == "INSUFFICIENT_EVIDENCE"


# ---- handoff: export -> validate -> import (UC-19) ---------------------------------------------
def test_export_format_and_sidecar(manifest, exported):
    lines = exported.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert len(rows) == 3 and [r["recording_id"] for r in rows] == sorted(r["recording_id"] for r in rows)
    assert {r["schema_version"] for r in rows} == {"meetingrag.local.chunk.v1"}
    assert all(r["is_current"] is True and r["organization_id"] == "example-org" for r in rows)
    side = json.loads(export.sidecar_path(exported).read_text(encoding="utf-8"))
    assert side["row_count"] == 3 and side["file_sha256"] == fingerprint.sha256_bytes(exported.read_bytes())
    assert export.validate_chunks_jsonl(exported) == []


def test_export_is_deterministic_and_current_only(manifest, tmp_path):
    index_transcript(manifest, "SYN-001", "PLATFORM_NATIVE", "Replacement text about holiday rotas.")
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    export.export_chunks_jsonl(manifest, a, "example-org")
    export.export_chunks_jsonl(manifest, b, "example-org")
    assert a.read_bytes() == b.read_bytes()
    assert "margin floor" not in a.read_text(encoding="utf-8")
    assert "holiday rotas" in a.read_text(encoding="utf-8")


def test_import_gives_same_search_results_without_credentials(manifest, exported, monkeypatch):
    for name in config_env_names():
        monkeypatch.delenv(name, raising=False)
    fresh = Manifest(":memory:")
    summary = export.build_index_from_jsonl(fresh, exported)
    assert summary == {"recordings": 3, "chunks": 3}
    assert fresh.integrity_problems() == []
    for q in ["What margin floor was agreed?", "customer onboarding", "What was agreed about support refunds?",
              "What was the policy on the vacation budget?"]:
        assert rag.answer(fresh.conn, q) == rag.answer(manifest.conn, q)
    row = fresh.conn.execute("SELECT asr_model FROM transcripts LIMIT 1").fetchone()
    assert row[0] == "imported"
    assert fresh.conn.execute("SELECT COUNT(*) FROM chunk_fts").fetchone()[0] == 3
    fresh.close()


def config_env_names():
    from meeting_rag.core import config
    return config.GATEWAY_ENV


def test_import_is_idempotent(exported):
    fresh = Manifest(":memory:")
    export.build_index_from_jsonl(fresh, exported)
    counts = fresh.counts()
    export.build_index_from_jsonl(fresh, exported)
    assert {k: v for k, v in fresh.counts().items() if k != "ingest_events"} == \
           {k: v for k, v in counts.items() if k != "ingest_events"}
    assert fresh.integrity_problems() == []
    fresh.close()


def _rewrite(path, edit):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    edit(rows)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _resign(path):
    """Refresh the sidecar so only the row-level defect is under test."""
    side = export.sidecar_path(path)
    meta = json.loads(side.read_text(encoding="utf-8"))
    meta["row_count"] = len(path.read_text(encoding="utf-8").splitlines())
    meta["file_sha256"] = fingerprint.sha256_bytes(path.read_bytes())
    side.write_text(json.dumps(meta), encoding="utf-8")


def _tamper_hash(rows):
    rows[0]["body"] += " tampered"


def _tamper_duplicate(rows):
    rows[1]["chunk_id"] = rows[0]["chunk_id"]


def _tamper_missing(rows):
    del rows[0]["transcript_origin"]


def _tamper_origin(rows):
    rows[0]["transcript_origin"] = "NATIVE_PLATFORM"


def _tamper_two_transcripts(rows):
    rows[1]["recording_id"] = rows[0]["recording_id"]


@pytest.mark.parametrize("edit,expected", [
    (_tamper_hash, "content_sha256 does not match"), (_tamper_duplicate, "duplicate chunk_id"),
    (_tamper_missing, "missing field transcript_origin"), (_tamper_origin, "invalid transcript_origin"),
    (_tamper_two_transcripts, "more than one current transcript"),
])
def test_tampered_rows_rejected_even_with_fresh_sidecar(exported, edit, expected):
    _rewrite(exported, edit)
    _resign(exported)
    problems = export.validate_chunks_jsonl(exported)
    assert any(expected in p for p in problems)
    fresh = Manifest(":memory:")
    with pytest.raises(ValueError, match="Refusing"):
        export.build_index_from_jsonl(fresh, exported)
    assert fresh.counts()["chunks"] == 0 and fresh.counts()["recordings"] == 0
    fresh.close()


def test_sidecar_mismatch_rejected(exported):
    side = export.sidecar_path(exported)
    meta = json.loads(side.read_text(encoding="utf-8"))
    side.write_text(json.dumps({**meta, "row_count": 99}), encoding="utf-8")
    assert "row_count does not match sidecar" in export.validate_chunks_jsonl(exported)
    side.write_text(json.dumps({**meta, "file_sha256": "0" * 64}), encoding="utf-8")
    assert "file checksum does not match sidecar" in export.validate_chunks_jsonl(exported)
    side.unlink()
    assert "sidecar manifest not found" in export.validate_chunks_jsonl(exported)


def test_truncated_file_rejected(exported):
    lines = exported.read_text(encoding="utf-8").splitlines(keepends=True)
    exported.write_text("".join(lines[:-1]), encoding="utf-8")
    problems = export.validate_chunks_jsonl(exported)
    assert "row_count does not match sidecar" in problems and "file checksum does not match sidecar" in problems


def test_invalid_json_line_rejected(exported):
    exported.write_text(exported.read_text(encoding="utf-8") + "{not json\n", encoding="utf-8")
    assert any("invalid JSON" in p for p in export.validate_chunks_jsonl(exported))


# ---- retrieval evaluation ----------------------------------------------------------------------
def test_evaluation_metrics_on_labeled_fixture(manifest):
    report = retrieval_eval.run(manifest.conn, QUERIES)
    # 8 queries: 6 expect evidence, 2 expect abstention. Hand-computed from the fixture text:
    # "customer onboarding" returns SYN-002 and SYN-001 (1 of 2 relevant, precision 0.5); the other five
    # evidence queries return only relevant chunks (precision 1). P@3 = (5 * 1 + 0.5) / 6 = 0.9167.
    # Every labeled chunk is returned in the top 5, so Recall@5 = 1.0.
    assert report["queries"] == 8 and report["queries_expecting_evidence"] == 6
    assert report["precision_at_3"] == 0.9167
    assert report["recall_at_5"] == 1.0
    assert report["citations_checked"] == 8 and report["citation_validity"] == 1.0     # 1+2+1+1+1+2 returned
    assert report["abstention_correctness"] == 1.0
    assert [q["precision_at_3"] for q in report["per_query"] if "precision_at_3" in q] == [1, 1, 1, 1, 1, 0.5]


def test_evaluation_detects_wrong_labels_and_wrong_abstention(manifest):
    queries = [
        {"query": "margin floor", "relevant": [{"recording_id": "SYN-002", "contains": "invoice"}],
         "expect_abstain": False},                                         # returns SYN-001, label says SYN-002
        {"query": "margin floor", "relevant": [], "expect_abstain": True},  # evidence found but abstention expected
    ]
    report = retrieval_eval.evaluate(manifest.conn, queries)
    assert report["precision_at_3"] == 0.0 and report["recall_at_5"] == 0.0
    assert report["abstention_correctness"] == 0.5


def test_citation_validity_catches_fabricated_evidence(manifest):
    chunk_id = rag.answer(manifest.conn, "margin floor")["evidence"][0]["chunk_id"]
    ok = [{"chunk_id": chunk_id, "excerpt": "The finance lead explained"}]
    bad_excerpt = [{"chunk_id": chunk_id, "excerpt": "Invented sentence"}]
    bad_id = [{"chunk_id": "nope", "excerpt": "The finance lead"}]
    assert retrieval_eval._citation_flags(manifest.conn, ok + bad_excerpt + bad_id) == [True, False, False]


def test_report_file_has_no_transcript_text_or_secrets(manifest, tmp_path):
    out = tmp_path / "reports" / "eval.json"
    retrieval_eval.run(manifest.conn, QUERIES, out)
    text = out.read_text(encoding="utf-8")
    assert json.loads(text)["precision_at_3"] == 0.9167
    bodies = [r[0] for r in manifest.conn.execute("SELECT body FROM chunks")]
    for body in bodies:
        assert body[:40] not in text
    for fragment in ("margin floor", "five business days", "excerpt", "body", "token", "secret"):
        assert fragment not in text.lower()
