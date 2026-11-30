"""Regression tests for the independent review of the RAG modules (2026-10-28). Each test names its finding."""
import hashlib
import re
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import api, cli  # noqa: E402
from meeting_rag.ingestion import batch  # noqa: E402
from meeting_rag.core import config  # noqa: E402
from meeting_rag.rag import evidence, hybrid, indexing, keyword as rag  # noqa: E402
from meeting_rag.evaluation import labeling, retrieval_eval  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from meeting_rag.ingestion.pipeline import index_transcript  # noqa: E402
from meeting_rag.rag.vector_index import LocalVectorIndex  # noqa: E402

DIM = 64


class TinyEmbedder:
    """Deterministic bag-of-words embedder (hashing trick), normalized, whitespace tokens."""
    name, dim, max_tokens = "tiny-test", DIM, 60

    def count_tokens(self, text):
        return len(text.split())

    def embed(self, texts, is_query=False):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def build_world(index_path=":memory:", texts=None):
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "t")
    texts = texts or {"R1": "The finance lead said the margin floor is twenty percent. Discounts need written approval. "
                            "Delivery blockers were raised for onboarding. Maria will share the guardrails by Friday."}
    for i, (rid, text) in enumerate(texts.items()):
        m.upsert_recording(rid, "ORG", "s", i, {})
        index_transcript(m, rid, "PLATFORM_NATIVE", text)
    emb, index = TinyEmbedder(), LocalVectorIndex(index_path)
    indexing.build_index(m, emb, index, target_tokens=12)
    return m, emb, index


# ---- finding 1 (blocker): the API must work with the REAL index from a worker thread ----------------------------------
@pytest.mark.parametrize("where", [":memory:", "file"])
def test_api_serves_hybrid_with_a_real_local_index(tmp_path, where):
    m, emb, index = build_world(":memory:" if where == ":memory:" else tmp_path / "idx.sqlite")
    client = TestClient(api.create_app(m, emb, index))
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["vectors"] == index.count() > 0
    res = client.post("/search", json={"question": "margin floor discounts approval", "mode": "hybrid"})
    assert res.status_code == 200 and res.json()["mode"] == "hybrid" and res.json()["fallback"] is False
    assert res.json()["status"] in ("EVIDENCE_FOUND", "PARTIAL") and res.json()["evidence"]


def test_index_is_usable_from_another_thread(tmp_path):
    index = LocalVectorIndex(tmp_path / "t.sqlite")
    index.upsert(["a"], np.eye(DIM, dtype=np.float32)[:1], [{"recording_id": "R"}])
    result = {}

    def worker():
        result["hits"] = index.query(np.eye(DIM, dtype=np.float32)[0], 3)
        result["count"] = index.count()

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert [h.id for h in result["hits"]] == ["a"] and result["count"] == 1


# ---- finding 6: another process's writes must reach a running reader; WAL for readers --------------------------------------
def test_reader_sees_vectors_written_by_another_connection(tmp_path):
    path = tmp_path / "shared.sqlite"
    reader, writer = LocalVectorIndex(path), LocalVectorIndex(path)
    eye = np.eye(DIM, dtype=np.float32)
    writer.upsert(["one"], eye[:1], [{}])
    assert [h.id for h in reader.query(eye[0], 5)] == ["one"]          # reader caches the matrix
    writer.upsert(["two"], eye[1:2], [{}])
    assert {h.id for h in reader.query(eye[1], 5)} == {"one", "two"}   # cache invalidated by the stored version
    writer.delete(["one"])
    assert [h.id for h in reader.query(eye[1], 5)] == ["two"]


def test_index_uses_wal_so_readers_do_not_block_on_a_write(tmp_path):
    index = LocalVectorIndex(tmp_path / "w.sqlite")
    assert index.conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"


# ---- finding 8: request body cap ----------------------------------------------------------------------------------------------
def test_oversized_and_unsized_request_bodies_are_refused_before_parsing():
    m, emb, index = build_world()
    client = TestClient(api.create_app(m, emb, index))
    assert client.post("/search", content=b"x" * (api.MAX_BODY_BYTES + 1),
                       headers={"content-type": "application/json"}).status_code == 413
    chunked = client.post("/search", content=(chunk for chunk in [b'{"question": "margin"}']),
                          headers={"content-type": "application/json"})
    assert chunked.status_code == 411
    assert client.post("/search", json={"question": "margin floor"}).status_code == 200      # normal request still works


# ---- finding 4: strength is judged on scored chunks, never on neighbour context ----------------------------------------------------
def test_coverage_uses_scored_members_only():
    m, emb, index = build_world(texts={"R1": " ".join(f"alpha{i} beta{i} gamma{i}." for i in range(30))})
    nos = [r["chunk_no"] for r in m.conn.execute("SELECT chunk_no FROM chunks ORDER BY chunk_no")]
    assert len(nos) >= 3
    mid = m.conn.execute("SELECT chunk_id FROM chunks WHERE chunk_no=?", (nos[1],)).fetchone()[0]
    cand = hybrid.current_chunks(m.conn, [mid])[mid]
    (passage,) = hybrid.merge_neighbors(m.conn, [{**dict(cand), "rrf_score": 0.03, "bm25_rank": 1, "dense_rank": None,
                                                  "dense_score": None}], expand=1)
    assert len(passage["chunk_ids"]) == 3 and passage["scored_text"] == dict(cand)["body"]
    assert len(passage["text"].split()) > len(passage["scored_text"].split())


# ---- finding 2: a citation that crosses the overlap of merged chunks is valid ------------------------------------------------------
def test_citation_spanning_the_overlap_is_valid():
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "t")
    m.upsert_recording("R", "ORG", "s", 0, {})
    tid, _ = m.save_transcript("R", "PLATFORM_NATIVE", "Alpha beta. Gamma delta. Epsilon zeta.")
    from meeting_rag.rag import chunking
    bodies = ["Alpha beta. Gamma delta.", "Gamma delta. Epsilon zeta."]
    chunks = [{"chunk_id": f"c{i}", "transcript_id": tid, "recording_id": "R", "chunk_no": i, "body": b,
               "content_sha256": f"h{i}", "start_ms": None, "end_ms": None} for i, b in enumerate(bodies)]
    m.replace_chunks(tid, chunks)
    ok = retrieval_eval._citation_flags(m.conn, [{"chunk_ids": ["c0", "c1"], "excerpt": "beta. Gamma delta. Epsilon"}])
    bad = retrieval_eval._citation_flags(m.conn, [{"chunk_ids": ["c0", "c1"], "excerpt": "beta. Epsilon"}])
    assert ok == [True] and bad == [False]
    assert chunking.CHUNKER_VERSION_TOKENS            # (module import sanity)


# ---- finding 7: hybrid must refuse a stale index instead of silently behaving like keyword search ----------------------------------
def test_index_health_detects_vectors_left_behind_by_a_rechunk():
    m, emb, index = build_world()
    assert indexing.index_health(m, index)["ok"] is True
    batch.reindex(m, config.load_pilot(), "s")          # `index` command: word windows replace the token chunks
    health = indexing.index_health(m, index)
    assert health["ok"] is False and health["orphan_vectors"] > 0


def test_search_refuses_a_stale_index(monkeypatch):
    m, emb, index = build_world()
    batch.reindex(m, config.load_pilot(), "s")
    monkeypatch.setattr(cli, "_dense", lambda key: (emb, index))
    with pytest.raises(SystemExit, match="out of date"):
        cli._dense_checked(m, "minilm")


# ---- finding 9: labels that would match everything are rejected ------------------------------------------------------------------------
def test_filled_query_with_an_empty_contains_is_rejected(tmp_path):
    q = tmp_path / "q.json"
    q.write_text('{"recordings": {"A": "R"}, "queries": [{"query": "x", "relevant": [{"recording_id": "A", "contains": ""}]}]}',
                 encoding="utf-8")
    with pytest.raises(ValueError, match="empty `contains`"):
        retrieval_eval.load_queries(q)
    q.write_text('{"recordings": {"A": "R"}, "queries": [{"query": "", "relevant": [{"recording_id": "A", "contains": ""}]},'
                 '{"query": "nothing here", "expect_abstain": true, "relevant": []}]}', encoding="utf-8")
    queries, skipped = retrieval_eval.load_queries(q)
    assert len(queries) == 1 and skipped == 1


# ---- finding 11: files of earlier exports are removed ---------------------------------------------------------------------------------------
def test_export_replaces_only_its_own_earlier_files(tmp_path):
    m, _, _ = build_world()
    labeling.export_transcripts(m, tmp_path)
    first = [p.name for p in tmp_path.glob("A_*.txt")]
    (tmp_path / "A_mine.txt").write_text("the user's own file", encoding="utf-8")     # looks like ours, is not
    (tmp_path / "notes.txt").write_text("keep me", encoding="utf-8")
    labeling.export_transcripts(m, tmp_path)
    assert (tmp_path / "A_mine.txt").read_text(encoding="utf-8") == "the user's own file"
    assert (tmp_path / "notes.txt").exists() and len(first) == 1 and (tmp_path / first[0]).exists()


# ---- CLI: `embed` writes vectors derived from real text, so it refuses a synced folder -----------------------------------------------------
def test_embed_refuses_a_synced_folder(tmp_path, monkeypatch, capsys):
    base = tmp_path / "OneDrive" / "data"
    monkeypatch.setattr(config, "DATA_DIR", base)
    monkeypatch.setattr(config, "DB_PATH", base / "state" / "x.sqlite")
    assert cli.main(["embed", "--model", "minilm"]) == 2
    assert "synced folder" in capsys.readouterr().err


def test_context_text_cannot_make_a_passage_strong(monkeypatch):
    """Finding 4 end to end: the query terms appear only in neighbour context, so the answer must NOT be evidence."""
    m, emb, index = build_world()
    chunk_id = m.conn.execute("SELECT chunk_id FROM chunks ORDER BY chunk_no LIMIT 1").fetchone()[0]
    crafted = {"recording_id": "R1", "transcript_id": "t", "origin": "PLATFORM_NATIVE", "chunk_ids": [chunk_id], "chunk_nos": [0],
               "text": "budget approval delayed again", "scored_text": "completely unrelated words here",
               "start_ms": None, "end_ms": None, "bm25_rank": None, "dense_rank": 1, "dense_score": 0.0, "rrf_score": 0.01}
    monkeypatch.setattr(hybrid, "hybrid_search", lambda *a, **k: [])
    monkeypatch.setattr(hybrid, "merge_neighbors", lambda *a, **k: [dict(crafted)])
    out = evidence.answer(m.conn, index, emb, "budget approval delayed")
    assert out["status"] == "INSUFFICIENT_EVIDENCE" and out["evidence"] == []
