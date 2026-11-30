"""Offline tests for L1 video routing (rag/routing.py + the `route_top_k` option of evidence.answer / corpus search).
Synthetic vectors and text, HashEmbedder, in-memory index and manifest: no model, no network, no real data."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.core import fingerprint  # noqa: E402
from meeting_rag.evaluation import retrieval_eval  # noqa: E402
from meeting_rag.ops import revoke  # noqa: E402
from meeting_rag.rag import corpus, evidence, routing  # noqa: E402
from meeting_rag.rag.embedding import HashEmbedder  # noqa: E402
from meeting_rag.rag.vector_index import LocalVectorIndex  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402


def add_recording(m, rid, texts):
    m.upsert_snapshot("snap-x", 1, "x", label="first15")
    m.upsert_recording(rid, "example-org", "snap-x", 0, {})
    tid, _ = m.save_transcript(rid, "PLATFORM_NATIVE", " ".join(texts))
    chunks = [{"chunk_id": fingerprint.chunk_id(tid, i, fingerprint.sha256_text(t)), "transcript_id": tid,
               "recording_id": rid, "chunk_no": i, "body": t, "content_sha256": fingerprint.sha256_text(t),
               "start_ms": None, "end_ms": None} for i, t in enumerate(texts)]
    m.replace_chunks(tid, chunks)
    return chunks


def embed_all(m, idx, emb):
    rows = m.conn.execute("SELECT chunk_id, recording_id, transcript_id, body FROM chunks ORDER BY chunk_id").fetchall()
    idx.upsert([r["chunk_id"] for r in rows], emb.embed([r["body"] for r in rows]),
               [{"recording_id": r["recording_id"], "transcript_id": r["transcript_id"]} for r in rows])


# ---- synthetic vectors: 2-D, hand made ------------------------------------------------------------
@pytest.fixture
def vec_world():
    m, idx = Manifest(":memory:"), LocalVectorIndex(":memory:")
    for rid, n in (("rec-a", 2), ("rec-b", 1), ("rec-c", 1)):
        add_recording(m, rid, [f"{rid} text {i}" for i in range(n)])
    by = {}
    for r in m.conn.execute("SELECT chunk_id, recording_id, chunk_no FROM chunks ORDER BY chunk_id"):
        by[(r["recording_id"], r["chunk_no"])] = r["chunk_id"]
    vecs = {("rec-a", 0): [1.0, 0.0], ("rec-a", 1): [0.0, 1.0], ("rec-b", 0): [0.0, 1.0], ("rec-c", 0): [-1.0, 0.0]}
    ids = [by[k] for k in vecs]
    idx.upsert(ids, np.array(list(vecs.values()), dtype=np.float32),
               [{"recording_id": k[0], "transcript_id": "t"} for k in vecs])
    yield m, idx
    idx.close()
    m.close()


def test_mean_pool_is_correct_and_normalised(vec_world):
    m, idx = vec_world
    vv = routing.video_vectors(idx, m.conn)
    assert set(vv) == {"rec-a", "rec-b", "rec-c"}
    np.testing.assert_allclose(vv["rec-a"], [2 ** -0.5, 2 ** -0.5], atol=1e-6)      # mean (0.5, 0.5), then unit
    np.testing.assert_allclose(vv["rec-b"], [0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(vv["rec-c"], [-1.0, 0.0], atol=1e-6)
    for v in vv.values():
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5


def test_zero_mean_and_missing_vectors_are_skipped(vec_world):
    m, idx = vec_world
    add_recording(m, "rec-novec", ["no vector here"])                      # chunk without a stored vector
    add_recording(m, "rec-zero", ["x one", "x two"])
    ids = [r[0] for r in m.conn.execute("SELECT chunk_id FROM chunks WHERE recording_id='rec-zero' ORDER BY chunk_no")]
    idx.upsert(ids, np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32), [{"recording_id": "rec-zero"}] * 2)
    vv = routing.video_vectors(idx, m.conn)
    assert "rec-novec" not in vv and "rec-zero" not in vv and "rec-a" in vv


def test_route_orders_by_cosine_and_respects_top_k(vec_world):
    m, idx = vec_world
    vv = routing.video_vectors(idx, m.conn)
    assert routing.route_videos([0.0, 1.0], vv, None, top_k=3) == ["rec-b", "rec-a", "rec-c"]   # 1.0, .707, 0
    assert routing.route_videos([0.0, 5.0], vv, None, top_k=2) == ["rec-b", "rec-a"]            # scale does not matter
    assert routing.route_videos([0.0, 1.0], vv, None, top_k=1) == ["rec-b"]
    assert routing.route_videos([0.0, 1.0], vv, None, top_k=0) == []
    assert routing.route_videos([0.0, 0.0], vv, None) == []


def test_route_ties_break_by_id_and_are_deterministic():
    vv = {"rec-z": np.array([1.0, 0.0], dtype=np.float32), "rec-a": np.array([1.0, 0.0], dtype=np.float32)}
    runs = [routing.route_videos([1.0, 0.0], vv, None, 2) for _ in range(5)]
    assert runs == [["rec-a", "rec-z"]] * 5


def test_allow_filter_excludes_recordings(vec_world):
    m, idx = vec_world
    vv = routing.video_vectors(idx, m.conn)
    assert routing.route_videos([0.0, 1.0], vv, {"rec-a", "rec-c"}, 3) == ["rec-a", "rec-c"]
    assert routing.route_videos([0.0, 1.0], vv, {"recording_id": ["rec-c"]}, 3) == ["rec-c"]      # search filter form
    assert routing.route_videos([0.0, 1.0], vv, set(), 3) == []


def test_revoked_recording_never_returned(vec_world):
    m, idx = vec_world
    before = routing.route_videos([0.0, 1.0], routing.video_vectors(idx, m.conn), None, 3)
    assert "rec-b" in before
    revoke.revoke_recording(m, idx, "rec-b", confirm=True)
    after = routing.route_videos([0.0, 1.0], routing.video_vectors(idx, m.conn), None, 3)      # cache must not hide it
    assert "rec-b" not in after and after == ["rec-a", "rec-c"]
    # even a stale index that still holds the vector: the manifest says its chunks are not current
    stale = LocalVectorIndex(":memory:")
    stale.upsert(["orphan-chunk"], np.array([[0.0, 1.0]], dtype=np.float32), [{"recording_id": "rec-b"}])
    assert "rec-b" not in routing.video_vectors(stale, m.conn)
    stale.close()


def test_cache_follows_the_index_fingerprint(vec_world):
    m, idx = vec_world
    first = routing.video_vectors(idx, m.conn)
    assert routing.video_vectors(idx, m.conn).keys() == first.keys()
    cid = m.conn.execute("SELECT chunk_id FROM chunks WHERE recording_id='rec-b'").fetchone()[0]
    idx.upsert([cid], np.array([[1.0, 0.0]], dtype=np.float32), [{"recording_id": "rec-b"}])
    np.testing.assert_allclose(routing.video_vectors(idx, m.conn)["rec-b"], [1.0, 0.0], atol=1e-6)


def test_index_without_read_access_is_refused(vec_world):
    m, _ = vec_world

    class Opaque:
        pass
    with pytest.raises(routing.RoutingError):
        routing.video_vectors(Opaque(), m.conn)


# ---- query path ------------------------------------------------------------------------------------
SMALL_POOL = evidence.RetrievalConfig(candidate_pool=2, bm25_k=2, dense_k=2)


@pytest.fixture
def world():
    m, emb, idx = Manifest(":memory:"), HashEmbedder(), LocalVectorIndex(":memory:")
    for i in range(4):                                  # distractors: one exact chunk + two unrelated, so a diluted mean
        add_recording(m, f"rec-d{i}", ["alpha beta", f"f{i}a f{i}b f{i}c f{i}d", f"g{i}a g{i}b g{i}c g{i}d"])
    add_recording(m, "rec-target", ["alpha beta zz yy", "alpha beta zz yy qq", "alpha beta zz yy rr"])
    embed_all(m, idx, emb)
    yield m, idx, emb
    idx.close()
    m.close()


def chunk_set(result):
    return {c for e in result["evidence"] for c in e["chunk_ids"]}


def test_route_off_is_identical_to_before(world):
    m, idx, emb = world
    base = evidence.answer(m.conn, idx, emb, "alpha beta", top_k=20, cfg=SMALL_POOL)
    again = evidence.answer(m.conn, idx, emb, "alpha beta", top_k=20, cfg=SMALL_POOL, route_top_k=None)
    assert base == again
    assert "routing" not in base and all("routed" not in e for e in base["evidence"])
    g = corpus.search_corpus(m.conn, idx, emb, "alpha beta", "hybrid", 20, None, SMALL_POOL, candidates=2)
    assert "routing" not in g and all("routed" not in r and all("routed" not in p for p in r["passages"])
                                      for r in g["recordings"])


def test_route_on_only_adds_and_flags_routed(world):
    m, idx, emb = world
    off = evidence.answer(m.conn, idx, emb, "alpha beta", top_k=20, cfg=SMALL_POOL)
    on = evidence.answer(m.conn, idx, emb, "alpha beta", top_k=20, cfg=SMALL_POOL, route_top_k=1)
    assert chunk_set(off) <= chunk_set(on)                                   # nothing removed
    assert on["routing"]["routed_recordings"] == ["rec-target"]
    off_items = [e for e in on["evidence"] if not e["routed"]]
    assert [{k: v for k, v in e.items() if k != "routed"} for e in off_items] == off["evidence"]    # same, same order
    added = [e for e in on["evidence"] if e["routed"]]
    assert added and on["routing"]["routed_passages"] == len(added)
    assert {e["recording_id"] for e in added} == {"rec-target"}
    assert on["evidence"][-len(added):] == added                             # routed passages come last
    assert "rec-target" not in {e["recording_id"] for e in off["evidence"]}  # the setup really needs routing
    for e in on["evidence"]:
        assert set(e["scores"]) == set(off["evidence"][0]["scores"]) and isinstance(e["routed"], bool)


def test_route_on_with_everything_already_found_changes_nothing_but_the_flag(world):
    m, idx, emb = world
    off = evidence.answer(m.conn, idx, emb, "alpha beta", top_k=20)          # default pool: target is found anyway
    on = evidence.answer(m.conn, idx, emb, "alpha beta", top_k=20, route_top_k=3)
    assert chunk_set(off) <= chunk_set(on)
    assert [e["chunk_ids"] for e in on["evidence"] if not e["routed"]] == [e["chunk_ids"] for e in off["evidence"]]


def test_route_respects_permissions(world):
    m, idx, emb = world
    allowed = [r for r in ("rec-d0", "rec-d1", "rec-d2", "rec-d3")]
    on = evidence.answer(m.conn, idx, emb, "alpha beta", top_k=20, cfg=SMALL_POOL, authorized=lambda _: allowed,
                         route_top_k=3)
    assert "rec-target" not in on["routing"]["routed_recordings"]
    assert "rec-target" not in {e["recording_id"] for e in on["evidence"]}


def test_route_after_revoke_never_returns_the_revoked_recording(world):
    m, idx, emb = world
    revoke.revoke_recording(m, idx, "rec-target", confirm=True)
    on = evidence.answer(m.conn, idx, emb, "alpha beta", top_k=20, cfg=SMALL_POOL, route_top_k=3)
    assert "rec-target" not in on["routing"]["routed_recordings"]
    assert "rec-target" not in {e["recording_id"] for e in on["evidence"]}


def test_route_is_deterministic(world):
    m, idx, emb = world
    runs = [evidence.answer(m.conn, idx, emb, "alpha beta", top_k=20, cfg=SMALL_POOL, route_top_k=2) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]


def test_route_needs_hybrid_and_valid_k(world):
    m, idx, emb = world
    with pytest.raises(ValueError):
        evidence.answer(m.conn, idx, emb, "alpha beta", mode="keyword", route_top_k=3)
    with pytest.raises(ValueError):
        evidence.answer(m.conn, idx, emb, "alpha beta", route_top_k=0)


def test_corpus_search_route_never_drops_a_recording_and_flags_routed_ones_last(world):
    m, idx, emb = world
    off = corpus.search_corpus(m.conn, idx, emb, "alpha beta", "hybrid", 20, None, SMALL_POOL, candidates=2)
    on = corpus.search_corpus(m.conn, idx, emb, "alpha beta", "hybrid", 20, None, SMALL_POOL, candidates=2, route_top_k=1)
    off_ids = [g["recording_id"] for g in off["recordings"]]
    on_ids = [g["recording_id"] for g in on["recordings"]]
    assert on_ids[:len(off_ids)] == off_ids and "rec-target" in on_ids[len(off_ids):]
    by_id = {g["recording_id"]: g for g in on["recordings"]}
    assert by_id["rec-target"]["routed"] is True and all(by_id[r]["routed"] is False for r in off_ids)
    assert on["routing"]["routed_recordings"] == ["rec-target"]


def test_video_hit_at_k_in_eval(world):
    m, idx, emb = world
    queries = [{"query": "alpha beta", "relevant": [{"recording_id": "rec-target", "contains": "zz yy"}]},
               {"query": "alpha beta", "relevant": [{"recording_id": "rec-d0", "contains": "alpha beta"}]}]
    fn = lambda q, k: evidence.answer(m.conn, idx, emb, q, top_k=k, cfg=SMALL_POOL, route_top_k=1)   # noqa: E731
    report = retrieval_eval.evaluate(m.conn, queries, 5, fn, video_k=1)
    assert report["video_k"] == 1 and report["video_hit_at_k"] == 0.5          # target routed, d0 not
    assert [q["video_hit_at_k"] for q in report["per_query"]] == [1.0, 0.0]
    plain = retrieval_eval.evaluate(m.conn, queries, 5, lambda q, k: evidence.answer(
        m.conn, idx, emb, q, top_k=k, cfg=SMALL_POOL))
    assert "video_hit_at_k" not in plain and "video_k" not in plain            # off: the report has no such key
