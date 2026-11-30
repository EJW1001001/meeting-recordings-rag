"""Offline tests for the corpus search core (rag/corpus.py): grouping by recording, per-recording evidence status,
fail-closed filters, the `search --group-by recording` / `corpus` commands, the API, and recording_hit_at_k.
Synthetic text, HashEmbedder and an in-memory vector index: no model, no network."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import api, cli  # noqa: E402
from meeting_rag.core import config, fingerprint  # noqa: E402
from meeting_rag.evaluation import retrieval_eval  # noqa: E402
from meeting_rag.rag import corpus, evidence, keyword as rag  # noqa: E402
from meeting_rag.rag.embedding import HashEmbedder  # noqa: E402
from meeting_rag.rag.vector_index import LocalVectorIndex  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

# id, origin, snapshot label, chunk texts
POPULATION = [
    ("rec-alpha-0001", "PLATFORM_NATIVE", "first15",
     ["refund policy for cancel within thirty days", "weekly standup moved to thursday", "budget review next quarter"]),
    ("rec-alpha-0002", "LOCAL_ASR", "extra3",
     ["customer asked about the refund policy today", "the roadmap for onboarding automation"]),
    ("rec-beta-0003", "PLATFORM_NATIVE", "daily-20261030",
     ["holiday calendar published for the whole team", "escalation code ZX9917 unlocks priority handling"]),
]


def add_recording(m, rid, origin, label, texts, ms=None):
    snap = f"snap-{label}"
    m.upsert_snapshot(snap, 1, "x", label=label)
    m.upsert_recording(rid, "example-org", snap, 0, {})
    tid, _ = m.save_transcript(rid, origin, " ".join(texts))
    chunks = [{"chunk_id": fingerprint.chunk_id(tid, i, fingerprint.sha256_text(t)), "transcript_id": tid,
               "recording_id": rid, "chunk_no": i, "body": t, "content_sha256": fingerprint.sha256_text(t),
               "start_ms": ms[i][0] if ms else None, "end_ms": ms[i][1] if ms else None} for i, t in enumerate(texts)]
    m.replace_chunks(tid, chunks)
    return chunks


def embed_all(m, idx, emb):
    rows = m.conn.execute("SELECT chunk_id, recording_id, transcript_id, body FROM chunks ORDER BY chunk_id").fetchall()
    idx.upsert([r["chunk_id"] for r in rows], emb.embed([r["body"] for r in rows]),
               [{"recording_id": r["recording_id"], "transcript_id": r["transcript_id"]} for r in rows])


@pytest.fixture
def world():
    m, emb, idx = Manifest(":memory:"), HashEmbedder(), LocalVectorIndex(":memory:")
    for rid, origin, label, texts in POPULATION:
        add_recording(m, rid, origin, label, texts)
    m.upsert_recording("rec-gamma-0004", "example-org", "snap-first15", 3, {})      # no transcript at all
    embed_all(m, idx, emb)
    yield m, idx, emb
    idx.close()
    m.close()


def search(world, q, mode="hybrid", top_k=5, **flt):
    m, idx, emb = world
    return corpus.search_corpus(m.conn, idx, emb, q, mode, top_k, corpus.CorpusFilters(**flt) if flt else None)


# ---- grouping, ordering, status ----------------------------------------------------------------
@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
def test_groups_passages_by_recording_best_first(world, mode):
    out = search(world, "refund policy cancel", mode)
    ids = [g["recording_id"] for g in out["recordings"]]
    assert out["group_by"] == "recording" and out["status"] == "EVIDENCE_FOUND"
    assert ids[0] == "rec-alpha-0001" and len(ids) == len(set(ids))          # one entry per recording
    first = out["recordings"][0]
    assert first["short_id"] == corpus.short_id("rec-alpha-0001") and first["status"] == "EVIDENCE_FOUND"
    assert first["matching_passages"] >= 1 and first["best_score"] > 0
    for g in out["recordings"]:
        assert all("recording_id" not in p for p in g["passages"])          # the full id appears once, not per passage
        assert all(p["chunk_nos"] and None not in p["chunk_nos"] for p in g["passages"])
    order = [(corpus.STATUS_RANK[g["status"]], -g["best_score"]) for g in out["recordings"]]
    assert order == sorted(order)


def test_hybrid_status_per_recording_uses_the_existing_gate(world):
    out = search(world, "refund policy cancel", "hybrid")
    by_id = {g["recording_id"]: g for g in out["recordings"]}
    for g in by_id.values():
        strengths = {p["strength"] for p in g["passages"]}
        assert g["status"] == ("EVIDENCE_FOUND" if "strong" in strengths else "PARTIAL")
    assert "rec-beta-0003" not in by_id or by_id["rec-beta-0003"]["status"] in corpus.STATUS_RANK


def test_no_evidence_is_insufficient_with_zero_recordings(world):
    for mode in ("keyword", "hybrid"):
        out = search(world, "quantum chromodynamics lattice gauge", mode)
        assert out["status"] == "INSUFFICIENT_EVIDENCE" and out["recordings"] == []
        assert out["checks"]["recordings_matched"] == 0


def test_top_k_limits_recordings(world):
    out = search(world, "refund policy cancel", "keyword", top_k=1)
    assert len(out["recordings"]) == 1
    with pytest.raises(ValueError):
        search(world, "refund", "keyword", top_k=0)


def test_timestamps_are_copied_or_null_never_invented(world):
    m, idx, emb = world
    add_recording(m, "rec-delta-0005", "PLATFORM_NATIVE", "first15", ["zebra migration timing report"], ms=[(1000, 4000)])
    embed_all(m, idx, emb)
    out = search(world, "zebra migration timing", "keyword")
    p = out["recordings"][0]["passages"][0]
    assert (p["start_ms"], p["end_ms"]) == (1000, 4000)
    plain = search(world, "refund policy cancel", "keyword")["recordings"][0]["passages"][0]
    assert plain["start_ms"] is None and plain["end_ms"] is None and plain["chunk_nos"] == [0]


def test_no_more_text_than_search_exposes(world):
    m, idx, emb = world
    flat = rag.answer(m.conn, "refund policy cancel", 20)["evidence"]
    flat_excerpts = {e["excerpt"] for e in flat}
    out = search(world, "refund policy cancel", "keyword")
    grouped = [p["excerpt"] for g in out["recordings"] for p in g["passages"]]
    assert grouped and set(grouped) <= flat_excerpts
    dumped = json.dumps(out)
    assert "weekly standup" not in dumped and "budget review" not in dumped        # non-matching chunks never appear
    for g in out["recordings"]:
        assert len(g["passages"]) <= corpus.PASSAGES_PER_RECORDING
        assert all(len(p["excerpt"].split()) <= rag.EXCERPT_WORDS * max(1, len(p["chunk_ids"])) for p in g["passages"])


def test_default_search_output_is_unchanged(world):
    m, _, _ = world
    a = rag.answer(m.conn, "refund policy cancel", 5)
    assert set(a) == {"query", "status", "answer_type", "evidence"} and a["answer_type"] == "EXTRACTIVE_DUMMY_RAG"
    assert set(a["evidence"][0]) == {"recording_id", "transcript_origin", "chunk_id", "excerpt", "start_ms", "end_ms"}


# ---- filters -------------------------------------------------------------------------------------
def test_filter_by_full_id_prefix_and_short_id(world):
    for ref in ("rec-alpha-0002", corpus.short_id("rec-alpha-0002"),
                corpus.short_id("rec-alpha-0002").lower()):
        out = search(world, "refund policy", "keyword", recording_ids=(ref,))
        assert [g["recording_id"] for g in out["recordings"]] == ["rec-alpha-0002"]
        assert out["checks"]["recordings_searched"] == 1


def test_filter_by_unique_prefix(world):
    out = search(world, "holiday calendar", "keyword", recording_ids=("rec-beta",))
    assert [g["recording_id"] for g in out["recordings"]] == ["rec-beta-0003"]


def test_exclude_recording(world):
    out = search(world, "refund policy", "keyword", exclude_ids=("rec-alpha-0001",))
    assert [g["recording_id"] for g in out["recordings"]] == ["rec-alpha-0002"]


def test_filter_by_origin_and_snapshot_label(world):
    asr = search(world, "refund policy", "hybrid", origin="asr")
    assert {g["recording_id"] for g in asr["recordings"]} == {"rec-alpha-0002"}
    native = search(world, "refund policy", "keyword", origin="native")
    assert {g["recording_id"] for g in native["recordings"]} == {"rec-alpha-0001"}
    snap = search(world, "refund policy", "keyword", snapshot_label="extra3")
    assert {g["recording_id"] for g in snap["recordings"]} == {"rec-alpha-0002"}
    daily = search(world, "holiday calendar", "keyword", snapshot_label="daily-20261030")
    assert [g["recording_id"] for g in daily["recordings"]] == ["rec-beta-0003"]


@pytest.mark.parametrize("flt", [
    {"recording_ids": ("rec-alpha",)},                  # ambiguous prefix
    {"recording_ids": ("nope-nothing",)},               # unknown
    {"exclude_ids": ("rec-",)},                         # ambiguous exclude
    {"origin": "human"},                                # unknown origin
    {"snapshot_label": "first16"},                      # unknown label
    {"origin": "asr", "snapshot_label": "first15"},     # valid values, nothing left to search
    {"recording_ids": ("rec-gamma-0004",)},             # exists, but has no transcript
])
def test_bad_filters_fail_closed(world, flt):
    with pytest.raises(corpus.CorpusError):
        search(world, "refund policy", "keyword", **flt)


def test_search_does_not_leak_excluded_recordings_into_the_vector_query(world):
    out = search(world, "refund policy cancel", "hybrid", recording_ids=("rec-beta-0003",))
    assert all(g["recording_id"] == "rec-beta-0003" for g in out["recordings"])


# ---- counts only ---------------------------------------------------------------------------------
def test_overview_counts(world):
    m, idx, _ = world
    out = corpus.overview(m.conn, {"hash-dummy": idx})
    assert out["recordings"] == 4 and out["recordings_searchable"] == 3
    assert out["transcripts_by_origin"] == {"native": 2, "asr": 1} and out["chunks"] == 7
    assert out["snapshots"] == {"first15": 1, "extra3": 1, "daily-20261030": 1}
    assert out["without_usable_transcript"]["total"] == 1
    assert out["vectors_by_model"]["hash-dummy"]["vectors"] == 7 and out["stale_indexes"] == []
    assert sorted(x["chunks"] for x in out["per_recording_chunks"]) == [2, 2, 3]
    text = json.dumps(out)
    assert "rec-alpha" not in text and "refund" not in text                         # short ids and numbers only


def test_overview_warns_about_a_stale_index_and_says_how_to_fix(world):
    m, idx, emb = world
    add_recording(m, "rec-delta-0005", "PLATFORM_NATIVE", "first15", ["a new daily recording appears"])
    out = corpus.overview(m.conn, {"minilm": idx})
    assert out["stale_indexes"][0]["missing_vectors"] == 1
    assert out["stale_indexes"][0]["fix"] == "python -m meeting_rag.cli embed --model minilm"
    assert search(world, "refund policy", "hybrid")["checks"]["index"]["hint"].count("embed")


# ---- CLI -----------------------------------------------------------------------------------------
@pytest.fixture
def run_cli(world, monkeypatch, tmp_path, capsys):
    m, idx, emb = world
    monkeypatch.setattr(cli, "Manifest", lambda: m)
    monkeypatch.setattr(cli, "_dense", lambda key: (emb, idx))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)

    def go(*argv):
        code = cli.main(list(argv))
        captured = capsys.readouterr()
        return code, captured.out, captured.err
    return go


def test_cli_grouped_search_and_default_unchanged(run_cli):
    code, out, _ = run_cli("search", "--mode", "keyword", "--group-by", "recording", "--question", "refund policy cancel")
    body = json.loads(out)
    assert code == 0 and body["recordings"][0]["recording_id"] == "rec-alpha-0001"
    code, out, _ = run_cli("search", "--mode", "keyword", "--question", "refund policy cancel")
    flat = json.loads(out)
    assert code == 0 and "evidence" in flat and "recordings" not in flat
    code, out, _ = run_cli("search", "--mode", "hybrid", "--group-by", "recording", "--origin", "asr",
                           "--question", "refund policy")
    assert code == 0 and [g["recording_id"] for g in json.loads(out)["recordings"]] == ["rec-alpha-0002"]


def test_cli_filter_errors_exit_2(run_cli):
    code, out, err = run_cli("search", "--mode", "keyword", "--group-by", "recording", "--recording-id", "rec-alpha",
                             "--question", "refund")
    assert code == 2 and out == "" and "Ambiguous" in err
    code, _, err = run_cli("search", "--mode", "keyword", "--origin", "asr", "--question", "refund")
    assert code == 2 and "--group-by recording" in err                             # never silently ignored


def test_cli_corpus_prints_counts_only(run_cli):
    code, out, _ = run_cli("corpus")
    body = json.loads(out)
    assert code == 0 and body["recordings"] == 4 and body["transcripts_by_origin"] == {"native": 2, "asr": 1}
    assert "refund" not in out and "rec-alpha" not in out


# ---- API -----------------------------------------------------------------------------------------
def client(world, **kw):
    m, idx, emb = world
    return TestClient(api.create_app(m, embedder=emb, index=idx, **kw), raise_server_exceptions=False)


def test_api_grouped_search(world):
    c = client(world)
    r = c.post("/search", json={"question": "refund policy", "group_by": "recording", "origin": "native",
                                "exclude_recording_ids": ["rec-beta-0003"]})
    body = r.json()
    assert r.status_code == 200 and body["group_by"] == "recording" and body["fallback"] is False
    assert [g["recording_id"] for g in body["recordings"]] == ["rec-alpha-0001"]
    flat = c.post("/search", json={"question": "refund policy"}).json()
    assert "evidence" in flat and "recordings" not in flat                          # default behaviour unchanged


def test_api_bad_filters_are_422_and_filters_need_grouping(world):
    c = client(world)
    r = c.post("/search", json={"question": "refund", "group_by": "recording", "recording_ids": ["rec-alpha"]})
    assert r.status_code == 422 and "Ambiguous" in r.json()["detail"]
    assert c.post("/search", json={"question": "refund", "origin": "asr"}).status_code == 422
    assert c.post("/search", json={"question": "refund", "group_by": "recording", "origin": "x"}).status_code == 422


def test_api_corpus_counts_and_auth(world):
    c = client(world, api_key="s3cret-key")
    assert c.get("/corpus").status_code == 401
    assert c.post("/search", json={"question": "refund", "group_by": "recording"}).status_code == 401
    ok = c.get("/corpus", headers={"Authorization": "Bearer s3cret-key"})
    assert ok.status_code == 200 and ok.json()["recordings"] == 4 and "hash-dummy" in ok.json()["vectors_by_model"]
    assert "refund" not in ok.text and "rec-alpha" not in ok.text
    g = c.post("/search", json={"question": "refund policy", "group_by": "recording"},
               headers={"Authorization": "Bearer s3cret-key"})
    assert g.status_code == 200
    assert c.post("/search", content=b"x" * 5000, headers={"Authorization": "Bearer s3cret-key",
                                                            "Content-Type": "application/json"}).status_code == 413


# ---- evaluation ----------------------------------------------------------------------------------
def test_recording_hit_at_k_is_optional_and_leaves_other_keys_alone(world):
    m, _, _ = world
    queries = [{"query": "refund policy cancel", "relevant": [{"recording_id": "rec-alpha-0001", "contains": "refund"}]},
               {"query": "refund policy cancel", "relevant": [{"recording_id": "rec-beta-0003", "contains": "holiday"}]},
               {"query": "quantum chromodynamics lattice", "relevant": [], "expect_abstain": True}]
    base = retrieval_eval.evaluate(m.conn, queries)
    with_k = retrieval_eval.evaluate(m.conn, queries, recording_k=1)
    assert "recording_hit_at_k" not in base
    assert {k: v for k, v in with_k.items() if k not in ("recording_hit_at_k", "recording_k")}.keys() == base.keys()
    assert with_k["recording_hit_at_k"] == 0.5 and with_k["recording_k"] == 1
    assert [e.get("recording_hit_at_k") for e in with_k["per_query"]] == [1.0, 0.0, None]
    wide = retrieval_eval.evaluate(m.conn, queries, top_k=20, recording_k=10)
    assert wide["recording_hit_at_k"] == 0.5          # the holiday recording never matches "refund policy cancel"
