"""Offline tests for the global-search experiment arms (src/meeting_rag/experiments/global_search.py).
Synthetic multi-video corpus, HashEmbedder, in-memory manifest and index: no model, no network, no real data."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from meeting_rag.experiments import global_search as gs  # noqa: E402
from meeting_rag.ops import revoke  # noqa: E402
from meeting_rag.rag import evidence, routing  # noqa: E402
from meeting_rag.rag.embedding import HashEmbedder  # noqa: E402
from meeting_rag.rag.vector_index import LocalVectorIndex  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from test_routing import add_recording, embed_all  # noqa: E402

CROSS_Q = "Which meetings discussed the pricing discount approval policy?"
SINGLE_Q = "What is the margin floor for pricing discount approval?"
GOLD = ROOT / "fixtures" / "qa" / "labeled_queries.json"


def _build():
    m, idx, emb = Manifest(":memory:"), LocalVectorIndex(":memory:"), HashEmbedder()
    # rec-a dominates the L0 pool with 24 near-identical strong chunks; rec-b/rec-c have one strong chunk each, rec-d is
    # about something else, rec-e mentions the topic only inside a long unrelated meeting (low rank, outside the pool of 20).
    add_recording(m, "rec-a", [f"The pricing committee reviewed the discount approval policy item {i} with margin floor details"
                               for i in range(24)])
    add_recording(m, "rec-b", ["Another group reviewed the pricing approval policy and discount rules in detail"])
    add_recording(m, "rec-c", ["Pricing discount approval policy was mentioned briefly by the regional director today"])
    add_recording(m, "rec-d", ["Onboarding of new users and account permissions was the only topic discussed here"])
    filler = " ".join(f"unrelated{i} filler{i} noise{i}" for i in range(30))
    add_recording(m, "rec-e", [f"{filler} pricing discount approval policy {filler}", f"{filler} budget forecast {filler}"])
    embed_all(m, idx, emb)
    return m, idx, emb


@pytest.fixture
def world():
    m, idx, emb = _build()
    yield m, idx, emb
    idx.close()
    m.close()


def run(arm, world, question=CROSS_Q, cfg=None, authorized=None):
    m, idx, emb = world
    cfg = (cfg or gs.ExperimentConfig()).with_models(emb)
    return gs.run_query(arm, m.conn, idx, emb, question, cfg, authorized, explicit_arm_b=True)


def ids(res):
    return [e["chunk_id"] for e in res["evidence"]]


def videos(res, k=None):
    return list(dict.fromkeys(e["recording_id"] for e in res["evidence"][:k]))


class _Wrap:
    """Index that delegates everything but lets a test break the L1-only reads."""

    def __init__(self, base, **overrides):
        self._base, self._over = base, overrides

    def __getattr__(self, name):
        if name in self._over:
            return self._over[name]
        if name == "_gs_centroid_cache":
            raise AttributeError(name)
        return getattr(self._base, name)

    def __setattr__(self, name, value):
        if name in ("_base", "_over"):
            object.__setattr__(self, name, value)
        # cache writes are dropped on purpose: the broken reads must be hit on every call


# ---- Arm A = today's path ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("question", [CROSS_Q, SINGLE_Q, "onboarding account permissions", "zzzz qqqq nothing here"])
def test_arm_a_reproduces_existing_ranking(world, question):
    m, idx, emb = world
    existing = evidence.answer(m.conn, idx, emb, question, top_k=5)              # today's default call
    a = run("A", world, question)
    assert a["status"] == existing["status"] and a["answer_abstained"] == (existing["status"] != "EVIDENCE_FOUND")
    l0 = set(a["candidate_chunk_ids_l0"])
    for rank, item in enumerate(existing["evidence"], start=1):
        mine = [e["chunk_id"] for e in a["evidence"] if e["passage_rank"] == rank]
        assert a["passages"][rank - 1]["chunk_ids"] == item["chunk_ids"]   # same passage in the same position, same chunks
        assert set(mine) == set(item["chunk_ids"]) and mine
        flags = [e["context"] for e in a["evidence"] if e["passage_rank"] == rank]
        assert flags == sorted(flags) and (not flags or flags[0] is False)                # retrieval candidates first, neighbours last
        assert {c for c, f in zip(mine, flags) if not f} <= l0
        assert {e["recording_id"] for e in a["evidence"] if e["passage_rank"] == rank} == {item["recording_id"]}


def test_arm_a_does_not_touch_default_outputs(world):
    m, idx, emb = world
    before = json.dumps(evidence.answer(m.conn, idx, emb, CROSS_Q, top_k=5), sort_keys=True)
    run("A", world)
    run("B", world)
    assert json.dumps(evidence.answer(m.conn, idx, emb, CROSS_Q, top_k=5), sort_keys=True) == before


# ---- Arm A+ ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("question", [SINGLE_Q, "onboarding account permissions", "What did the pricing committee review?"])
def test_a_plus_equals_a_for_single_video_questions(world, question):
    assert gs.detect_intent(question) == "single"
    a, ap = run("A", world, question), run("A+", world, question)
    assert ap["intent"] == "single"
    assert ids(ap) == ids(a) and [e["rank"] for e in ap["evidence"]] == [e["rank"] for e in a["evidence"]]
    assert ap["candidate_chunk_ids_l0"] == a["candidate_chunk_ids_l0"] and ap["passages"] == a["passages"]


def test_a_plus_raises_video_coverage_on_cross_video_question_without_junk(world):
    a, ap = run("A", world), run("A+", world)
    assert ap["intent"] == "cross_video"
    assert set(ap["candidate_chunk_ids_l0"]) == set(a["candidate_chunk_ids_l0"])            # same pool
    assert len(videos(a, 5)) == 1 and len(videos(ap, 5)) >= 2                                  # coverage up in the top 5
    assert len(videos(ap, 10)) >= len(videos(a, 10))
    assert set(ids(ap)) <= set(a["candidate_chunk_ids_l0"])                                    # nothing new was added
    assert all(e["strength"] in ("strong", "weak") for e in ap["evidence"])                    # passed the evidence gate
    tiers = [e["strength"] for e in ap["evidence"]]
    assert tiers == sorted(tiers, key=lambda t: t != "strong")                                 # weak never ahead of strong
    first_pass = [e["recording_id"] for e in ap["evidence"][:len(videos(ap))]]
    assert max(first_pass.count(r) for r in set(first_pass)) <= 2


def test_floor_blocks_weak_promotion_by_default_and_can_be_released():
    units = [{"chunk_id": f"s{i}", "recording_id": "r1", "strength": "strong"} for i in range(4)] + \
            [{"chunk_id": "w", "recording_id": "r2", "strength": "weak"}]
    kept = gs.diversify(units, 2, preserve_tiers=True)
    assert [u["chunk_id"] for u in kept] == ["s0", "s1", "s2", "s3", "w"]                    # weak stays behind every strong
    free = gs.diversify(units, 2, preserve_tiers=False)
    assert [u["chunk_id"] for u in free] == ["s0", "s1", "w", "s2", "s3"]
    assert sorted(u["chunk_id"] for u in free) == sorted(u["chunk_id"] for u in units)      # a permutation, nothing dropped


def test_diversify_cap_and_order():
    units = [{"chunk_id": f"{r}{i}", "recording_id": r, "strength": "strong"} for r in "ab" for i in range(5)]
    assert [u["chunk_id"] for u in gs.diversify(units, 2)] == ["a0", "a1", "b0", "b1", "a2", "a3", "b2", "b3", "a4", "b4"]


@pytest.mark.parametrize("question,expected", [
    ("Which meetings discussed the budget?", "cross_video"), ("In what meetings was onboarding mentioned?", "cross_video"),
    ("Across the meetings, what changed about pricing?", "cross_video"), ("How did the pricing decision change?", "cross_video"),
    ("How has the roadmap evolved over time?", "cross_video"), ("What was said in all the videos about churn?", "cross_video"),
    ("Which recordings mention the audit?", "cross_video"),
    ("What margin floor was agreed?", "single"), ("Who approved the discount in the pricing meeting?", "single"),
    ("What is the status of the migration?", "single"), ("", "single")])
def test_intent_detector(question, expected):
    assert gs.detect_intent(question) == expected


# ---- Arm B ----------------------------------------------------------------------------------------------------------------
def test_b_contains_all_a_candidates_and_adds_l1(world):
    a, b = run("A", world), run("B", world)
    assert not b["fallback"] and b["l0_subset_of_union"] is True
    assert set(a["candidate_chunk_ids_l0"]) <= set(b["candidate_chunk_ids_union"])
    assert b["candidate_chunk_ids_l0"] == a["candidate_chunk_ids_l0"]                      # L0 ran unchanged
    assert len(b["l1_shortlist"]) == 5 and len(set(b["l1_shortlist"])) == 5
    added = set(b["candidate_chunk_ids_union"]) - set(b["candidate_chunk_ids_l0"])
    assert added                                                                           # L1 found something new
    branches = {e["chunk_id"]: e["source_branch"] for e in b["evidence"]}
    assert all(set(v) <= {"L0", "L1"} and v for v in branches.values())
    assert any(v == ["L1"] for v in branches.values()) or not (added & set(branches))


def test_b_never_exceeds_the_cap_and_keeps_all_l0(world):
    cfg = gs.ExperimentConfig(rerank_candidate_cap_b=2, video_top_k=5)                    # cap below the L0 pool size
    b = run("B", world, cfg=cfg)
    assert set(b["candidate_chunk_ids_l0"]) <= set(b["candidate_chunk_ids_union"])
    assert len(b["candidate_chunk_ids_union"]) == len(b["candidate_chunk_ids_l0"])         # room for L1 is zero, L0 intact
    cfg = gs.ExperimentConfig(rerank_candidate_cap_b=23)
    assert len(run("B", world, cfg=cfg)["candidate_chunk_ids_union"]) <= 23


def test_b_searches_only_inside_the_shortlist_and_respects_chunks_per_video(world):
    cfg = gs.ExperimentConfig(video_top_k=2, chunks_per_selected_video=3)
    b = run("B", world, cfg=cfg)
    short = set(b["l1_shortlist"])
    assert len(short) == 2
    m = world[0]
    owner = dict(m.conn.execute("SELECT chunk_id, recording_id FROM chunks").fetchall())
    extra = [c for c in b["candidate_chunk_ids_union"] if c not in set(b["candidate_chunk_ids_l0"])]
    assert all(owner[c] in short for c in extra)
    for rid in short:
        assert sum(1 for c in extra if owner[c] == rid) <= 3


def test_b_recovers_a_recording_that_a_plus_misses(world):
    b = run("B", world)
    union_videos = {world[0].conn.execute("SELECT recording_id FROM chunks WHERE chunk_id=?", (c,)).fetchone()[0]
                    for c in b["candidate_chunk_ids_union"]}
    l0_videos = {world[0].conn.execute("SELECT recording_id FROM chunks WHERE chunk_id=?", (c,)).fetchone()[0]
                 for c in b["candidate_chunk_ids_l0"]}
    assert union_videos > l0_videos                                                         # strictly more recordings in the pool


class _NoVectorsFor:
    def __init__(self, base):
        self._base = base

    def __getattr__(self, name):
        if name == "vectors_for":
            raise AttributeError(name)
        return getattr(self._base, name)


def _halve(i):
    def read(ids):
        found, matrix = i.vectors_for(ids)
        return found, matrix[:, :32]
    return read


def _boom(ids):
    raise OSError("boom")


@pytest.mark.parametrize("make,reason", [
    (lambda i: _NoVectorsFor(i), "L1_INDEX_UNSUPPORTED"),
    (lambda i: _Wrap(i, vectors_for=_halve(i)), "L1_DIM_MISMATCH"),
    (lambda i: _Wrap(i, vectors_for=_boom), "L1_ERROR_OSError"),
    (lambda i: _Wrap(i, get_meta=lambda key: None), "L1_INDEX_MISSING"),
    (lambda i: _Wrap(i, ids=lambda: i.ids()[:-1]), "L1_STALE"),
])
def test_b_fails_closed_to_a_plus(world, make, reason):
    m, idx, emb = world
    cfg = gs.ExperimentConfig().with_models(emb)
    b = gs.run_query("B", m.conn, make(idx), emb, CROSS_Q, cfg, explicit_arm_b=True)          # L1 broken, L0 healthy
    assert b["fallback"] is True and b["fallback_reason"] == reason
    assert b["l1_shortlist"] == [] and b["candidate_chunk_ids_union"] == b["candidate_chunk_ids_l0"]
    assert b["evidence"] and b["l0_subset_of_union"] is True
    if reason != "L1_STALE":                                           # (a stale index also degrades L0's dense side)
        assert ids(b) == ids(run("A+", world))


def test_b_falls_back_on_wrong_model_and_timeout(world):
    ap = run("A+", world)
    wrong = run("B", world, cfg=gs.ExperimentConfig(index_embedding_model="some-other-model"))
    assert wrong["fallback"] and wrong["fallback_reason"] == "L1_MODEL_MISMATCH" and ids(wrong) == ids(ap)
    late = run("B", world, cfg=gs.ExperimentConfig(l1_timeout_ms=0))
    assert late["fallback"] and late["fallback_reason"] == "L1_TIMEOUT" and ids(late) == ids(ap)


def test_b_with_empty_l1_index_still_returns_l0(world):
    m, idx, emb = world
    empty = LocalVectorIndex(":memory:")
    res = gs.run_query("B", m.conn, empty, emb, CROSS_Q, gs.ExperimentConfig().with_models(emb), explicit_arm_b=True)
    assert res["fallback"] and res["fallback_reason"] == "L1_INDEX_MISSING"
    assert res["evidence"]                                       # keyword side of L0 still answers, nothing crashes
    empty.close()


# ---- A+budget -------------------------------------------------------------------------------------------------------------
def test_a_plus_budget_uses_b_candidate_count_without_l1_chunks(world):
    b, ab = run("B", world), run("A+budget", world)
    assert ab["effective_pool"] == len(b["candidate_chunk_ids_union"]) and ab["l1_shortlist"] == []
    assert len(ab["candidate_chunk_ids_l0"]) > len(b["candidate_chunk_ids_l0"])
    assert set(b["candidate_chunk_ids_l0"]) <= set(ab["candidate_chunk_ids_l0"])


# ---- permissions / revocation -----------------------------------------------------------------------------------------------
def _all_surfaces(res):
    return set(res["candidate_chunk_ids_l0"]) | set(res["candidate_chunk_ids_union"]) | set(ids(res))


@pytest.mark.parametrize("arm", list(gs.ARMS))
def test_not_allowed_recordings_never_appear(world, arm):
    m = world[0]
    owner = dict(m.conn.execute("SELECT chunk_id, recording_id FROM chunks").fetchall())
    allowed = ["rec-b", "rec-c", "rec-d"]
    res = run(arm, world, authorized=lambda _=None: allowed)
    assert {owner[c] for c in _all_surfaces(res)} <= set(allowed)
    assert set(res["l1_shortlist"]) <= set(allowed) and {e["recording_id"] for e in res["evidence"]} <= set(allowed)
    none = run(arm, world, authorized=lambda _=None: [])
    assert none["evidence"] == [] and none["answer_abstained"] and none["l1_shortlist"] == []


@pytest.mark.parametrize("arm", list(gs.ARMS))
def test_revoked_recording_never_appears(world, arm):
    m, idx, emb = world
    before = run("B", world)
    assert "rec-b" in before["l1_shortlist"]
    owner = dict(m.conn.execute("SELECT chunk_id, recording_id FROM chunks").fetchall())
    revoke.revoke_recording(m, idx, "rec-b", confirm=True)
    res = run(arm, world)
    assert "rec-b" not in {owner[c] for c in _all_surfaces(res)} and "rec-b" not in res["l1_shortlist"]
    assert "rec-b" not in {e["recording_id"] for e in res["evidence"]}


# ---- flags, config, records ----------------------------------------------------------------------------------------------
def test_flag_defaults_off_and_b_refuses(world, monkeypatch):
    monkeypatch.delenv(gs.FLAG_ENV, raising=False)
    assert gs.flag_enabled() is False and gs.flag_enabled({}) is False
    for off in ("", "0", "false", "no", "off", "random"):
        assert gs.flag_enabled({gs.FLAG_ENV: off}) is False
    assert gs.flag_enabled({gs.FLAG_ENV: "1"}) and gs.flag_enabled({gs.FLAG_ENV: "TRUE"})
    m, idx, emb = world
    cfg = gs.ExperimentConfig().with_models(emb)
    for arm in ("B", "A+budget"):
        with pytest.raises(gs.L1Disabled):
            gs.run_query(arm, m.conn, idx, emb, CROSS_Q, cfg)
    assert gs.run_query("A", m.conn, idx, emb, CROSS_Q, cfg) and gs.run_query("A+", m.conn, idx, emb, CROSS_Q, cfg)
    monkeypatch.setenv(gs.FLAG_ENV, "1")
    assert gs.run_query("B", m.conn, idx, emb, CROSS_Q, cfg)["arm"] == "B"
    assert gs.ExperimentConfig().production_flag == "L1_VIDEO_RETRIEVAL_ENABLED=false"


def test_config_maps_real_defaults_and_hash_is_stable():
    cfg, rc = gs.ExperimentConfig(), evidence.RetrievalConfig()
    assert (cfg.experiment_id, cfg.seed) == ("platform_global_search_l1_v1", 42)
    assert cfg.candidate_budget_l0 == rc.candidate_pool == 20                               # real value, not the example 40
    assert (cfg.candidate_budget_final, cfg.video_top_k, cfg.chunks_per_selected_video, cfg.rerank_candidate_cap_b,
            cfg.answer_evidence_max_chunks) == (20, 5, 8, 80, 10)
    assert (cfg.dense_strong, cfg.dense_weak, cfg.coverage_strong, cfg.coverage_weak) == \
        (rc.dense_strong, rc.dense_weak, rc.coverage_strong, rc.coverage_weak)
    assert cfg.retrieval_config() == evidence.RetrievalConfig(max_passages=20)
    assert cfg.config_hash("B") == gs.ExperimentConfig().config_hash("B")
    assert cfg.config_hash("B") == hashlib.sha256(cfg.canonical_json("B").encode()).hexdigest()
    assert cfg.config_hash("A") != cfg.config_hash("B") != gs.ExperimentConfig(video_top_k=3).config_hash("B")
    assert json.loads(cfg.canonical_json())["allow_hosted_llm"] is False
    with pytest.raises(ValueError):
        gs.ExperimentConfig(candidate_budget_final=21)


def test_corpus_hash_changes_with_transcripts_only(world):
    m, idx, emb = world
    h = gs.corpus_hash(m.conn)
    assert h == gs.corpus_hash(m.conn) and len(h) == 64
    revoke.revoke_recording(m, idx, "rec-d", confirm=True)
    assert gs.corpus_hash(m.conn) != h


def test_centroid_follows_protocol_4_1(world):
    m, idx, emb = world
    own, theirs = gs.video_centroids(idx, m.conn), routing.video_vectors(idx, m.conn)
    assert set(own) == set(theirs) == {"rec-a", "rec-b", "rec-c", "rec-d", "rec-e"}
    for rid in own:
        assert abs(float(np.linalg.norm(own[rid])) - 1.0) < 1e-5
        np.testing.assert_allclose(own[rid], theirs[rid], atol=1e-5)                       # unit input: identical
    other = LocalVectorIndex(":memory:")                                                   # non-unit input: we normalise first
    cids = [r[0] for r in m.conn.execute("SELECT chunk_id FROM chunks WHERE recording_id='rec-b' OR recording_id='rec-c' "
                                         "ORDER BY chunk_id")]
    vecs = np.array([[10.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    other.upsert(cids, vecs, [{"recording_id": "x"}] * 2)
    with_one = gs.video_centroids(other, m.conn)
    assert set(with_one) == {"rec-b", "rec-c"}
    np.testing.assert_allclose(sorted(float(np.linalg.norm(v)) for v in with_one.values()), [1.0, 1.0], atol=1e-6)
    other.close()


def test_records_follow_protocol_and_hold_no_text(world, tmp_path):
    m, idx, emb = world
    queries = [{"query_id": "Q1", "text": CROSS_Q, "principal": None}, {"query_id": "Q2", "text": SINGLE_Q, "principal": None}]
    out = tmp_path / "runs_B.jsonl"
    summary = gs.run_experiment(m.conn, idx, emb, queries, ["B"], gs.ExperimentConfig(), out, explicit_arm_b=True)
    raw = out.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [r["query_id"] for r in rows] == ["Q1", "Q2"] and summary["queries"] == 2
    for r in rows:
        assert set(gs.RECORD_KEYS) <= set(r)
        assert r["arm"] == "B" and r["intent"] in ("single", "cross_video") and isinstance(r["fallback"], bool)
        assert set(r["candidate_chunk_ids_l0"]) <= set(r["candidate_chunk_ids_union"])
        assert [e["rank"] for e in r["evidence"]] == list(range(1, len(r["evidence"]) + 1))
        assert all({"chunk_id", "recording_id", "rank", "source_branch"} <= set(e) for e in r["evidence"])
        assert len(r["config_hash"]) == len(r["corpus_hash"]) == 64
        assert sum(not e["context"] for e in r["evidence"]) <= 20 and len(r["cited_chunk_ids"]) <= 10
    bodies = [b for (b,) in m.conn.execute("SELECT body FROM chunks")]
    assert not any(b in raw for b in bodies) and "pricing" not in raw and "meetings" not in raw and "approval" not in raw
    assert "text" not in {k for r in rows for k in r} and "question" not in raw.lower()


def test_run_is_deterministic_apart_from_latency(world):
    def stable(res):
        return {k: v for k, v in res.items() if k != "retrieval_latency_ms"}
    for arm in gs.ARMS:
        assert stable(run(arm, world)) == stable(run(arm, world))


def test_multi_arm_run_writes_one_file_per_arm_and_shuffle_keeps_output_order(world, tmp_path):
    m, idx, emb = world
    queries = [{"query_id": f"Q{i}", "text": q, "principal": None} for i, q in enumerate([CROSS_Q, SINGLE_Q, "onboarding"])]
    s1 = gs.run_experiment(m.conn, idx, emb, queries, ["A", "A+", "B"], gs.ExperimentConfig(), tmp_path / "x", shuffle_seed=7,
                           explicit_arm_b=True)
    s2 = gs.run_experiment(m.conn, idx, emb, queries, ["A", "A+", "B"], gs.ExperimentConfig(), tmp_path / "y",
                           explicit_arm_b=True)
    assert set(s1["files"]) == {"A", "A+", "B"} and s1["config_hash"] == s2["config_hash"]
    for arm in ("A", "A+", "B"):
        r1 = [json.loads(x) for x in Path(s1["files"][arm]).read_text().splitlines()]
        r2 = [json.loads(x) for x in Path(s2["files"][arm]).read_text().splitlines()]
        assert [r["query_id"] for r in r1] == ["Q0", "Q1", "Q2"]
        assert [r["evidence"] for r in r1] == [r["evidence"] for r in r2]               # order of execution does not change results
    with pytest.raises(ValueError):
        gs.run_experiment(m.conn, idx, emb, queries, ["Z"], gs.ExperimentConfig(), tmp_path / "z")


def test_principals_use_grants_and_unknown_principal_fails_closed(world, tmp_path):
    m, idx, emb = world
    queries = [{"query_id": "Q1", "text": CROSS_Q, "principal": "p_limited"}]
    grants = {"p_limited": ["rec-b", "rec-c"], "p_all": None}
    gs.run_experiment(m.conn, idx, emb, queries, ["A+"], gs.ExperimentConfig(), tmp_path / "o.jsonl", grants=grants)
    row = json.loads((tmp_path / "o.jsonl").read_text())
    assert {e["recording_id"] for e in row["evidence"]} <= {"rec-b", "rec-c"} and row["principal"] == "p_limited"
    with pytest.raises(ValueError):
        gs.run_experiment(m.conn, idx, emb, queries, ["A+"], gs.ExperimentConfig(), tmp_path / "p.jsonl",
                          grants={"someone_else": None})
    s = gs.run_experiment(m.conn, idx, emb, queries, ["A+"], gs.ExperimentConfig(), tmp_path / "q.jsonl")
    assert s["principals_without_grants"] == 1                                              # reported, not silent


def test_query_loading_formats(tmp_path):
    new = tmp_path / "gold.jsonl"
    new.write_text(json.dumps({"query_id": "V-1", "text": "Which meetings covered topic X?", "relevant_chunk_ids": ["c"],
                               "evaluation_principal": "p1"}) + "\n" + json.dumps({"text": "Second?"}) + "\n", encoding="utf-8")
    got = gs.load_experiment_queries(new)
    assert [(q["query_id"], q["principal"]) for q in got] == [("V-1", "p1"), ("Q-002", None)]
    assert "relevant_chunk_ids" not in got[0]                                                 # labels are never read
    legacy = gs.load_experiment_queries(GOLD)
    assert legacy and all(q["text"] and q["query_id"].startswith("Q") for q in legacy)
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"query_id":"a","text":"x"}\n{"query_id":"a","text":"y"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        gs.load_experiment_queries(dup)


def test_cli_help_runs_and_never_needs_data():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "global_search_experiment.py"), "run", "--help"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "--arm" in r.stdout and "--shuffle-seed" in r.stdout


# ---- arm A vs the existing evaluation (Gate 0) ----------------------------------------------------------------------------
EVAL_QUERIES = [
    {"query": SINGLE_Q, "relevant": [{"recording_id": "rec-a", "contains": "margin floor details"}]},
    {"query": "pricing approval policy regional director", "relevant": [{"recording_id": "rec-c", "contains": "regional director"}]},
    {"query": "Which meetings discussed the pricing discount approval policy?",
     "relevant": [{"recording_id": "rec-b", "contains": "another group"}, {"recording_id": "rec-c", "contains": "briefly"}]},
    {"query": "onboarding account permissions", "relevant": [{"recording_id": "rec-d", "contains": "account permissions"}]},
    {"query": "forecast budget", "relevant": [{"recording_id": "rec-e", "contains": "budget forecast"}]},
    {"query": "zzzz qqqq nothing here", "relevant": [], "expect_abstain": True},
    {"query": "permissions pricing quantum", "relevant": [], "expect_abstain": True},
    {"query": "onboarding spreadsheet", "relevant": [], "expect_abstain": True},
]


def _metrics_from_records(conn, queries, records):
    """The evaluation's own definitions applied to arm A's JSONL: passage-level (one passage = one result) recall any-style,
    MRR, hit@1; false_confidence / confident_recall from `answer_abstained`."""
    from meeting_rag.evaluation import retrieval_eval as ev
    rec5, rr, hit1, confident, false_conf = [], [], [], [], []
    for q, r in zip(queries, records):
        ps = [set(p["chunk_ids"]) for p in r["passages"]][:5]
        if q.get("expect_abstain"):
            false_conf.append(not r["answer_abstained"])
            continue
        rel = ev._relevant_ids(conn, q["relevant"])
        allp = [set(p["chunk_ids"]) for p in r["passages"]]
        first = next((n for n, p in enumerate(allp, 1) if p & rel), None)
        rec5.append(len(rel & set().union(*ps)) / len(rel) if ps and rel else 0.0)
        rr.append(1 / first if first else 0.0)
        hit1.append(1.0 if allp[:1] and allp[0] & rel else 0.0)
        confident.append((not r["answer_abstained"]) and first is not None)
    mean = lambda xs: round(sum(xs) / len(xs), 4)       # noqa: E731
    return {"recall_at_5": mean(rec5), "mrr": mean(rr), "hit_at_1": mean(hit1), "confident_recall": mean(confident),
            "false_confidence": mean(false_conf)}


def test_arm_a_metrics_equal_the_existing_eval(world):
    from meeting_rag.evaluation import retrieval_eval as ev
    m, idx, emb = world
    report = ev.evaluate(m.conn, EVAL_QUERIES, 5, lambda q, k: evidence.answer(m.conn, idx, emb, q, top_k=k))
    cfg = gs.ExperimentConfig().with_models(emb)
    records = [gs.make_record(f"Q{i}", gs.run_query("A", m.conn, idx, emb, q["query"], cfg), cfg, "c")
               for i, q in enumerate(EVAL_QUERIES)]
    mine = _metrics_from_records(m.conn, EVAL_QUERIES, records)
    for key, value in mine.items():
        assert value == report[key], key
    for q, r in zip(EVAL_QUERIES, records):                                       # eval's per-query status <-> record flags
        assert r["abstained_strict"] == (r["status"] == "INSUFFICIENT_EVIDENCE")
        assert r["answer_abstained"] == (r["status"] != "EVIDENCE_FOUND")
        assert r["passages"] and r["evidence"][0]["context"] is False or not r["evidence"]


def test_record_flags_distinguish_partial_from_insufficient(world):
    m, idx, emb = world
    res = run("A", world, "zzzz qqqq nothing here")
    assert res["status"] == "INSUFFICIENT_EVIDENCE" and res["answer_abstained"] and res["abstained_strict"]
    assert res["evidence"] == [] and res["top_strength"] is None and res["cited_chunk_ids"] == []
    ok = run("A", world, SINGLE_Q)
    assert ok["status"] == "EVIDENCE_FOUND" and not ok["answer_abstained"] and ok["top_strength"] == "strong"
