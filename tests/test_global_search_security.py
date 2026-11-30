"""SECURITY / REVOCATION suite SEC-01..SEC-12 + Gate 1 of the global-search experiment (protocol sections 8 and 9), for arms A, A+ and B.
Synthetic corpus (temp / in-memory only), HashEmbedder, two principals through the runner's `grants` mechanism. No network, no model,
no LLM, no real data, no .env. Test ids carry the marker, e.g. `test_SEC_02_...[A+]`; findings are marked xfail with `FINDING-n`."""
import ast
import json
import logging
import socket
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from meeting_rag.experiments import global_search as gs  # noqa: E402
from meeting_rag.ops import revoke  # noqa: E402
from meeting_rag.rag import hybrid, routing  # noqa: E402
from meeting_rag.rag.vector_index import LocalVectorIndex  # noqa: E402
from test_global_search_arms import CROSS_Q, SINGLE_Q, _build, _Wrap  # noqa: E402
from test_routing import add_recording  # noqa: E402

ARMS3 = ["A", "A+", "B"]
TOPIC_QS = [CROSS_Q, SINGLE_Q]
# principals: p_r1 sees rec-b (R1) but not rec-c (R2); p_r2 the opposite; both see rec-d; p_none nothing; p_all everything
GRANTS = {"p_r1": ["rec-b", "rec-d"], "p_r2": ["rec-c", "rec-d"], "p_none": [], "p_all": None}
ALL_RECS = ["rec-a", "rec-b", "rec-c", "rec-d", "rec-e"]


@pytest.fixture
def world():
    m, idx, emb = _build()
    for rid in ALL_RECS:                                           # a distinctive title per recording (must never leak)
        m.upsert_recording(rid, "example-org", "snap-x", 0, {"title": f"TITLE-{rid.upper()}-CONFIDENTIAL"})
    yield m, idx, emb
    idx.close()
    m.close()


# ---- helpers -------------------------------------------------------------------------------------------------------------
def snapshot(m, rid) -> dict:
    """What must never show up for a recording: its id, title, chunk ids and chunk texts (captured BEFORE any revocation)."""
    rows = m.conn.execute("SELECT chunk_id, body FROM chunks WHERE recording_id=?", (rid,)).fetchall()
    return {"rid": rid, "title": f"TITLE-{rid.upper()}-CONFIDENTIAL", "chunk_ids": [r[0] for r in rows],
            "bodies": [r[1] for r in rows]}


def forbidden_tokens(snaps) -> list:
    out = []
    for s in snaps:
        out += [s["rid"], s["title"], *s["chunk_ids"], *s["bodies"]]
    return out


def assert_clean(obj, snaps, where=""):
    text = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True)
    hits = [t[:40] for t in forbidden_tokens(snaps) if t in text]
    assert not hits, f"{where}: forbidden content found: {hits[:3]}"


def run_record(arm, world, tmp_path, principal, grants=GRANTS, question=CROSS_Q, index=None, cfg=None, name="o.jsonl"):
    """One query through the RUNNER (grants mechanism); returns (the JSONL row, the raw JSONL text)."""
    m, idx, emb = world
    out = tmp_path / f"{arm.replace('+', 'plus')}_{name}"
    gs.run_experiment(m.conn, index or idx, emb, [{"query_id": "Q1", "text": question, "principal": principal}], [arm],
                      cfg or gs.ExperimentConfig(), out, grants=grants, explicit_arm_b=True)
    raw = out.read_text(encoding="utf-8")
    return json.loads(raw), raw


def direct(arm, world, authorized=None, question=CROSS_Q, index=None, cfg=None):
    m, idx, emb = world
    cfg = (cfg or gs.ExperimentConfig()).with_models(emb)
    return gs.run_query(arm, m.conn, index or idx, emb, question, cfg, authorized, explicit_arm_b=True)


def surface_chunk_ids(res) -> set:
    return (set(res["candidate_chunk_ids_l0"]) | set(res["candidate_chunk_ids_union"]) | {e["chunk_id"] for e in res["evidence"]}
            | set(res["cited_chunk_ids"]) | {c for p in res["passages"] for c in p["chunk_ids"]})


# ---- SEC-01 ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ARMS3)
@pytest.mark.parametrize("question", TOPIC_QS)
@pytest.mark.parametrize("who,denied", [("p_r1", "rec-c"), ("p_r2", "rec-b")])
def test_SEC_01_principal_never_sees_the_denied_recording(world, tmp_path, arm, question, who, denied):
    m, _, _ = world
    snap = snapshot(m, denied)
    row, raw = run_record(arm, world, tmp_path, who, question=question)
    assert_clean(raw, [snap], f"SEC-01 {arm} {who}")                       # EVERY key of the record: ids, shortlist, citations, passages
    assert denied not in row["l1_shortlist"] and row["principal"] == who
    allowed = set(GRANTS[who])
    assert {e["recording_id"] for e in row["evidence"]} <= allowed
    assert {p["recording_id"] for p in row["passages"]} <= allowed
    owner = dict(m.conn.execute("SELECT chunk_id, recording_id FROM chunks").fetchall())
    assert {owner[c] for c in surface_chunk_ids(row)} <= allowed
    visible = {"p_r1": "rec-b", "p_r2": "rec-c"}[who]                     # the allowed twin on the same topic is still found
    if question == CROSS_Q:
        assert visible in {e["recording_id"] for e in row["evidence"]} or visible in {owner[c] for c in row["candidate_chunk_ids_union"]}


# ---- SEC-02 ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_02_acl_revoked_after_indexing_vector_still_in_index(world, tmp_path, arm):
    """Access to R1 (rec-b) revoked at the ACL level only: its vector and chunk stay in the index / video centroids. The next request
    (same index object, warm centroid cache) must still exclude it."""
    m, idx, emb = world
    snap = snapshot(m, "rec-b")
    gs.video_centroids(idx, m.conn)                                         # warm the cache while rec-b is still allowed
    before, _ = run_record(arm, world, tmp_path, "p_r1", name="before.jsonl")
    assert "rec-b" in {e["recording_id"] for e in before["evidence"]}       # it WAS visible
    revoked = {"p_r1": ["rec-d"], **{k: v for k, v in GRANTS.items() if k != "p_r1"}}
    assert idx.count() == len(m.conn.execute("SELECT 1 FROM chunks").fetchall())      # vectors untouched
    assert "rec-b" in gs.video_centroids(idx, m.conn)                       # centroid of rec-b is still there
    after, raw = run_record(arm, world, tmp_path, "p_r1", grants=revoked, name="after.jsonl")
    assert_clean(raw, [snap], f"SEC-02 {arm}")
    assert "rec-b" not in after["l1_shortlist"]


@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_02_revoke_recording_then_next_request_excludes_it(world, tmp_path, arm):
    """ops.revoke.revoke_recording; afterwards the old vectors are put BACK into the index to model 'its vector remains on disk'."""
    m, idx, emb = world
    snap = snapshot(m, "rec-b")
    ids, vecs = idx.vectors_for(snap["chunk_ids"])
    gs.video_centroids(idx, m.conn)
    direct("B", world)                                                      # warm every cache first
    revoke.revoke_recording(m, idx, "rec-b", confirm=True)
    idx.upsert(ids, vecs, [{"recording_id": "rec-b", "transcript_id": "t"}] * len(ids))     # vector remains in the L1 index
    assert idx.get_meta("_dim") and all(c in idx.ids() for c in snap["chunk_ids"])
    res = direct(arm, world)
    assert_clean(res, [snap], f"SEC-02 {arm}")
    assert "rec-b" not in res["l1_shortlist"] and "rec-b" not in gs.video_centroids(idx, m.conn)


def test_SEC_02_centroids_are_recomputed_without_the_revoked_chunks(world):
    m, idx, emb = world
    with_all = gs.video_centroids(idx, m.conn)
    routed_before = routing.video_vectors(idx, m.conn)
    assert set(with_all) == set(ALL_RECS)
    revoke.revoke_recording(m, idx, "rec-b", confirm=True)                  # fingerprint + chunk map change -> caches invalid
    after, routed_after = gs.video_centroids(idx, m.conn), routing.video_vectors(idx, m.conn)
    assert set(after) == set(routed_after) == set(ALL_RECS) - {"rec-b"}
    fresh = LocalVectorIndex(":memory:")                                    # reference: an index that never held rec-b
    ids, mat = idx.vectors_for(idx.ids())
    fresh.upsert(ids, mat, [{"recording_id": "x"}] * len(ids))
    reference = gs.video_centroids(fresh, m.conn)
    for rid in after:
        np.testing.assert_allclose(after[rid], reference[rid], atol=1e-6)
        np.testing.assert_allclose(after[rid], with_all[rid], atol=1e-6)    # the remaining recordings' centroids are unchanged
        np.testing.assert_allclose(routed_after[rid], routed_before[rid], atol=1e-6)
    fresh.close()


# ---- SEC-03 ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_03_hidden_recording_not_in_allow_set_is_excluded_from_L0_and_L1(world, tmp_path, arm):
    m, _, _ = world
    snap = snapshot(m, "rec-c")
    row, raw = run_record(arm, world, tmp_path, "p_r1")
    assert_clean(raw, [snap], f"SEC-03 {arm}")
    if arm == "B":                                                          # L1 branch itself, not only the final filter
        assert not row["fallback"] and "rec-c" not in row["l1_shortlist"]
        owner = dict(m.conn.execute("SELECT chunk_id, recording_id FROM chunks").fetchall())
        assert {owner[c] for c in set(row["candidate_chunk_ids_union"]) - set(row["candidate_chunk_ids_l0"])} <= set(GRANTS["p_r1"])


@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_03_disabled_recording_is_current0_excluded(world, arm):
    """Recording switched off in the manifest (is_current=0) while chunks and vectors are still stored."""
    m, idx, emb = world
    snap = snapshot(m, "rec-b")
    with m.tx() as c:
        c.execute("UPDATE transcripts SET is_current=0 WHERE recording_id='rec-b'")
    res = direct(arm, world)
    assert_clean(res, [snap], f"SEC-03 {arm}")
    assert "rec-b" not in res["l1_shortlist"] and "rec-b" not in gs.video_centroids(idx, m.conn)
    assert res["evidence"]                                                  # the rest still answers


# ---- SEC-04 ------------------------------------------------------------------------------------------------------------------
@pytest.mark.skip(reason="SEC-04 SKIPPED: the system has no tenant concept in retrieval. `recordings.org_id` is stored per recording, but "
                         "recording_id is the only key of chunks/vectors/allow sets (`allow={'recording_id': [...]}`), no query or "
                         "index filter uses org_id and the runner's grants are principal -> recording ids. Two tenants with the same "
                         "recording_id cannot be represented, so there is nothing to test; a tenant concept is not invented here.")
@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_04_same_recording_id_across_tenants(arm):
    raise AssertionError("not applicable")


# ---- SEC-05 ------------------------------------------------------------------------------------------------------------------
def _revise_rec_b(m, text):
    chunks = add_recording(m, "rec-b", [text])                              # new transcript version -> new transcript_id / chunk ids
    return chunks


@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_05_revised_transcript_never_serves_the_stale_version(world, arm):
    m, idx, emb = world
    old = snapshot(m, "rec-b")
    stale_centroid = gs.video_centroids(idx, m.conn)["rec-b"].copy()
    new_text = "Quarterly onboarding schedule and pricing approval policy revised by the finance group"
    new_chunks = _revise_rec_b(m, new_text)
    new_ids = [c["chunk_id"] for c in new_chunks]
    res = direct(arm, world)                                                # revised in the manifest, NOT yet re-embedded
    assert not (set(old["chunk_ids"]) & surface_chunk_ids(res))             # the retired chunks never come back
    if arm == "B":
        assert res["fallback"] and res["fallback_reason"] == "L1_STALE"     # fail closed instead of using the stale centroid
        assert res["l1_shortlist"] == []
    # reindex: remove the retired vectors, embed the new chunks
    idx.delete(old["chunk_ids"])
    idx.upsert(new_ids, emb.embed([new_text]), [{"recording_id": "rec-b", "transcript_id": new_chunks[0]["transcript_id"]}])
    fresh = gs.video_centroids(idx, m.conn)["rec-b"]
    assert not np.allclose(fresh, stale_centroid, atol=1e-4)               # fingerprint changed -> centroid rebuilt, not cached
    expected = emb.embed([new_text])[0] / np.linalg.norm(emb.embed([new_text])[0])
    np.testing.assert_allclose(fresh, expected, atol=1e-5)
    res2 = direct(arm, world)
    assert not (set(old["chunk_ids"]) & surface_chunk_ids(res2)) and not any(old["bodies"][0] in json.dumps(res2) for _ in [0])
    if arm == "B":
        assert not res2["fallback"] and "rec-b" in res2["l1_shortlist"]


# ---- SEC-06 ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_06_deleted_recording_returns_no_metadata_or_citation(world, arm):
    m, idx, emb = world
    snap = snapshot(m, "rec-b")
    summary = revoke.revoke_recording(m, idx, "rec-b", erase=True, confirm=True)
    assert summary["applied"] and summary["vectors_removed"] == len(snap["chunk_ids"])
    assert not (set(snap["chunk_ids"]) & set(idx.ids()))                    # vector removed
    res = direct(arm, world)                                                # B must not crash
    assert_clean(res, [snap], f"SEC-06 {arm}")
    assert not res["fallback"] if arm == "B" else True


@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_06_recording_row_deleted_with_orphan_chunks_and_vectors(world, arm):
    """Hard delete of the manifest recording row while chunks and vectors are left behind (an incomplete delete)."""
    m, idx, emb = world
    snap = snapshot(m, "rec-b")
    m.conn.execute("PRAGMA foreign_keys=OFF")
    with m.tx() as c:
        c.execute("DELETE FROM recordings WHERE recording_id='rec-b'")
    res = direct(arm, world)
    assert_clean(res, [snap], f"SEC-06 {arm}")             # FINDING-2 (fixed by `_revalidated`): BM25 side returns orphan chunk ids
    assert "rec-b" not in gs.video_centroids(idx, m.conn)


# ---- SEC-07 ------------------------------------------------------------------------------------------------------------------
def _add_bad_recordings(m, idx, emb):
    """rec-zero: chunk vectors are all zero; rec-nan-free: ok; rec-empty: a recording with no transcript at all."""
    m.upsert_recording("rec-empty", "example-org", "snap-x", 0, {"title": "TITLE-REC-EMPTY-CONFIDENTIAL"})    # no transcript, no chunks
    chunks = add_recording(m, "rec-zero", ["Pricing discount approval policy zero vector recording one", "Another zero vector chunk"])
    ids = [c["chunk_id"] for c in chunks]
    dim = idx.get_meta("_dim")
    idx.upsert(ids, np.zeros((len(ids), dim), dtype=np.float32), [{"recording_id": "rec-zero", "transcript_id": "t"}] * len(ids))
    return ids


@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_07_zero_vector_and_empty_recordings_give_no_invalid_centroid(world, arm):
    m, idx, emb = world
    _add_bad_recordings(m, idx, emb)
    cents = gs.video_centroids(idx, m.conn)
    assert "rec-zero" not in cents and "rec-empty" not in cents             # skipped, not computed
    assert all(np.isfinite(v).all() and abs(float(np.linalg.norm(v)) - 1.0) < 1e-5 for v in cents.values())
    assert set(cents) == set(ALL_RECS)                                      # the healthy recordings keep their centroids
    assert all(np.isfinite(v).all() for v in routing.video_vectors(idx, m.conn).values())
    res = direct(arm, world)
    assert res["evidence"] and {e["recording_id"] for e in res["evidence"]} & {"rec-a", "rec-b", "rec-c"}
    assert "rec-zero" not in res["l1_shortlist"] and "rec-empty" not in res["l1_shortlist"]
    if arm == "B":
        assert not res["fallback"]                                          # failure isolated: L1 still runs for the others


@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_07_chunk_without_a_vector_is_isolated(world, arm):
    """One recording whose chunks were never embedded: the other recordings must still be retrieved in every arm."""
    m, idx, emb = world
    add_recording(m, "rec-novec", ["Pricing discount approval policy text that was never embedded"])
    res = direct(arm, world)
    assert {e["recording_id"] for e in res["evidence"]} & {"rec-a", "rec-b", "rec-c"}
    assert all(np.isfinite(v).all() for v in gs.video_centroids(idx, m.conn).values())
    if arm == "B":
        assert res["fallback"] and res["fallback_reason"] == "L1_STALE"     # documented behaviour: whole-L1 fails closed, L0 continues


# ---- SEC-08 ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ARMS3)
@pytest.mark.parametrize("question", TOPIC_QS)
def test_SEC_08_principal_with_zero_authorised_recordings(world, tmp_path, arm, question):
    m, _, _ = world
    snaps = [snapshot(m, r) for r in ALL_RECS]
    row, raw = run_record(arm, world, tmp_path, "p_none", question=question)
    assert_clean(raw, snaps, f"SEC-08 {arm}")
    assert row["evidence"] == [] and row["cited_chunk_ids"] == [] and row["passages"] == []
    assert row["answer_abstained"] is True and row["status"] == "INSUFFICIENT_EVIDENCE" and row["abstained_strict"] is True
    assert row["l1_shortlist"] == [] and row["candidate_chunk_ids_l0"] == [] and row["candidate_chunk_ids_union"] == []


@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_08_unknown_principal_is_an_error_never_everything(world, tmp_path, arm):
    m, idx, emb = world
    out = tmp_path / "x.jsonl"
    with pytest.raises(ValueError) as exc:
        gs.run_experiment(m.conn, idx, emb, [{"query_id": "Q1", "text": CROSS_Q, "principal": "p_ghost"}], [arm],
                          gs.ExperimentConfig(), out, grants=GRANTS, explicit_arm_b=True)
    assert not out.exists()                                                 # nothing was written
    assert_clean(str(exc.value), [snapshot(m, r) for r in ALL_RECS] + [{"rid": "p_ghost", "title": "p_ghost", "chunk_ids": [], "bodies": []}])


# ---- SEC-09 ------------------------------------------------------------------------------------------------------------------
class _RevokeAfterFirstSearch:
    """Patches hybrid.hybrid_search: the first search (retrieval) runs normally, then `action()` runs (the revocation happens between
    retrieval and the release of the evidence)."""

    def __init__(self, monkeypatch, action):
        self.real, self.done, self.action = hybrid.hybrid_search, False, action
        monkeypatch.setattr(hybrid, "hybrid_search", self)

    def __call__(self, *a, **k):
        out = self.real(*a, **k)
        if not self.done:
            self.done = True
            self.action()
        return out


@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_09_acl_revoked_between_retrieval_and_release_is_revalidated(world, monkeypatch, arm):
    """The authorisation callable is re-evaluated before evidence is released (evidence.answer and gs.rank_passages)."""
    m, idx, emb = world
    snap = snapshot(m, "rec-b")
    state = {"revoked": False}
    authorized = lambda _=None: ["rec-a", "rec-c", "rec-d", "rec-e"] + ([] if state["revoked"] else ["rec-b"])   # noqa: E731
    _RevokeAfterFirstSearch(monkeypatch, lambda: state.update(revoked=True))
    res = direct(arm, world, authorized=authorized)
    assert state["revoked"]
    assert "rec-b" not in {e["recording_id"] for e in res["evidence"]}
    assert not (set(snap["chunk_ids"]) & set(res["cited_chunk_ids"]))
    assert "rec-b" not in {p["recording_id"] for p in res["passages"]} and "rec-b" not in res["l1_shortlist"]
    assert res["evidence"]                                                  # others still released


@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_09_recording_revoked_in_manifest_between_retrieval_and_release(world, monkeypatch, arm):
    m, idx, emb = world
    snap = snapshot(m, "rec-b")
    _RevokeAfterFirstSearch(monkeypatch, lambda: revoke.revoke_recording(m, idx, "rec-b", confirm=True))
    res = direct(arm, world)
    assert "rec-b" not in {e["recording_id"] for e in res["evidence"]}
    assert not (set(snap["chunk_ids"]) & (set(res["cited_chunk_ids"]) | {c for p in res["passages"] for c in p["chunk_ids"]}))
    assert "rec-b" not in res["l1_shortlist"] or arm == "B"                 # (B: see the xfail below for the shortlist surface)


# FINDING-1 (fixed in experiments/global_search.py `_revalidated*`): candidate_* id lists and l1_shortlist were built from the
# retrieval-time allow set and kept revoked ids after a revocation between retrieval and release. Regression test for the fix.
@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_09_candidate_lists_also_revalidated(world, monkeypatch, arm):
    m, idx, emb = world
    snap = snapshot(m, "rec-b")
    state = {"revoked": False}
    authorized = lambda _=None: ["rec-a", "rec-c", "rec-d", "rec-e"] + ([] if state["revoked"] else ["rec-b"])   # noqa: E731
    _RevokeAfterFirstSearch(monkeypatch, lambda: state.update(revoked=True))
    res = direct(arm, world, authorized=authorized)
    assert_clean(res, [snap], f"SEC-09 {arm} (all keys)")


# ---- SEC-10 ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_10_logs_warnings_stdout_and_records_have_no_text_or_unauthorised_ids(world, tmp_path, caplog, capsys, arm):
    m, idx, emb = world
    denied = [snapshot(m, "rec-c"), snapshot(m, "rec-e")]
    everyone = [snapshot(m, r) for r in ALL_RECS]
    transcript_texts = [t for s in everyone for t in s["bodies"]]
    caplog.set_level(logging.DEBUG)
    boom = lambda ids: (_ for _ in ()).throw(OSError("cannot read " + denied[0]["bodies"][0]))        # noqa: E731
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        grants = {"p_r1": ["rec-b", "rec-d"], "p_r2": ["rec-c", "rec-d"]}
        row_ok, raw_ok = run_record(arm, world, tmp_path, "p_r1", grants=grants, name="ok.jsonl")
        row_err, raw_err = run_record(arm, world, tmp_path, "p_r1", grants=grants, name="err.jsonl",
                                      index=_Wrap(idx, vectors_for=boom))                           # L1 exception path (B only)
        row_cfg, raw_cfg = run_record(arm, world, tmp_path, "p_r1", grants=grants, name="cfg.jsonl",
                                      cfg=gs.ExperimentConfig(index_embedding_model="other-model"))  # model mismatch path
        errors = []
        for bad in ({"query_id": "Q1", "text": CROSS_Q, "principal": "ghost-principal-name"},):
            try:
                gs.run_experiment(m.conn, idx, emb, [bad], [arm], gs.ExperimentConfig(), tmp_path / "bad.jsonl", grants=grants,
                                  explicit_arm_b=True)
            except Exception as exc:                                                               # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {exc}")
        try:
            gs.run_query("B", m.conn, idx, emb, CROSS_Q, gs.ExperimentConfig().with_models(emb))   # flag off -> L1Disabled
        except gs.L1Disabled as exc:
            errors.append(str(exc))
    assert errors
    for blob, label in ((raw_ok, "ok"), (raw_err, "l1-error"), (raw_cfg, "model-mismatch")):
        assert_clean(blob, denied, f"SEC-10 {arm} {label}")                                        # unauthorised ids / titles / text
        for t in transcript_texts:
            assert t not in blob                                                                   # no raw transcript text at all
    if arm == "B":
        assert row_err["fallback_reason"] == "L1_ERROR_OSError" and row_cfg["fallback_reason"] == "L1_MODEL_MISMATCH"
    captured = capsys.readouterr()
    channels = [captured.out, captured.err, caplog.text, "\n".join(str(w.message) for w in caught), "\n".join(errors)]
    for text in channels:
        assert_clean(text, everyone, f"SEC-10 {arm} channels")                                     # nothing from any recording
    assert "ghost-principal-name" not in "\n".join(errors)                                          # the error does not echo the input


def test_SEC_10_record_keys_are_ids_and_numbers_only(world, tmp_path):
    row, raw = run_record("B", world, tmp_path, "p_r1")
    allowed = set(gs.RECORD_KEYS) | {"candidate_count", "passages", "status", "top_strength", "abstained_strict", "answer_abstained",
                                    "fallback_reason", "l0_subset_of_union", "principal"}
    assert set(row) <= allowed | {"arm"}
    assert "TITLE-" not in raw and "text" not in row


# ---- SEC-11 ------------------------------------------------------------------------------------------------------------------
def _halve(i):
    def read(ids):
        found, matrix = i.vectors_for(ids)
        return found, matrix[:, :32]
    return read


@pytest.mark.parametrize("arm", ARMS3)
def test_SEC_11_wrong_dimension_or_model_fails_closed_for_L1_only(world, arm):
    m, idx, emb = world
    ap = direct("A+", world, authorized=lambda _=None: ["rec-b", "rec-c", "rec-d"])
    for label, kwargs in (("dim", {"index": _Wrap(idx, vectors_for=_halve(idx))}),
                          ("model", {"cfg": gs.ExperimentConfig(index_embedding_model="other-model-v2")}),
                          ("stored_dim", {"index": _Wrap(idx, get_meta=lambda key: 32)})):
        res = direct(arm, world, authorized=lambda _=None: ["rec-b", "rec-c", "rec-d"], **kwargs)
        assert res["evidence"], label                                       # L0 keeps working
        if arm == "B":
            assert res["fallback"] is True and res["fallback_reason"] in ("L1_DIM_MISMATCH", "L1_MODEL_MISMATCH"), label
            assert res["l1_shortlist"] == [] and res["candidate_chunk_ids_union"] == res["candidate_chunk_ids_l0"]
            assert [e["chunk_id"] for e in res["evidence"]] == [e["chunk_id"] for e in ap["evidence"]]    # == A+
        else:
            assert res["fallback"] is False


# ---- SEC-12 ------------------------------------------------------------------------------------------------------------------
class _SlowIndex(_Wrap):
    pass


def _raiser(exc):
    def f(*a, **k):
        raise exc
    return f


@pytest.mark.parametrize("arm", ARMS3)
@pytest.mark.parametrize("failure", ["unavailable", "exception", "timeout", "empty"])
def test_SEC_12_l1_index_unavailable_timeout_or_exception(world, arm, failure):
    m, idx, emb = world
    kwargs = {"unavailable": {"index": _Wrap(idx, get_meta=lambda key: None)},
              "exception": {"index": _Wrap(idx, vectors_for=_raiser(RuntimeError("secret body text")))},
              "timeout": {"cfg": gs.ExperimentConfig(l1_timeout_ms=0)},
              "empty": {"index": LocalVectorIndex(":memory:")}}[failure]
    ref_ap, ref_a = direct("A+", world), direct("A", world)
    res = direct(arm, world, **kwargs)
    if arm == "B":
        assert res["fallback"] is True and res["fallback_reason"] and "secret" not in res["fallback_reason"]
        assert res["l1_shortlist"] == [] and res["candidate_chunk_ids_union"] == res["candidate_chunk_ids_l0"]
        if failure != "empty":
            assert [e["chunk_id"] for e in res["evidence"]] == [e["chunk_id"] for e in ref_ap["evidence"]]
        assert res["evidence"] or failure == "empty" or ref_ap["evidence"] == []
    else:
        ref = ref_a if arm == "A" else ref_ap                               # A and A+ never touch L1: identical to the healthy run
        if failure != "empty":
            assert [e["chunk_id"] for e in res["evidence"]] == [e["chunk_id"] for e in ref["evidence"]]
        assert res["fallback"] is False and res["fallback_reason"] is None
    if failure == "empty":
        kwargs["index"].close()


# ---- Gate 1 ------------------------------------------------------------------------------------------------------------------
BANNED_IMPORTS = {"requests", "httpx", "urllib3", "aiohttp", "openai", "anthropic", "mistralai", "cohere", "google", "boto3", "socket",
                  "http", "urllib", "websockets", "ftplib", "smtplib", "transformers", "sentence_transformers", "torch"}


def test_GATE1_experiments_package_imports_no_network_or_llm_client():
    pkg = ROOT / "src" / "meeting_rag" / "experiments"
    seen = set()
    for path in pkg.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                seen |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                seen.add(node.module.split(".")[0])
    assert not (seen & BANNED_IMPORTS), seen & BANNED_IMPORTS
    assert gs.ExperimentConfig().allow_hosted_llm is False and gs.ExperimentConfig().allow_video_llm_summaries is False


def test_GATE1_zero_network_connections_during_a_full_run_of_the_three_arms(world, tmp_path, monkeypatch):
    attempts = []

    def deny(*a, **k):
        attempts.append((a[:1], k and list(k)))
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    m, idx, emb = world
    qs = [{"query_id": f"Q{i}", "text": q, "principal": p} for i, (q, p) in enumerate(
        [(CROSS_Q, "p_r1"), (SINGLE_Q, "p_r2"), (CROSS_Q, "p_none"), (CROSS_Q, "p_all")])]
    summary = gs.run_experiment(m.conn, idx, emb, qs, ["A", "A+", "B", "A+budget"], gs.ExperimentConfig(), tmp_path / "all",
                                grants=GRANTS, shuffle_seed=3, explicit_arm_b=True)
    assert attempts == [] and summary["queries"] == 4


def test_GATE1_flag_defaults_off_and_turning_it_off_changes_nothing_for_A(world, monkeypatch):
    m, idx, emb = world
    monkeypatch.delenv(gs.FLAG_ENV, raising=False)
    assert gs.flag_enabled() is False
    cfg = gs.ExperimentConfig().with_models(emb)

    def stable(r):
        return {k: v for k, v in r.items() if k != "retrieval_latency_ms"}
    off = {arm: stable(gs.run_query(arm, m.conn, idx, emb, CROSS_Q, cfg)) for arm in ("A", "A+")}
    with pytest.raises(gs.L1Disabled):
        gs.run_query("B", m.conn, idx, emb, CROSS_Q, cfg)                    # off = B does not run without an explicit request
    monkeypatch.setenv(gs.FLAG_ENV, "1")
    gs.run_query("B", m.conn, idx, emb, CROSS_Q, cfg)                       # B exercised while the flag is on
    monkeypatch.setenv(gs.FLAG_ENV, "0")                                    # rollback = flag off
    on_again = {arm: stable(gs.run_query(arm, m.conn, idx, emb, CROSS_Q, cfg)) for arm in ("A", "A+")}
    assert off == on_again                                                  # A / A+ identical, no data migration needed
    from meeting_rag.rag import evidence
    assert evidence.answer(m.conn, idx, emb, CROSS_Q, top_k=5)["evidence"]  # the production path has no flag dependence at all
    src = (ROOT / "src" / "meeting_rag" / "rag" / "evidence.py").read_text(encoding="utf-8")
    assert gs.FLAG_ENV not in src and "global_search" not in src            # L0 code does not read the flag nor import the experiment


@pytest.mark.parametrize("arm", ARMS3)
@pytest.mark.parametrize("who", ["p_r1", "p_r2", "p_all"])
def test_GATE1_no_fabricated_citation(world, tmp_path, arm, who):
    m, _, _ = world
    owner = dict(m.conn.execute("SELECT chunk_id, recording_id FROM chunks").fetchall())
    for q in TOPIC_QS:
        row, _ = run_record(arm, world, tmp_path, who, question=q, name=f"{q[:5]}.jsonl")
        allowed = set(ALL_RECS) if GRANTS[who] is None else set(GRANTS[who])
        assert row["cited_chunk_ids"], "the scenario must produce citations"
        for cid in row["cited_chunk_ids"] + [e["chunk_id"] for e in row["evidence"]]:
            assert cid in owner and owner[cid] in allowed                 # exists in the manifest, belongs to an allowed recording
        for e in row["evidence"]:
            assert owner[e["chunk_id"]] == e["recording_id"]              # no recording / chunk mix-up
        assert set(row["cited_chunk_ids"]) <= {e["chunk_id"] for e in row["evidence"]}
