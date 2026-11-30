"""Retrieval ARMS of the controlled global-search experiment (Inputs/RAG_Platform_Global_Search_Controlled_Experiment_Protocol.md,
sections 3, 4, 8, 10 WP2-WP3, 11.1). Local, deterministic, no LLM, no network, nothing persisted except the JSONL the caller asks for.

Arms
  A         the existing L0 path: `evidence.answer(...)` called as is (only its limits are raised so up to
            `candidate_budget_final` passages come back; the first passages are identical to the default call).
  A+        the SAME L0 candidate pool (`hybrid.hybrid_search`), the same merge / gate / sort as `evidence.answer`, then
            per-video diversification ONLY when the deterministic intent detector fires (`detect_intent`).
  B         A+ plus L1 expansion (protocol 4.3): L0 always runs; the video-centroid index picks `video_top_k` distinct recordings
            inside the authorised scope; chunk search runs ONLY inside them (<= `chunks_per_selected_video` each); union with L0,
            dedupe by chunk_id, provenance `source_branch`; the SAME downstream as A+. Fail closed: any L1 problem -> A+ for
            that query, flagged `fallback`; L1 never raises into L0.
  A+budget  sensitivity arm: A+ over a larger L0 pool, as large as B's effective candidate count for that query.

Nothing in rag/ or evaluation/ is changed. Records hold ids, numbers and branch labels only: no transcript text, no question text.
"""
import hashlib
import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from ..rag import evidence, hybrid, keyword as rag, routing

EXPERIMENT_ID = "platform_global_search_l1_v1"
FLAG_ENV = "L1_VIDEO_RETRIEVAL_ENABLED"
ARMS = ("A", "A+", "B", "A+budget")
ARM_FILE = {"A": "runs_A.jsonl", "A+": "runs_Aplus.jsonl", "B": "runs_B.jsonl", "A+budget": "runs_Aplusbudget.jsonl"}
_RETRIEVAL_DEFAULTS = evidence.RetrievalConfig()


class L1Disabled(RuntimeError):
    """Arm B / A+budget requested while the flag is off and the call is not an explicit request for the arm."""


class L1Unavailable(Exception):
    """The L1 stage cannot be used for this query. `code` is a fixed, safe label (never text from the data)."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def flag_enabled(environ=None) -> bool:
    """L1_VIDEO_RETRIEVAL_ENABLED; unset or anything but 1/true/yes/on means OFF."""
    value = (environ if environ is not None else os.environ).get(FLAG_ENV, "")
    return value.strip().lower() in ("1", "true", "yes", "on")


# ---- locked configuration ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExperimentConfig:
    """Protocol section 3 yaml keys, mapped to the REAL code. `candidate_budget_l0` is today's `RetrievalConfig.candidate_pool`
    (20, not the protocol's example 40): it is recorded, never silently replaced. `config_hash` = sha256 of the canonical JSON."""
    experiment_id: str = EXPERIMENT_ID
    production_flag: str = FLAG_ENV + "=false"
    snapshot_id: str = ""
    seed: int = 42
    candidate_budget_l0: int = _RETRIEVAL_DEFAULTS.candidate_pool      # passages' source pool of A (hybrid_search top_k)
    bm25_k: int = _RETRIEVAL_DEFAULTS.bm25_k
    dense_k: int = _RETRIEVAL_DEFAULTS.dense_k
    rrf_k: int = _RETRIEVAL_DEFAULTS.rrf_k
    expand: int = _RETRIEVAL_DEFAULTS.expand
    dense_strong: float = _RETRIEVAL_DEFAULTS.dense_strong
    dense_weak: float = _RETRIEVAL_DEFAULTS.dense_weak
    coverage_strong: float = _RETRIEVAL_DEFAULTS.coverage_strong
    coverage_weak: float = _RETRIEVAL_DEFAULTS.coverage_weak
    candidate_budget_final: int = 20            # evidence chunks listed per record, same for all arms (answer() caps at 20)
    video_top_k: int = 5                        # B only (sweep 3/5/10)
    chunks_per_selected_video: int = 8          # B only
    rerank_candidate_cap_b: int = 80            # union cap; never below the L0 pool size, so L0 is never dropped
    answer_evidence_max_chunks: int = 10        # chunks an answer generator may use: first N evidence chunks (cited_chunk_ids)
    per_video_cap: int = 2                      # A+/B: max chunks per recording per round-robin pass
    diversify_preserve_strength_tiers: bool = True   # relevance floor: weak passages never jump ahead of strong ones
    query_intent_router: str = "deterministic_regex_v1"
    l1_timeout_ms: int = 2000                   # B: L1 stage slower than this -> fallback to A+
    centroid: str = "unit_chunk_mean_unit"      # protocol 4.1
    query_embedding_model: str = ""             # filled from the embedder by the runner
    index_embedding_model: str = ""             # when set, must equal the query embedder name or L1 fails closed
    answer_model: str = "none_retrieval_only"
    answer_temperature: int = 0
    allow_video_llm_summaries: bool = False
    allow_hosted_llm: bool = False

    def __post_init__(self):
        if not 1 <= self.candidate_budget_final <= 20:
            raise ValueError("candidate_budget_final must be 1..20 (evidence.answer limit)")
        for name in ("candidate_budget_l0", "video_top_k", "chunks_per_selected_video", "per_video_cap",
                     "answer_evidence_max_chunks", "rerank_candidate_cap_b"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a whole number >= 1")

    def retrieval_config(self, candidate_pool=None) -> "evidence.RetrievalConfig":
        return evidence.RetrievalConfig(
            dense_strong=self.dense_strong, dense_weak=self.dense_weak, coverage_strong=self.coverage_strong,
            coverage_weak=self.coverage_weak, max_passages=self.candidate_budget_final,
            candidate_pool=candidate_pool or self.candidate_budget_l0, bm25_k=self.bm25_k, dense_k=self.dense_k,
            rrf_k=self.rrf_k, expand=self.expand)

    def canonical_json(self, arm=None) -> str:
        data = asdict(self)
        if arm is not None:
            data["arm"] = arm
        return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def config_hash(self, arm=None) -> str:
        return hashlib.sha256(self.canonical_json(arm).encode("utf-8")).hexdigest()

    def with_models(self, embedder) -> "ExperimentConfig":
        name = str(getattr(embedder, "name", ""))
        return replace(self, query_embedding_model=name, index_embedding_model=self.index_embedding_model or name)


def corpus_hash(conn) -> str:
    """sha256 over the sorted (recording_id, normalized_sha256) of every CURRENT transcript: hashes only, no text. Changes when a
    transcript is replaced, added or retired."""
    rows = conn.execute("SELECT recording_id, normalized_sha256 FROM transcripts WHERE is_current=1 "
                        "ORDER BY recording_id, normalized_sha256").fetchall()
    payload = "\n".join(f"{r[0]}|{r[1]}" for r in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---- deterministic cross-video intent detector (English only, no labels, no LLM) ---------------------------------
_NOUN = r"(?:meetings?|videos?|recordings?|calls?|sessions?)"
_CROSS_PATTERNS = tuple(re.compile(p) for p in (
    rf"\bwhich (?:\w+ ){{0,2}}{_NOUN}\b",
    rf"\b(?:in|at|during) (?:what|which) (?:\w+ ){{0,2}}{_NOUN}\b",
    rf"\bacross (?:all |the |these |our |multiple |different |several )?(?:\w+ )?{_NOUN}\b",
    rf"\ball (?:of )?(?:the |our |these )?(?:\w+ )?{_NOUN}\b",
    r"\b(?:every|each) (?:meeting|video|recording|call|session)\b",
    rf"\b(?:multiple|several|different|various|other|previous|earlier|past) {_NOUN}\b",
    rf"\bhow many {_NOUN}\b",
    rf"\bhow (?:did|has|have|does|do)\b.*\b(?:change|changed|evolve|evolved|shift|shifted|progress|progressed)\b",
    r"\bover time\b",
    r"\bover the (?:course|last|past|next) \w+\b",
    r"\bfrom one (?:meeting|call|session) to (?:the )?next\b",
    r"\b(?:history|timeline|evolution) of\b",
    r"\bwhere else\b",
))


def detect_intent(question: str) -> str:
    """"cross_video" when a rule fires, else "single". Pure function of the question text; version = config.query_intent_router."""
    text = " ".join(str(question).lower().split())
    return "cross_video" if any(p.search(text) for p in _CROSS_PATTERNS) else "single"


# ---- helpers ------------------------------------------------------------------------------------------------------
class _QueryCacheEmbedder:
    """Embeds each question once per query run (A, the L0 pool and every in-video search would otherwise repeat it)."""

    def __init__(self, base):
        self._base, self._cache = base, {}

    def __getattr__(self, name):
        return getattr(self._base, name)

    def embed(self, texts, is_query=False):
        if is_query and len(texts) == 1:
            if texts[0] not in self._cache:
                self._cache[texts[0]] = np.asarray(self._base.embed(texts, is_query=True))
            return self._cache[texts[0]].copy()
        return self._base.embed(texts, is_query=is_query)


def _allowed_set(allow):
    return None if allow is None else set(allow.get("recording_id") or [])


def _l0_pool(conn, index, embedder, question, cfg, allow, pool=None, rerank=None):
    pool = pool or cfg.candidate_budget_l0
    return hybrid.hybrid_search(conn, index, embedder, question, top_k=pool, allow=allow,
                                bm25_k=max(cfg.bm25_k, pool) if pool > cfg.candidate_budget_l0 else cfg.bm25_k,
                                dense_k=max(cfg.dense_k, pool) if pool > cfg.candidate_budget_l0 else cfg.dense_k,
                                rrf_k=cfg.rrf_k, rerank=rerank)


# ---- L1: centroids (protocol 4.1) and expansion (4.3) -----------------------------------------------------------------
def video_centroids(index, conn) -> dict:
    """{recording_id: c_v}: every chunk vector is L2-normalised, the normalised vectors are averaged, the mean is L2-normalised
    (protocol 4.1). Difference to `routing.video_vectors`: that function averages the stored vectors as they are (they are already
    unit length, enforced by the embedder, so results agree to float32 precision) and does not skip non-finite vectors; this one
    normalises explicitly and skips empty, zero or non-finite vectors. Only CURRENT chunks of existing recordings count (same
    mapping as routing). Cached on the index object by (fingerprint, chunk->recording map), so revoke / re-chunk / re-embed invalidate it."""
    reader = getattr(index, "vectors_for", None)
    if reader is None:
        raise L1Unavailable("L1_INDEX_UNSUPPORTED")
    pairs = routing._current_chunks(conn)
    fp = getattr(index, "fingerprint", None)
    key = None
    if fp is not None:
        key = (fp(), hashlib.sha256("\n".join(f"{c}|{r}" for c, r in pairs).encode("utf-8")).hexdigest())
        cached = getattr(index, "_gs_centroid_cache", None)
        if cached is not None and cached[0] == key:
            return dict(cached[1])
    ids, matrix = reader([c for c, _ in pairs])
    owner = dict(pairs)
    sums, counts = {}, {}
    for cid, vec in zip(ids, matrix):                       # sorted request order: deterministic float sums
        v = np.asarray(vec, dtype=np.float64)
        norm = float(np.linalg.norm(v))
        if not np.isfinite(norm) or norm == 0.0:
            continue
        rid = owner[cid]
        sums[rid] = sums.get(rid, 0.0) + v / norm
        counts[rid] = counts.get(rid, 0) + 1
    out = {}
    for rid in sorted(sums):
        mean = sums[rid] / counts[rid]
        norm = float(np.linalg.norm(mean))
        if np.isfinite(norm) and norm > 0.0:
            out[rid] = (mean / norm).astype(np.float32)
    if key is not None:
        try:
            index._gs_centroid_cache = (key, out)
        except AttributeError:
            pass
    return dict(out)


def _index_in_sync(conn, index) -> bool:
    """Same test as `indexing.index_health` (which wants the Manifest object; here only the connection is at hand): the stored
    vectors are exactly the vectors of the current chunks."""
    current = {r[0] for r in conn.execute(
        "SELECT c.chunk_id FROM chunks c JOIN transcripts t USING(transcript_id) WHERE t.is_current=1")}
    return bool(current) and current == set(index.ids())


def l1_shortlist(conn, index, embedder, question, cfg, allow) -> list:
    """Top `video_top_k` DISTINCT authorised recordings by cosine to the centroid. Raises L1Unavailable (safe code) when the
    video stage cannot be trusted: no readable index, empty index, stale index, wrong model or dimension."""
    if cfg.index_embedding_model and cfg.index_embedding_model != str(getattr(embedder, "name", "")):
        raise L1Unavailable("L1_MODEL_MISMATCH")
    if getattr(index, "vectors_for", None) is None:
        raise L1Unavailable("L1_INDEX_UNSUPPORTED")
    stored_dim = index.get_meta("_dim") if hasattr(index, "get_meta") else None
    if stored_dim is None or index.count() == 0:
        raise L1Unavailable("L1_INDEX_MISSING")
    qvec = np.asarray(embedder.embed([question], is_query=True)[0], dtype=np.float32).reshape(-1)
    if int(stored_dim) != qvec.shape[0]:
        raise L1Unavailable("L1_DIM_MISMATCH")
    if not _index_in_sync(conn, index):
        raise L1Unavailable("L1_STALE")
    centroids = video_centroids(index, conn)
    if not centroids:
        raise L1Unavailable("L1_INDEX_MISSING")
    if any(v.shape[0] != qvec.shape[0] for v in centroids.values()):
        raise L1Unavailable("L1_DIM_MISMATCH")
    return routing.route_videos(qvec, centroids, _allowed_set(allow), cfg.video_top_k)


def l1_expand(conn, index, embedder, question, cfg, allow, l0) -> tuple:
    """(shortlist, union candidates, l1_only_count). Chunk search runs only inside the shortlisted recordings, one search per
    recording (<= chunks_per_selected_video each); results are interleaved by in-video rank, then by video rank. Union = every L0
    candidate (order kept, `source_branch` ["L0"] or ["L0","L1"]) + new L1 chunks (["L1"]), capped at
    max(rerank_candidate_cap_b, len(L0)) by dropping L1 tail only. L1-only chunks get a synthetic rrf below every L0 chunk
    (single-list RRF as if appended after L0), because per-video fusion scores are not comparable with the global one."""
    start = time.perf_counter()
    shortlist = l1_shortlist(conn, index, embedder, question, cfg, allow)
    per_video = [hybrid.hybrid_search(conn, index, embedder, question, top_k=cfg.chunks_per_selected_video,
                                      allow={"recording_id": [rid]}, bm25_k=cfg.bm25_k, dense_k=cfg.dense_k,
                                      rrf_k=cfg.rrf_k) for rid in shortlist]
    if (time.perf_counter() - start) * 1000.0 > cfg.l1_timeout_ms:
        raise L1Unavailable("L1_TIMEOUT")
    l0_ids = {c["chunk_id"] for c in l0}
    in_l1 = set()
    ordered_l1 = []
    for rank in range(cfg.chunks_per_selected_video):
        for found in per_video:
            if rank < len(found):
                cand = found[rank]
                in_l1.add(cand["chunk_id"])
                if cand["chunk_id"] not in l0_ids and all(cand["chunk_id"] != o["chunk_id"] for o in ordered_l1):
                    ordered_l1.append(cand)
    room = max(cfg.rerank_candidate_cap_b, len(l0)) - len(l0)
    ordered_l1 = ordered_l1[:room]
    union = [{**c, "source_branch": ["L0", "L1"] if c["chunk_id"] in in_l1 else ["L0"]} for c in l0]
    for j, cand in enumerate(ordered_l1, start=1):
        union.append({**cand, "source_branch": ["L1"], "rrf_score": 1.0 / (cfg.rrf_k + len(l0) + j)})
    return shortlist, union, len(ordered_l1)


# ---- A+ / B downstream: identical for both ---------------------------------------------------------------------------
def diversify(units: list, cap: int = 2, preserve_tiers: bool = True) -> list:
    """Capped round-robin over recordings on CHUNK units (dicts with `recording_id` and `strength`), which arrive in the normal
    ranking order and already passed the evidence gate (relevance floor: nothing below the weak threshold ever enters; a unit
    inherits the strength of its passage). Recordings are visited in order of their best unit; per pass a recording gives at most
    `cap` units. With `preserve_tiers` strong units are interleaved first, then weak ones, so a weak chunk never jumps ahead of a
    strong one. Nothing is dropped: the result is a permutation of the input."""
    def round_robin(items):
        queues, order = {}, []
        for u in items:
            queues.setdefault(u["recording_id"], []).append(u)
            if u["recording_id"] not in order:
                order.append(u["recording_id"])
        out = []
        while any(queues.values()):
            for rid in order:
                out.extend(queues[rid][:cap])
                queues[rid] = queues[rid][cap:]
        return out
    if not preserve_tiers:
        return round_robin(units)
    return round_robin([u for u in units if u["strength"] == "strong"]) +         round_robin([u for u in units if u["strength"] != "strong"])


def rank_passages(conn, question, candidates, cfg, authorized=None, reranker=None) -> list:
    """Merge -> score -> evidence gate -> re-check -> sort, exactly as `evidence.answer` does (same helpers). Diversification is NOT done here: it happens on
    chunks, only for cross-video intent, in `_flatten`. L1-only passages sort after every L0 passage (the `routed` convention of
    `evidence.answer`). Each passage gets `scored_ids` (its own candidate chunks, best first) and `l1_only`."""
    rcfg = cfg.retrieval_config()
    terms = rag.query_terms(question)
    branch = {c["chunk_id"]: set(c.get("source_branch") or ["L0"]) for c in candidates}
    rrf = {c["chunk_id"]: c["rrf_score"] for c in candidates}
    passages = hybrid.merge_neighbors(conn, candidates, rcfg.expand)
    for p in passages:
        p["scored_ids"] = sorted((c for c in p["chunk_ids"] if c in branch), key=lambda c: (-rrf[c], c))
        p["l1_only"] = bool(p["scored_ids"]) and all("L0" not in branch[c] for c in p["scored_ids"])
        p["source_branch"] = sorted(set().union(*(branch[c] for c in p["scored_ids"]))) if p["scored_ids"] else []
    if reranker is not None and passages:
        for p, s in zip(passages, reranker(question, [p["scored_text"] for p in passages])):
            p["rerank_score"] = float(s)
    for p in passages:
        p["coverage"] = evidence._coverage(terms, p["scored_text"])
        p["strength"] = evidence._strength(p, rcfg)
    final_allow = evidence._allow(authorized)
    checked = [p for p in passages if p["strength"] and evidence._still_valid(conn, p, final_allow)]
    if reranker is None:
        checked.sort(key=lambda p: (p["l1_only"], p["strength"] != "strong", -p["rrf_score"], p["chunk_ids"][0]))
    else:
        checked.sort(key=lambda p: (p["l1_only"], p["strength"] != "strong", -p["rerank_score"], p["chunk_ids"][0]))
    return checked


def _passage_entries(passages, cfg) -> list:
    """Passage-aware evidence (what `evidence.answer` ranks): passages in rank order; inside a passage the chunks that were retrieval
    candidates come first (fused rank), the neighbour context chunks last (`context: true`). The budget candidate_budget_final counts
    candidate chunks only (context rides along with its passage), so a big passage cannot push the later passages out."""
    out, seen = [], set()
    for pr, p in enumerate(passages, start=1):
        cands = list(p["scored_ids"])
        for cid in cands + [c for c in p["chunk_ids"] if c not in cands]:
            if cid not in seen:
                seen.add(cid)
                out.append({"chunk_id": cid, "recording_id": p["recording_id"], "rank": len(out) + 1, "passage_rank": pr,
                            "source_branch": p["source_branch"], "strength": p["strength"], "context": cid not in cands})
    kept, used, live = [], 0, set()
    for e in out:
        if not e["context"]:
            used += 1
            if used > cfg.candidate_budget_final:
                continue
            live.add(e["passage_rank"])
        kept.append(e)
    kept = [e for e in kept if not e["context"] or e["passage_rank"] in live]
    return [{**e, "rank": n} for n, e in enumerate(kept, start=1)]


def _passage_summary(passages) -> list:
    """Ids only: the ranked passages exactly as the existing eval counts them (one result = one passage)."""
    return [{"rank": n, "recording_id": p["recording_id"], "chunk_ids": list(p["chunk_ids"]), "strength": p["strength"]}
            for n, p in enumerate(passages, start=1)]


def _flatten(passages, cfg, intent="single") -> list:
    """Final evidence list. Single-video intent: passage-aware, A's passage order untouched (`_passage_entries`). Cross-video
    intent: the retrieval-candidate chunks only (context is not evidence), diversified by capped round-robin (`diversify`); chunk
    level is needed because one merged passage can hold many chunks of one recording. Cut at candidate_budget_final."""
    if intent != "cross_video":
        return _passage_entries(passages, cfg)
    units, seen = [], set()
    for pr, p in enumerate(passages, start=1):
        for cid in p["scored_ids"]:
            if cid not in seen:
                seen.add(cid)
                units.append({"chunk_id": cid, "recording_id": p["recording_id"], "passage_rank": pr,
                              "source_branch": p["source_branch"], "strength": p["strength"]})
    units = diversify(units, cfg.per_video_cap, cfg.diversify_preserve_strength_tiers)
    return [{"chunk_id": u["chunk_id"], "recording_id": u["recording_id"], "rank": n, "passage_rank": u["passage_rank"],
             "source_branch": u["source_branch"], "strength": u["strength"], "context": False}
            for n, u in enumerate(units[:cfg.candidate_budget_final], start=1)]


def _revalidated(conn, candidates, authorized) -> list:
    """Release-time check of the candidate id lists written to the record (protocol 9, SEC-09): only chunks that are STILL current,
    of an existing recording and allowed by the re-evaluated authorisation survive. Ids only; evidence was already re-checked."""
    ok = hybrid.current_chunks(conn, [c["chunk_id"] for c in candidates], evidence._allow(authorized))
    return [c for c in candidates if c["chunk_id"] in ok]


def _revalidated_shortlist(conn, shortlist, authorized) -> list:
    allowed = _allowed_set(evidence._allow(authorized))
    live = {r for _, r in routing._current_chunks(conn)}
    return [r for r in shortlist if r in live and (allowed is None or r in allowed)]


def _status(passages) -> str:
    return ("EVIDENCE_FOUND" if any(p["strength"] == "strong" for p in passages)
            else "PARTIAL" if passages else "INSUFFICIENT_EVIDENCE")


# ---- the arms -------------------------------------------------------------------------------------------------------------
def _result(arm, intent, l0, union, entries, status, started, shortlist=(), fallback=False, reason=None, cfg=None,
            passages=(), **extra):
    """`answer_abstained` = no CONFIDENT answer (status != EVIDENCE_FOUND): the definition behind retrieval_eval's false_confidence
    and confident_recall (PARTIAL = weak evidence is not a confident answer). `abstained_strict` = status INSUFFICIENT_EVIDENCE: the
    definition behind its abstention_correctness."""
    abstained = status != "EVIDENCE_FOUND"
    strict = status == "INSUFFICIENT_EVIDENCE"
    strengths = [p["strength"] for p in passages]
    return {"arm": arm, "intent": intent,
            "candidate_chunk_ids_l0": [c["chunk_id"] for c in l0],
            "candidate_chunk_ids_union": [c["chunk_id"] for c in union],
            "evidence": entries,
            "retrieval_latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "answer_abstained": abstained, "abstained_strict": strict, "status": status,
            "top_strength": "strong" if "strong" in strengths else ("weak" if strengths else None),
            "passages": _passage_summary(passages),
            "cited_chunk_ids": [] if strict else [e["chunk_id"] for e in entries[:cfg.answer_evidence_max_chunks]],
            "l1_shortlist": list(shortlist), "fallback": bool(fallback), "fallback_reason": reason,
            "candidate_count": len(union), **extra}


def run_arm_a(conn, index, embedder, question, cfg, authorized=None, reranker=None) -> dict:
    """Arm A: `evidence.answer` as it is today (raised limits only). The L0 candidate ids for the record come from a separate
    `hybrid_search` call with the same parameters, outside the timed section."""
    emb = _QueryCacheEmbedder(embedder)
    allow = evidence._allow(authorized)
    started = time.perf_counter()
    res = evidence.answer(conn, index, emb, question, top_k=cfg.candidate_budget_final, cfg=cfg.retrieval_config(),
                          authorized=authorized, reranker=reranker)
    elapsed = time.perf_counter()
    l0 = _l0_pool(conn, index, emb, question, cfg, allow)
    rrf = {c["chunk_id"]: c["rrf_score"] for c in l0}
    passages = [{"chunk_ids": e["chunk_ids"], "recording_id": e["recording_id"], "strength": e["scores"]["strength"],
                 "scored_ids": sorted((c for c in e["chunk_ids"] if c in rrf), key=lambda c: (-rrf[c], c)),
                 "source_branch": ["L0"]} for e in res["evidence"]]
    l0 = _revalidated(conn, l0, authorized)
    out = _result("A", detect_intent(question), l0, l0, _flatten(passages, cfg), res["status"], started, cfg=cfg, passages=passages)
    out["retrieval_latency_ms"] = round((elapsed - started) * 1000.0, 3)
    return out


def run_arm_a_plus(conn, index, embedder, question, cfg, authorized=None, reranker=None, arm="A+", pool=None) -> dict:
    emb = _QueryCacheEmbedder(embedder)
    allow = evidence._allow(authorized)
    started = time.perf_counter()
    l0 = _l0_pool(conn, index, emb, question, cfg, allow, pool=pool)
    intent = detect_intent(question)
    passages = rank_passages(conn, question, l0, cfg, authorized, reranker)
    l0 = _revalidated(conn, l0, authorized)
    return _result(arm, intent, l0, l0, _flatten(passages, cfg, intent), _status(passages), started, cfg=cfg, passages=passages)


def run_arm_b(conn, index, embedder, question, cfg, authorized=None, reranker=None, explicit_arm_b=False) -> dict:
    if not (flag_enabled() or explicit_arm_b):
        raise L1Disabled(f"Arm B is off: set {FLAG_ENV}=1 or request the arm explicitly")
    emb = _QueryCacheEmbedder(embedder)
    allow = evidence._allow(authorized)
    started = time.perf_counter()
    l0 = _l0_pool(conn, index, emb, question, cfg, allow)               # L0 ALWAYS runs, before and outside any L1 failure
    intent = detect_intent(question)
    shortlist, union, reason = [], l0, None
    try:
        shortlist, union, _ = l1_expand(conn, index, emb, question, cfg, allow, l0)
    except L1Unavailable as exc:
        reason = exc.code
    except Exception as exc:                                              # noqa: BLE001  never raise into L0; class name only
        reason = "L1_ERROR_" + type(exc).__name__
    if reason:
        shortlist, union = [], l0
    passages = rank_passages(conn, question, union, cfg, authorized, reranker)
    l0, union = _revalidated(conn, l0, authorized), _revalidated(conn, union, authorized)
    shortlist = _revalidated_shortlist(conn, shortlist, authorized)
    invariant = {c["chunk_id"] for c in l0} <= {c["chunk_id"] for c in union}
    return _result("B", intent, l0, union, _flatten(passages, cfg, intent), _status(passages), started, shortlist,
                   fallback=reason is not None, reason=reason, cfg=cfg, passages=passages, l0_subset_of_union=invariant)


def run_arm_a_plus_budget(conn, index, embedder, question, cfg, authorized=None, reranker=None, explicit_arm_b=False) -> dict:
    """A+ with an L0 pool as large as B's effective candidate count (B's L1 stage is used ONLY to count; its chunks are not
    added). If L1 is unavailable the pool is the normal one and the record says so (`fallback`)."""
    if not (flag_enabled() or explicit_arm_b):
        raise L1Disabled(f"Arm A+budget needs B's candidate count: set {FLAG_ENV}=1 or request the arm explicitly")
    emb = _QueryCacheEmbedder(embedder)
    allow = evidence._allow(authorized)
    started = time.perf_counter()
    l0 = _l0_pool(conn, index, emb, question, cfg, allow)
    target, reason, shortlist = len(l0), None, []
    try:
        shortlist, union, _ = l1_expand(conn, index, emb, question, cfg, allow, l0)
        target = len(union)
    except L1Unavailable as exc:
        reason = exc.code
    except Exception as exc:                                              # noqa: BLE001
        reason = "L1_ERROR_" + type(exc).__name__
    pool = max(target, cfg.candidate_budget_l0)
    big = _l0_pool(conn, index, emb, question, cfg, allow, pool=pool)
    intent = detect_intent(question)
    passages = rank_passages(conn, question, big, cfg, authorized, reranker)
    big = _revalidated(conn, big, authorized)
    return _result("A+budget", intent, big, big, _flatten(passages, cfg, intent), _status(passages), started, [],
                   fallback=reason is not None, reason=reason, cfg=cfg, passages=passages, effective_pool=pool, l1_count_shortlist=len(shortlist))


def run_query(arm, conn, index, embedder, question, cfg, authorized=None, reranker=None, explicit_arm_b=False) -> dict:
    if arm == "A":
        return run_arm_a(conn, index, embedder, question, cfg, authorized, reranker)
    if arm == "A+":
        return run_arm_a_plus(conn, index, embedder, question, cfg, authorized, reranker)
    if arm == "B":
        return run_arm_b(conn, index, embedder, question, cfg, authorized, reranker, explicit_arm_b)
    if arm == "A+budget":
        return run_arm_a_plus_budget(conn, index, embedder, question, cfg, authorized, reranker, explicit_arm_b)
    raise ValueError(f"arm must be one of {ARMS}")


# ---- records, queries, runner ---------------------------------------------------------------------------------------------
RECORD_KEYS = ("query_id", "arm", "candidate_chunk_ids_l0", "candidate_chunk_ids_union", "evidence", "retrieval_latency_ms",
               "answer_abstained", "cited_chunk_ids", "config_hash", "corpus_hash", "intent", "l1_shortlist", "fallback")


def make_record(query_id, result, cfg, corpus_h, principal=None) -> dict:
    """Protocol 11.1 record (+ extras). `answer_latency_ms` is not emitted: there is no answer generator in this experiment.
    Never contains question or transcript text."""
    rec = {"query_id": query_id, "arm": result["arm"], **{k: v for k, v in result.items() if k != "arm"},
           "config_hash": cfg.config_hash(result["arm"]), "corpus_hash": corpus_h}
    if principal is not None:
        rec["principal"] = principal
    return rec


def load_experiment_queries(path) -> list:
    """[{query_id, text, principal}] from the labeled-queries JSON that `cli eval` reads (list, or labeling-kit object) or from a
    protocol gold/queries .jsonl ({query_id, text, ...}). Only id, text and `evaluation_principal` are read: no gold labels."""
    path = Path(path)
    rows = []
    if path.suffix.lower() == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:
        from ..evaluation import retrieval_eval
        rows, _ = retrieval_eval.load_queries(path)
    out = []
    for n, row in enumerate(rows, start=1):
        text = row.get("text") or row.get("query") or ""
        if not str(text).strip():
            continue
        out.append({"query_id": str(row.get("query_id") or f"Q-{n:03d}"), "text": text,
                    "principal": row.get("evaluation_principal") or row.get("principal")})
    ids = [q["query_id"] for q in out]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate query_id in the queries file")
    return out


def _authorized_for(principal, grants):
    """Callable for evidence._allow: grants[principal] = list of recording ids (None = everything). Unknown principal -> error
    (never fall back to 'all')."""
    if principal is None or grants is None:
        return None
    if principal not in grants:
        raise ValueError("Principal is not in the grants file")
    ids = grants[principal]
    return None if ids is None else (lambda _=None, _ids=tuple(sorted(ids)): list(_ids))


def run_experiment(conn, index, embedder, queries, arms, cfg, out, grants=None, principal=None, shuffle_seed=None,
                   explicit_arm_b=False, reranker=None) -> dict:
    """Run `arms` over `queries`, write one JSONL per arm (`out` is a file for one arm, a directory for several), return numbers
    only. Per query the arm order is shuffled when `shuffle_seed` is given (timing-bias control); output stays in query order."""
    arms = list(dict.fromkeys(arms))
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
    cfg = cfg.with_models(embedder)
    corpus_h = corpus_hash(conn)
    rng = random.Random(shuffle_seed) if shuffle_seed is not None else None
    records = {arm: [] for arm in arms}
    unmapped = 0
    for q in queries:
        who = principal or q.get("principal")
        if grants is None and who is not None:
            unmapped += 1
        authorized = _authorized_for(who, grants)
        order = list(arms)
        if rng is not None:
            rng.shuffle(order)
        for arm in order:
            res = run_query(arm, conn, index, embedder, q["text"], cfg, authorized, reranker, explicit_arm_b)
            records[arm].append(make_record(q["query_id"], res, cfg, corpus_h, who))
    out = Path(out)
    paths = {}
    for arm in arms:
        path = out if len(arms) == 1 else out / ARM_FILE[arm]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records[arm]), encoding="utf-8")
        paths[arm] = str(path)
    return {"queries": len(queries), "arms": arms, "files": paths, "config_hash": {a: cfg.config_hash(a) for a in arms},
            "corpus_hash": corpus_h, "fallbacks": {a: sum(r["fallback"] for r in records[a]) for a in arms},
            "cross_video_queries": sum(r["intent"] == "cross_video" for r in records[arms[0]]),
            "principals_without_grants": unmapped}
