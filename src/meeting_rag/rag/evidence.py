"""Evidence validation (PDF stage 8, plan R4): hybrid retrieval -> checked, cited passages -> a status.

Response: {"query", "status", "answer_type": "EXTRACTIVE_HYBRID", "evidence": [...], "checks": {counts only}}.
Status: EVIDENCE_FOUND (a passage passes the strong threshold), PARTIAL (only the weak one: evidence is returned but
each item says scores.strength == "weak"), INSUFFICIENT_EVIDENCE (nothing passes, evidence is empty, and the caller
must NOT send anything to an LLM).

Guarantees: the `authorized` filter is applied INSIDE both searches and checked again on the final passages; every
cited chunk is re-read from the database and must still be a chunk of the CURRENT transcript of an existing
recording; the excerpt is a contiguous window of the stored passage text (never rewritten); start_ms/end_ms are the
passage's real chunk timestamps (null when the chunks have none); links come only from the injected resolver.
Transcript text is data: it is never interpreted, and no text is logged.
"""
from dataclasses import dataclass

from . import hybrid, keyword as rag

ANSWER_TYPE = "EXTRACTIVE_HYBRID"


@dataclass(frozen=True)
class RetrievalConfig:
    """Retrieval settings. THE THRESHOLDS ARE CALIBRATED ON A SMALL SET, NOT FINAL: dense 0.50 / 0.35 with 200-token chunks and one
    neighbour chunk of context (`expand=1`) were chosen on 69 human-labeled questions (42 answerable, 27 without an answer;
    `scripts/rag_experiments.py`, `reports/rag_experiments.md`) and approved by the owner on 2026-11-03. They belong to THIS chunk size
    and to MiniLM: another chunk size or embedder needs its own values (on 150-token chunks the calibrated pair was 0.55 / 0.40, see
    `reports/threshold_calibration.md`). Re-measure on new questions before relying on them.

    dense_strong / dense_weak: cosine similarity of the best dense hit inside a passage (similarity is not a
        probability; related text is typically 0.4-0.7 with MiniLM, unrelated below about 0.3).
    coverage_strong / coverage_weak: share of the DISTINCT query terms (stopwords removed) present in the passage
        (the keyword rule of rag.py uses 0.5 as its gate).
    A passage is strong when EITHER signal is strong, weak when either is weak (exact codes win by coverage,
    paraphrases by cosine).
    rerank_strong: used only when a reranker is passed to `answer` (off by default). A passage is strong when its reranker score reaches
        this value OR its keyword coverage is strong; the dense_strong rule is then replaced (dense >= dense_strong alone gives "weak").
        0.05 was chosen on 69 questions and confirmed on 57 new ones with `cross-encoder/ms-marco-MiniLM-L-6-v2` (`reports/retrieval_tuning.md`).
    max_passages: upper bound on returned passages; excerpt_words: excerpt window; candidate_pool: fused candidates
    taken before merging; expand: neighbour chunks added on each side as context (0 = none)."""
    dense_strong: float = 0.50
    dense_weak: float = 0.35
    coverage_strong: float = 0.75
    coverage_weak: float = 0.50
    max_passages: int = 5
    excerpt_words: int = rag.EXCERPT_WORDS
    candidate_pool: int = 20
    bm25_k: int = 20
    dense_k: int = 20
    rrf_k: int = 60
    expand: int = 1
    rerank_strong: float = 0.05


def _allow(authorized):
    """Access filter for the searches from the injected callable (None result = every recording is visible)."""
    if authorized is None:
        return None
    ids = authorized(None)
    return None if ids is None else {"recording_id": sorted(ids)}


def _coverage(terms: list, text: str) -> float:
    return rag._coverage(terms, text) if terms else 0.0


def _strength(passage, cfg: RetrievalConfig):
    dense, cov = passage["dense_score"] or 0.0, passage["coverage"]
    reranked = passage.get("rerank_score")
    if cov >= cfg.coverage_strong or (dense >= cfg.dense_strong if reranked is None else reranked >= cfg.rerank_strong):
        return "strong"
    if dense >= cfg.dense_weak or cov >= cfg.coverage_weak:
        return "weak"
    return None


def _link(link_resolver, recording_id, start_ms):
    if link_resolver is None:
        return None
    try:
        return link_resolver(recording_id, start_ms)
    except Exception:           # a broken resolver must not break retrieval; no link is better than a wrong one
        return None


def _item(passage, terms, cfg, link_resolver) -> dict:
    return {
        "recording_id": passage["recording_id"],
        "transcript_origin": passage["origin"],
        "chunk_ids": passage["chunk_ids"],
        "excerpt": rag._excerpt(passage["text"], terms, cfg.excerpt_words),
        "start_ms": passage["start_ms"],
        "end_ms": passage["end_ms"],
        "scores": {"strength": passage["strength"], "rrf": round(passage["rrf_score"], 6),
                   "dense": None if passage["dense_score"] is None else round(passage["dense_score"], 4),
                   "coverage": round(passage["coverage"], 4), "bm25_rank": passage["bm25_rank"],
                   "dense_rank": passage["dense_rank"],
                   **({} if passage.get("rerank_score") is None else {"rerank": round(passage["rerank_score"], 4)})},
        "link": _link(link_resolver, passage["recording_id"], passage["start_ms"]),
    }


def _still_valid(conn, passage, allow) -> bool:
    """Final check: every cited chunk is still current, allowed, and belongs to an existing recording."""
    return len(hybrid.current_chunks(conn, passage["chunk_ids"], allow)) == len(passage["chunk_ids"])


def _route(conn, index, embedder, question, allow, cfg, route_top_k, rerank, known) -> tuple:
    """L1 video routing: (routed recording ids, candidates from a hybrid search restricted to them that are NOT in
    `known`). Same permission set as the main search; the restricted search can only add candidates."""
    from . import routing
    allowed = None if allow is None else set(allow.get("recording_id") or [])
    qvec = embedder.embed([question], is_query=True)[0]
    ids = routing.route_videos(qvec, routing.video_vectors(index, conn), allowed, route_top_k)
    if not ids:
        return [], []
    found = hybrid.hybrid_search(conn, index, embedder, question, top_k=cfg.candidate_pool,
                                 allow={"recording_id": ids}, bm25_k=cfg.bm25_k, dense_k=cfg.dense_k,
                                 rrf_k=cfg.rrf_k, rerank=rerank)
    return ids, [c for c in found if c["chunk_id"] not in known]


def answer(conn, index, embedder, question, top_k=5, cfg=None, authorized=None, link_resolver=None, rerank=None,
           mode="hybrid", reranker=None, route_top_k=None) -> dict:
    """Evidence for `question`. mode="keyword" uses the BM25 relevance-gated path of rag.answer (same access checks,
    rag's response shape); `index` and `embedder` are then unused. `reranker` (optional, off by default) is a callable
    `(question, texts) -> [score 0..1]` (see rag.rerank): it scores the merged passages, decides "strong" with
    cfg.rerank_strong and orders the evidence; without it nothing changes. `rerank` is the older chunk-level hook."""
    cfg = cfg or RetrievalConfig()
    if not 1 <= top_k <= 20:
        raise ValueError("top_k outside pilot limits")
    if route_top_k is not None and (mode != "hybrid" or not isinstance(route_top_k, int) or route_top_k < 1):
        raise ValueError("route_top_k needs mode='hybrid' and a whole number >= 1")
    if mode == "keyword":
        return _keyword(conn, question, top_k, cfg, authorized)
    if mode != "hybrid":
        raise ValueError("mode must be 'hybrid' or 'keyword'")
    terms = rag.query_terms(question)
    candidates = hybrid.hybrid_search(conn, index, embedder, question, top_k=cfg.candidate_pool,
                                      allow=_allow(authorized), bm25_k=cfg.bm25_k, dense_k=cfg.dense_k,
                                      rrf_k=cfg.rrf_k, rerank=rerank)
    passages = hybrid.merge_neighbors(conn, candidates, cfg.expand)
    routed_ids = []
    if route_top_k is not None:
        # (a) above is untouched; (b) only ADDS passages that share no chunk with (a), listed after every (a) passage
        routed_ids, extra = _route(conn, index, embedder, question, _allow(authorized), cfg, route_top_k, rerank,
                                   {c["chunk_id"] for c in candidates})
        for p in passages:
            p["routed"] = False
        taken = {cid for p in passages for cid in p["chunk_ids"]}
        added = [p for p in hybrid.merge_neighbors(conn, extra, cfg.expand) if not taken & set(p["chunk_ids"])]
        for p in added:
            p["routed"] = True
        passages = passages + added
    if reranker is not None and passages:
        for p, s in zip(passages, reranker(question, [p["scored_text"] for p in passages])):
            p["rerank_score"] = float(s)
    for p in passages:
        p["coverage"] = _coverage(terms, p["scored_text"])      # neighbour context never raises the strength
        p["strength"] = _strength(p, cfg)
    passing = [p for p in passages if p["strength"]]
    final_allow = _allow(authorized)                               # re-evaluated: authorization may have changed
    checked = [p for p in passing if _still_valid(conn, p, final_allow)]
    if reranker is None:
        checked.sort(key=lambda p: (p.get("routed", False), p["strength"] != "strong", -p["rrf_score"], p["chunk_ids"][0]))
    else:
        checked.sort(key=lambda p: (p.get("routed", False), p["strength"] != "strong", -p["rerank_score"], p["chunk_ids"][0]))
    valid = checked[:min(top_k, cfg.max_passages)]
    evidence = [_item(p, terms, cfg, link_resolver) for p in valid]
    if route_top_k is not None:
        for e, p in zip(evidence, valid):
            e["routed"] = p["routed"]
    status = ("EVIDENCE_FOUND" if any(p["strength"] == "strong" for p in valid)
              else "PARTIAL" if valid else "INSUFFICIENT_EVIDENCE")
    recordings = {e["recording_id"] for e in evidence}
    checks = {"bm25_candidates": sum(c["bm25_rank"] is not None for c in candidates),
              "dense_candidates": sum(c["dense_rank"] is not None for c in candidates),
              "fused": len(candidates), "passages": len(passages), "below_threshold": len(passages) - len(passing),
              "dropped_by_recheck": len(passing) - len(checked),
              "recordings": len(recordings), "conflict_candidates": len(recordings) > 1}
    out = {"query": question, "status": status, "answer_type": ANSWER_TYPE, "evidence": evidence, "checks": checks}
    if route_top_k is not None:
        out["routing"] = {"top_k": route_top_k, "routed_recordings": routed_ids,
                          "routed_passages": sum(p["routed"] for p in valid)}
    return out


def _keyword(conn, question, top_k, cfg, authorized) -> dict:
    result = rag.answer(conn, question, top_k, cfg.excerpt_words, allow=_allow(authorized))
    final_allow = _allow(authorized)
    ok = hybrid.current_chunks(conn, [e["chunk_id"] for e in result["evidence"]], final_allow)
    result["evidence"] = [e for e in result["evidence"] if e["chunk_id"] in ok]
    result["status"] = "EVIDENCE_FOUND" if result["evidence"] else "INSUFFICIENT_EVIDENCE"
    return result
