"""Corpus search: the existing retrieval (keyword or hybrid + evidence gate) over the WHOLE recording population,
grouped by recording. It is the common core for a CLI, a screen or an API.

Nothing here scores or gates by itself: `evidence.answer` decides which passages pass (strong / weak / nothing). This
module only (1) resolves recording filters, failing closed, (2) groups the passages that passed by recording and
(3) reports counts of what is searchable. A recording's status comes from its best passage: strong -> EVIDENCE_FOUND,
weak -> PARTIAL; a recording with no passing passage is not listed. Overall status is INSUFFICIENT_EVIDENCE when no
recording is listed.

Text exposure equals `search`: each passage carries the same short excerpt, never more. Timestamps are copied from the
chunks (null when absent); a citation always has recording + chunk numbers. Counts-only functions never read bodies.

Short id: "R" + 8 hex of sha256(recording_id): deterministic, same everywhere, safe to print. The full id is printed
once per recording (never per passage).
"""
import hashlib
from dataclasses import dataclass, replace

from . import evidence, keyword as rag

ANSWER_TYPE = "EXTRACTIVE_BY_RECORDING"
ORIGINS = {"native": "PLATFORM_NATIVE", "asr": "LOCAL_ASR"}
POOL = 20                       # evidence.answer returns at most 20 passages (pilot limit); they are grouped here
POOL_CANDIDATES = 50            # wider candidate pool so several recordings can surface (does not touch any threshold)
PASSAGES_PER_RECORDING = 3
STATUS_RANK = {"EVIDENCE_FOUND": 0, "PARTIAL": 1}


class CorpusError(ValueError):
    """A filter or request that cannot be honoured; the message is safe to show (no transcript text)."""


@dataclass(frozen=True)
class CorpusFilters:
    recording_ids: tuple = ()          # full id, unique prefix or short id
    exclude_ids: tuple = ()
    origin: str | None = None          # "native" | "asr"
    snapshot_label: str | None = None  # e.g. first15, extra3, daily-20261030

    def active(self) -> bool:
        return bool(self.recording_ids or self.exclude_ids or self.origin or self.snapshot_label)


def short_id(recording_id: str) -> str:
    return "R" + hashlib.sha256(recording_id.encode("utf-8")).hexdigest()[:8]


# ---- filters ------------------------------------------------------------------------------------
def resolve_recording(all_ids, ref: str) -> str:
    """One full recording id from a full id, a short id or a unique prefix. Unknown or ambiguous -> CorpusError."""
    ref = (ref or "").strip()
    if not ref:
        raise CorpusError("Empty recording reference")
    if ref in all_ids:
        return ref
    low = ref.lower()
    hits = {rid for rid in all_ids if short_id(rid).lower() == low or rid.lower().startswith(low)}
    if not hits:
        raise CorpusError("Unknown recording reference (use a full id, a unique prefix or a short id from `corpus`)")
    if len(hits) > 1:
        raise CorpusError(f"Ambiguous recording reference: it matches {len(hits)} recordings; use more characters")
    return next(iter(hits))


def _searchable(conn) -> list:
    """(recording_id, origin, snapshot label) of every recording with a CURRENT transcript."""
    return conn.execute(
        "SELECT t.recording_id AS recording_id, t.origin AS origin, s.label AS label FROM transcripts t "
        "JOIN recordings r ON r.recording_id = t.recording_id LEFT JOIN snapshots s ON s.snapshot_id = r.snapshot_id "
        "WHERE t.is_current = 1 ORDER BY t.recording_id").fetchall()


def resolve_filters(conn, filters: CorpusFilters | None):
    """Set of allowed recording ids, or None when there is no filter. Fails closed: an unknown/ambiguous reference, an
    unknown origin or snapshot label, or a combination that leaves nothing to search raises CorpusError."""
    if filters is None or not filters.active():
        return None
    all_ids = {r[0] for r in conn.execute("SELECT recording_id FROM recordings")}
    rows = _searchable(conn)
    allowed = {r["recording_id"] for r in rows}
    if filters.origin is not None:
        if filters.origin not in ORIGINS:
            raise CorpusError(f"Unknown origin {filters.origin!r}; use one of {sorted(ORIGINS)}")
        allowed &= {r["recording_id"] for r in rows if r["origin"] == ORIGINS[filters.origin]}
    if filters.snapshot_label is not None:
        labels = {r[0] for r in conn.execute("SELECT DISTINCT label FROM snapshots WHERE label IS NOT NULL")}
        if filters.snapshot_label not in labels:
            raise CorpusError(f"Unknown snapshot label {filters.snapshot_label!r}; known labels: {sorted(labels)}")
        allowed &= {r["recording_id"] for r in rows if r["label"] == filters.snapshot_label}
    if filters.recording_ids:
        allowed &= {resolve_recording(all_ids, x) for x in filters.recording_ids}
    for x in filters.exclude_ids:
        allowed.discard(resolve_recording(all_ids, x))
    if not allowed:
        raise CorpusError("The filters leave no searchable recording (no current transcript matches)")
    return allowed


# ---- search -------------------------------------------------------------------------------------
def _chunk_nos(conn, chunk_ids) -> dict:
    marks = ",".join("?" * len(chunk_ids))
    return {r[0]: r[1] for r in conn.execute(f"SELECT chunk_id, chunk_no FROM chunks WHERE chunk_id IN ({marks})",
                                              list(chunk_ids))}


def _keyword_coverage(conn, terms, chunk_id) -> float:
    row = conn.execute("SELECT body FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
    return round(rag._coverage(terms, row[0]), 4) if row and terms else 0.0


def _normalize(conn, item, mode, terms) -> dict:
    """One evidence item (hybrid passage or keyword chunk) in the shared passage shape."""
    ids = list(item.get("chunk_ids") or [item["chunk_id"]])
    nos = _chunk_nos(conn, ids)
    if mode == "hybrid":
        scores = item["scores"]
        strength, score, kind = scores["strength"], scores["rrf"], "rrf"
    else:
        scores = None
        strength, score, kind = "strong", _keyword_coverage(conn, terms, ids[0]), "coverage"
    out = {"chunk_ids": ids, "chunk_nos": [nos.get(i) for i in ids], "transcript_origin": item["transcript_origin"],
           "excerpt": item["excerpt"], "start_ms": item["start_ms"], "end_ms": item["end_ms"],
           "strength": strength, "score": score, "score_kind": kind}
    if scores is not None:
        out["scores"] = scores
    if "routed" in item:                                          # only present when routing was requested
        out["routed"] = item["routed"]
    return out


def _group(recording_id, passages) -> dict:
    best = passages[0]                                           # passages arrive best first
    status = "EVIDENCE_FOUND" if any(p["strength"] == "strong" for p in passages) else "PARTIAL"
    group = {"short_id": short_id(recording_id), "recording_id": recording_id,
             "transcript_origin": best["transcript_origin"], "status": status,
             "best_score": best["score"], "score_kind": best["score_kind"],
             "matching_passages": len(passages), "passages": passages[:PASSAGES_PER_RECORDING]}
    if "routed" in best:
        group["routed"] = all(p["routed"] for p in passages)     # True = this recording came from routing only
    return group


def _index_check(conn, index) -> dict | None:
    ids = getattr(index, "ids", None)
    if index is None or ids is None:
        return None
    out = health(conn, index)
    if not out["ok"]:
        out["hint"] = "Vector index is out of date: run `python -m meeting_rag.cli embed --model <model>`"
    return out


def search_corpus(conn, index, embedder, question, mode="hybrid", top_k=5, filters=None, cfg=None,
                  candidates=POOL_CANDIDATES, route_top_k=None) -> dict:
    """Passages that pass the existing gate, grouped by recording. `top_k` = most recordings returned (1..20). The
    retrieval pool is the pilot's 20-passage limit, so a recording with few passages can still rank. `candidates` =
    candidate pool per retriever (default 50; the query engine passes 20 when it searches ONE recording). Raises
    CorpusError for bad filters (before any search) and ValueError for a bad top_k/mode (as `search` does)."""
    if not 1 <= top_k <= 20:
        raise ValueError("top_k outside pilot limits")
    if mode not in ("hybrid", "keyword"):
        raise ValueError("mode must be 'hybrid' or 'keyword'")
    allowed = resolve_filters(conn, filters)
    cfg = cfg or evidence.RetrievalConfig()
    cfg = replace(cfg, max_passages=POOL, candidate_pool=max(cfg.candidate_pool, candidates),
                  bm25_k=max(cfg.bm25_k, candidates), dense_k=max(cfg.dense_k, candidates))
    authorized = None if allowed is None else (lambda _: sorted(allowed))
    extra = {} if route_top_k is None else {"route_top_k": route_top_k}      # L1 routing: off unless asked for
    result = evidence.answer(conn, index, embedder, question, top_k=POOL, cfg=cfg, authorized=authorized, mode=mode,
                             **extra)
    terms = rag.query_terms(question)
    by_rec = {}
    for item in result["evidence"]:
        by_rec.setdefault(item["recording_id"], []).append(_normalize(conn, item, mode, terms))
    groups = [_group(rid, ps) for rid, ps in by_rec.items()]
    # stable sort keeps the retrieval order (best first) among equal status and score
    # (routing off: "routed" is absent, so the key is the original one) recordings found only by routing come last
    groups.sort(key=lambda g: (g.get("routed", False), STATUS_RANK[g["status"]], -g["best_score"]))
    status = ("EVIDENCE_FOUND" if any(g["status"] == "EVIDENCE_FOUND" for g in groups)
              else "PARTIAL" if groups else "INSUFFICIENT_EVIDENCE")
    searched = len({r["recording_id"] for r in _searchable(conn)}) if allowed is None else len(allowed)
    checks = {"recordings_searched": searched, "recordings_matched": len(groups),
              "passages": sum(g["matching_passages"] for g in groups), "filters_active": allowed is not None}
    if mode == "hybrid":
        checks["index"] = _index_check(conn, index)
    out = {"query": question, "mode": mode, "group_by": "recording", "status": status, "answer_type": ANSWER_TYPE,
           "recordings": groups[:top_k], "checks": checks}
    if route_top_k is not None:
        out["routing"] = result["routing"]
    return out


# ---- counts only --------------------------------------------------------------------------------
def health(conn, index) -> dict:
    """Does the vector index match the CURRENT chunks? (same rule as indexing.index_health, from a connection)"""
    current = {r[0] for r in conn.execute(
        "SELECT c.chunk_id FROM chunks c JOIN transcripts t USING(transcript_id) WHERE t.is_current=1")}
    stored = set(index.ids())
    return {"vectors": len(stored), "missing_vectors": len(current - stored), "orphan_vectors": len(stored - current),
            "ok": bool(current) and current == stored}


def overview(conn, indexes: dict | None = None) -> dict:
    """The searchable population as counts only. `indexes` = {model key: vector index}."""
    rows = conn.execute(
        "SELECT t.recording_id AS rid, t.origin AS origin, s.label AS label, "
        "(SELECT COUNT(*) FROM chunks c WHERE c.transcript_id = t.transcript_id) AS n "
        "FROM transcripts t JOIN recordings r ON r.recording_id = t.recording_id "
        "LEFT JOIN snapshots s ON s.snapshot_id = r.snapshot_id WHERE t.is_current = 1 ORDER BY t.recording_id"
    ).fetchall()
    total = conn.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]
    by_origin = {name: sum(r["origin"] == full for r in rows) for name, full in ORIGINS.items()}
    labels = {}
    for r in rows:
        labels[r["label"] or "(none)"] = labels.get(r["label"] or "(none)", 0) + 1
    missing = {}
    for r in conn.execute("SELECT r.transcript_status AS st FROM recordings r WHERE NOT EXISTS (SELECT 1 FROM transcripts "
                          "t WHERE t.recording_id = r.recording_id AND t.is_current = 1)"):
        missing[r["st"]] = missing.get(r["st"], 0) + 1
    vectors, stale = {}, []
    for model, index in sorted((indexes or {}).items()):
        h = health(conn, index)
        vectors[model] = h
        if not h["ok"]:
            stale.append({"model": model, "missing_vectors": h["missing_vectors"], "orphan_vectors": h["orphan_vectors"],
                          "fix": f"python -m meeting_rag.cli embed --model {model}"})
    return {"recordings": total, "recordings_searchable": len(rows), "transcripts_by_origin": by_origin,
            "chunks": sum(r["n"] for r in rows), "snapshots": labels,
            "without_usable_transcript": {"total": total - len(rows), "by_transcript_status": missing},
            "vectors_by_model": vectors, "stale_indexes": stale,
            "per_recording_chunks": [{"short_id": short_id(r["rid"]), "origin": r["origin"], "chunks": r["n"]}
                                     for r in rows]}
