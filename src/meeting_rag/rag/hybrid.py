"""Hybrid retrieval (PDF stage 7, plan R3): BM25 candidates + dense candidates fused by Reciprocal Rank Fusion.
Exact codes and names come from BM25, paraphrases from the dense side; RRF needs no score calibration.

Codes only against interfaces.Embedder / interfaces.VectorIndex. A dense hit whose chunk is not a CURRENT chunk in
the database (deleted, or its transcript retired) is dropped, so a stale vector can never surface.
Text is never rewritten: a merged passage is only the stored bodies joined, minus the words that two overlapping
chunks share.
"""
from . import keyword as rag

RERANK_TOP = 20
CANDIDATE_FIELDS = ("chunk_id", "recording_id", "chunk_no", "transcript_id", "body", "start_ms", "end_ms", "origin")

_CURRENT_SQL = """
    SELECT c.chunk_id, c.recording_id, c.chunk_no, c.transcript_id, c.body, c.start_ms, c.end_ms, t.origin
    FROM chunks c
    JOIN transcripts t ON t.transcript_id = c.transcript_id AND t.is_current = 1
    JOIN recordings r ON r.recording_id = c.recording_id
    WHERE c.chunk_id IN ({marks}){allow}
"""


def current_chunks(conn, chunk_ids, allow=None) -> dict:
    """{chunk_id: row dict} for the ids that are current chunks of an existing recording (and allowed)."""
    ids = list(dict.fromkeys(chunk_ids))
    if not ids:
        return {}
    clause, allowed = rag.allow_clause(allow)
    sql = _CURRENT_SQL.format(marks=",".join("?" * len(ids)), allow=clause)
    return {r["chunk_id"]: dict(r) for r in conn.execute(sql, (*ids, *allowed))}


def dense_candidates(conn, index, embedder, question, dense_k=20, allow=None) -> list:
    """Dense hits as (row, score) best first. The access filter goes INTO the index query and is re-applied to the
    database lookup; hits without a current chunk are dropped."""
    vector = embedder.embed([question], is_query=True)[0]
    filt = None if allow is None else {"recording_id": list(allow.get("recording_id") or [])}
    hits = index.query(vector, dense_k, filt)
    rows = current_chunks(conn, [h.id for h in hits], allow)
    kept = sorted((h for h in hits if h.id in rows), key=lambda h: (-h.score, h.id))
    return [(rows[h.id], float(h.score)) for h in kept]


def hybrid_search(conn, index, embedder, question, top_k=10, allow=None, bm25_k=20, dense_k=20, rrf_k=60,
                  rerank=None) -> list:
    """Fused candidates, best first: the chunk fields plus bm25_rank / dense_rank (1-based, None when absent from
    that list), dense_score (cosine, None when absent) and rrf_score = sum 1/(rrf_k + rank). Order is
    (rrf_score desc, chunk_id asc), so it is deterministic. `rerank(question, candidates) -> candidates` is an
    optional hook applied to the top RERANK_TOP only; it may reorder or drop but never add chunks."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    fused = {}
    for rank, row in enumerate(rag.bm25_candidates(conn, question, bm25_k, allow), start=1):
        fused[row["chunk_id"]] = {**{f: row[f] for f in CANDIDATE_FIELDS}, "bm25_rank": rank, "dense_rank": None,
                                  "dense_score": None}
    for rank, (row, score) in enumerate(dense_candidates(conn, index, embedder, question, dense_k, allow), start=1):
        cand = fused.setdefault(row["chunk_id"], {**{f: row[f] for f in CANDIDATE_FIELDS}, "bm25_rank": None})
        cand["dense_rank"], cand["dense_score"] = rank, score
    for cand in fused.values():
        cand["rrf_score"] = sum(1.0 / (rrf_k + r) for r in (cand["bm25_rank"], cand["dense_rank"]) if r)
    ordered = sorted(fused.values(), key=lambda c: (-c["rrf_score"], c["chunk_id"]))
    if rerank is not None:
        head, tail = ordered[:RERANK_TOP], ordered[RERANK_TOP:]
        known = {c["chunk_id"] for c in head}
        ordered = [c for c in rerank(question, head) if c["chunk_id"] in known] + tail
    return ordered[:top_k]


# A coincidence of identical words at a chunk boundary is dropped only when it is a believable overlap: the run starts
# at a sentence boundary (the token chunker carries whole sentences/segments), or it is long (word-window chunks carry
# tens of words). Short coincidences ("yes yes") stay, so no real word is ever lost.
SENTENCE_END = (".", "!", "?", "\u2026")
MIN_FREE_OVERLAP = 8


# ---- neighbour merge --------------------------------------------------------------------------
def join_overlapping(first: str, second: str) -> str:
    """first + second without repeating the words they share (longest suffix of `first` equal to a prefix of
    `second`, as produced by the overlapping chunker). Words are joined with single spaces, like stored bodies."""
    a, b = first.split(), second.split()
    for k in range(min(len(a), len(b)), 0, -1):
        if a[-k:] == b[:k] and (k >= MIN_FREE_OVERLAP or k == len(a) or a[-k - 1].endswith(SENTENCE_END)):
            return " ".join(a + b[k:])
    return " ".join(a + b)


def _neighbours(conn, transcript_id, wanted) -> dict:
    marks = ",".join("?" * len(wanted))
    rows = conn.execute(f"SELECT chunk_id, recording_id, chunk_no, transcript_id, body, start_ms, end_ms FROM chunks "
                        f"WHERE transcript_id=? AND chunk_no IN ({marks})", (transcript_id, *sorted(wanted)))
    return {r["chunk_no"]: dict(r) for r in rows}


def _passage(members) -> dict:
    """One passage from adjacent chunk dicts (ascending chunk_no). Members without scores are neighbour context."""
    text = members[0]["body"]
    for m in members[1:]:
        text = join_overlapping(text, m["body"])
    starts = [m["start_ms"] for m in members if m["start_ms"] is not None]
    ends = [m["end_ms"] for m in members if m["end_ms"] is not None]
    scored = [m for m in members if m.get("rrf_score") is not None]
    dense = [m["dense_score"] for m in scored if m["dense_score"] is not None]
    bm25 = [m["bm25_rank"] for m in scored if m["bm25_rank"] is not None]
    dense_rank = [m["dense_rank"] for m in scored if m["dense_rank"] is not None]
    scored_text = scored[0]["body"] if scored else text
    for m in scored[1:]:
        scored_text = join_overlapping(scored_text, m["body"])
    return {
        "scored_text": scored_text,
        "recording_id": members[0]["recording_id"], "transcript_id": members[0]["transcript_id"],
        "origin": members[0]["origin"], "chunk_ids": [m["chunk_id"] for m in members],
        "chunk_nos": [m["chunk_no"] for m in members], "text": text,
        "start_ms": min(starts) if starts else None, "end_ms": max(ends) if ends else None,
        "bm25_rank": min(bm25) if bm25 else None, "dense_rank": min(dense_rank) if dense_rank else None,
        "dense_score": max(dense) if dense else None,
        "rrf_score": max((m["rrf_score"] for m in scored), default=0.0),
    }


def merge_neighbors(conn, candidates, expand: int = 0) -> list:
    """Merge candidates that are adjacent (chunk_no +/- 1) or the same chunk of one transcript into ONE passage,
    best score kept. `expand` > 0 also pulls in that many chunks on each side as context (read from the database).
    Passages are ordered (rrf_score desc, first chunk_id asc)."""
    by_transcript = {}
    for cand in candidates:
        by_transcript.setdefault(cand["transcript_id"], {})[cand["chunk_no"]] = cand
    passages = []
    for tid, by_no in by_transcript.items():
        if expand > 0:
            wanted = {n + d for n in by_no for d in range(-expand, expand + 1)} - set(by_no)
            for no, row in _neighbours(conn, tid, wanted).items():
                by_no[no] = {**row, "origin": next(iter(by_no.values()))["origin"], "rrf_score": None}
        run = []
        for no in sorted(by_no):
            if run and no - run[-1]["chunk_no"] > 1:
                passages.append(_passage(run))
                run = []
            run.append(by_no[no])
        passages.append(_passage(run))
    return sorted(passages, key=lambda p: (-p["rrf_score"], p["chunk_ids"][0]))
