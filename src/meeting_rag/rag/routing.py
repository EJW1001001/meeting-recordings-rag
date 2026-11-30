"""L1 video routing (docs/global_search_architecture.md, sections 2 and 4): one vector per CURRENT recording = the
L2-normalised mean of its chunk vectors, used to pick the top-K videos for a question.

Local, free, no LLM, nothing persisted: vectors are computed on demand from the local vector index and cached in memory
on the index object, keyed by the index fingerprint and the current chunk -> recording mapping (so a revoke or a
re-chunk invalidates it). Routing is OFF by default; the query path (`evidence.answer(route_top_k=...)`) uses it only to
ADD candidates, never to remove any.

Pure functions: `route_videos` has no state; ties break by recording id, so results are deterministic. The permission set
(`allow`) is the same one the chunk search uses: a recording that is not allowed is never returned.
"""
import hashlib

import numpy as np


class RoutingError(ValueError):
    """Routing cannot run (e.g. the vector index cannot be read); the message is safe to show."""


def _unit(vec):
    norm = float(np.linalg.norm(vec))
    return None if not np.isfinite(norm) or norm == 0.0 else (vec / norm).astype(np.float32)


def _current_chunks(manifest) -> list:
    """(chunk_id, recording_id) of every chunk of a CURRENT transcript of an existing recording, sorted."""
    rows = manifest.execute(
        "SELECT c.chunk_id, c.recording_id FROM chunks c JOIN transcripts t ON t.transcript_id = c.transcript_id "
        "AND t.is_current = 1 JOIN recordings r ON r.recording_id = c.recording_id ORDER BY c.chunk_id").fetchall()
    return [(r[0], r[1]) for r in rows]


def video_vectors(index, manifest) -> dict:
    """{recording_id: unit vector}: mean of the stored vectors of the recording's current chunks, L2-normalised.
    `manifest` is the SQLite connection of the manifest (as everywhere in rag/). Recordings without a current chunk
    that has a stored vector, or whose mean is the zero vector, are left out. `index` must offer `vectors_for(ids)`
    (the local index does); any other index raises RoutingError."""
    reader = getattr(index, "vectors_for", None)
    if reader is None:
        raise RoutingError("Video routing needs a local vector index that can be read (vectors_for)")
    pairs = _current_chunks(manifest)
    fp = getattr(index, "fingerprint", None)
    key = None
    if fp is not None:
        key = (fp(), hashlib.sha256("\n".join(f"{c}|{r}" for c, r in pairs).encode("utf-8")).hexdigest())
        cached = getattr(index, "_routing_cache", None)
        if cached is not None and cached[0] == key:
            return dict(cached[1])
    ids, matrix = reader([c for c, _ in pairs])
    owner = dict(pairs)
    sums, counts = {}, {}
    for cid, vec in zip(ids, matrix):                      # `ids` follows the sorted request order: deterministic sums
        rid = owner[cid]
        sums[rid] = sums.get(rid, 0.0) + vec.astype(np.float64)
        counts[rid] = counts.get(rid, 0) + 1
    out = {}
    for rid in sorted(sums):
        unit = _unit(sums[rid] / counts[rid])
        if unit is not None:
            out[rid] = unit
    if key is not None:
        try:
            index._routing_cache = (key, out)
        except AttributeError:
            pass
    return dict(out)


def _allowed(allow):
    """Set of allowed recording ids or None (= all). Accepts a set/list or the search filter form {"recording_id": [...]}."""
    if allow is None:
        return None
    if isinstance(allow, dict):
        return set(allow.get("recording_id") or [])
    return set(allow)


def route_videos(question_vector, video_vecs: dict, allow=None, top_k: int = 3) -> list:
    """Recording ids ordered by cosine to the question (best first, ties by id), at most `top_k`. Only recordings in
    `allow` are considered (None = no filter); an empty allow set returns nothing."""
    if top_k < 1 or not video_vecs:
        return []
    q = _unit(np.asarray(question_vector, dtype=np.float64).reshape(-1))
    if q is None:
        return []
    allowed = _allowed(allow)
    scored = [(float(np.dot(vec, q)), rid) for rid, vec in video_vecs.items() if allowed is None or rid in allowed]
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [rid for _, rid in scored[:top_k]]
