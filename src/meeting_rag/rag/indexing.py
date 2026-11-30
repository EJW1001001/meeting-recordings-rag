"""Chunk + embed + index the CURRENT transcripts (RAG plan R1/R2; PDF p.6 checklist).

Deterministic chunk ids make every step idempotent and safe to re-run after a crash. A config fingerprint (model,
dimension, chunker version, sizes) detects CONFIG_CHANGED: then everything is re-chunked and re-embedded. Reports
contain counts only, never text.
"""
from . import chunking
from ..core import fingerprint
from .embedding import check_vectors

FINGERPRINT_KEY = "config_fingerprint"


class IndexVerificationError(RuntimeError):
    """A post-build check failed: the index must not be trusted."""


def default_target_tokens(max_tokens):
    return 200 if max_tokens <= 256 else 250      # 200 beat 80/120/150/250 on the 69 labeled questions (reports/rag_experiments.md)


def config_fingerprint(embedder, target_tokens, overlap_ratio, chunk_strategy="tokens", overlap_turns=1,
                       min_turn_tokens=12):
    """The default strategy keeps the historical fingerprint (existing indexes are not re-embedded); "turns" adds its
    own version and parameters, so switching strategy is a CONFIG_CHANGED."""
    if chunk_strategy == "turns":
        return fingerprint.key(embedder.name, embedder.dim, chunking.CHUNKER_VERSION_TURNS, target_tokens,
                               overlap_turns, min_turn_tokens)
    if chunk_strategy != "tokens":
        raise ValueError(f"Unknown chunk strategy: {chunk_strategy}")
    return fingerprint.key(embedder.name, embedder.dim, chunking.CHUNKER_VERSION_TOKENS, target_tokens, overlap_ratio)


def index_matches_strategy(embedder, index, chunk_strategy, overlap_ratio=0.15, target_tokens=None):
    """Was this vector index built with `chunk_strategy` (and the default sizes)? Used by search/eval --chunker."""
    target = min(target_tokens or default_target_tokens(embedder.max_tokens), embedder.max_tokens)
    return index.get_meta(FINGERPRINT_KEY) == config_fingerprint(embedder, target, overlap_ratio, chunk_strategy)


def _rebuild_chunks(manifest, embedder, target, overlap_ratio, chunk_strategy="tokens"):
    """Re-chunk every current transcript with the embedder's tokenizer. Returns chunk rows written.
    The chunks table has no turn_ids column and the schema is NOT changed for the experiment: with the "turns" strategy
    `turn_ids` is computed but not persisted (replace_chunks stores only the existing columns)."""
    manifest.drop_obsolete_chunks()
    written = 0
    for t in manifest.conn.execute("SELECT transcript_id, recording_id, normalized_text FROM transcripts "
                                   "WHERE is_current=1 ORDER BY transcript_id").fetchall():
        segments = [dict(r) for r in manifest.conn.execute(
            "SELECT start_ms, end_ms, body AS text FROM segments WHERE transcript_id=? ORDER BY segment_no",
            (t["transcript_id"],))]
        common = dict(text=None if segments else t["normalized_text"], segments=segments or None,
                      count_tokens=embedder.count_tokens, target_tokens=target, max_tokens=embedder.max_tokens)
        if chunk_strategy == "turns":
            chunks = chunking.build_chunks_by_turns(t["transcript_id"], t["recording_id"], **common)
        else:
            chunks = chunking.build_chunks_by_tokens(t["transcript_id"], t["recording_id"], overlap_ratio=overlap_ratio,
                                                     **common)
        written += manifest.replace_chunks(t["transcript_id"], chunks)
    return written


def _current_chunks(manifest):
    return manifest.conn.execute(
        "SELECT c.chunk_id, c.recording_id, c.transcript_id, c.body FROM chunks c "
        "JOIN transcripts t USING(transcript_id) WHERE t.is_current=1 ORDER BY c.recording_id, c.chunk_no").fetchall()


def _self_search(index, sample_id, sample_vector):
    """The vector of a chunk must find that chunk (ties with identical text are accepted)."""
    hits = index.query(sample_vector, top_k=5)
    if not hits or sample_id not in {h.id for h in hits if h.score >= hits[0].score - 1e-5}:
        raise IndexVerificationError("Self-search did not return the sampled chunk first")


def build_index(manifest, embedder, index, target_tokens=None, overlap_ratio=0.15, batch_size=32,
                chunk_strategy="tokens") -> dict:
    if chunk_strategy not in chunking.CHUNK_STRATEGIES:
        raise ValueError(f"Unknown chunk strategy: {chunk_strategy}")
    max_tokens = embedder.max_tokens
    target = min(target_tokens or default_target_tokens(max_tokens), max_tokens)
    fp = config_fingerprint(embedder, target, overlap_ratio, chunk_strategy)
    stored = index.get_meta(FINGERPRINT_KEY)
    config_changed = stored != fp
    chunks_written = _rebuild_chunks(manifest, embedder, target, overlap_ratio, chunk_strategy)
    chunks = _current_chunks(manifest)
    current_ids = {c["chunk_id"] for c in chunks}

    if config_changed:
        index.delete(index.ids())
        index.set_meta(FINGERPRINT_KEY, fp)     # set first: a crash later resumes by embedding what is missing
    present = set(index.ids())
    stale = sorted(present - current_ids)
    deleted = index.delete(stale) if stale else 0
    todo = [c for c in chunks if c["chunk_id"] not in present]

    sample = None
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        vectors = check_vectors(embedder.embed([c["body"] for c in batch]), len(batch), embedder.dim)
        index.upsert([c["chunk_id"] for c in batch], vectors,
                     [{"recording_id": c["recording_id"], "transcript_id": c["transcript_id"]} for c in batch])
        sample = sample or (batch[0]["chunk_id"], vectors[0])

    oversize = sum(embedder.count_tokens(c["body"]) > max_tokens for c in chunks)
    if oversize:
        raise IndexVerificationError(f"{oversize} chunks exceed the embedder limit of {max_tokens} tokens")
    if index.count() != len(chunks):
        raise IndexVerificationError(f"Index holds {index.count()} vectors for {len(chunks)} current chunks")
    if sample:
        _self_search(index, *sample)
    return {"transcripts": len({c["transcript_id"] for c in chunks}), "chunks": len(chunks),
            "chunks_written": chunks_written, "embedded": len(todo), "deleted": deleted,
            "config_changed": config_changed and stored is not None,
            "skipped_unchanged": not (config_changed or chunks_written or todo or deleted),
            "index_count": index.count(), "verified": True}


def index_health(manifest, index) -> dict:
    """Counts only: does the vector index match the CURRENT chunks? (`index` or a transcript change after `embed` leaves
    vectors pointing at deleted chunks, which silently degrades hybrid search to keyword-only.)"""
    current = {r[0] for r in manifest.conn.execute(
        "SELECT c.chunk_id FROM chunks c JOIN transcripts t USING(transcript_id) WHERE t.is_current=1")}
    stored = set(index.ids())
    return {"chunks": len(current), "vectors": len(stored), "missing_vectors": len(current - stored),
            "orphan_vectors": len(stored - current), "ok": bool(current) and current == stored}
