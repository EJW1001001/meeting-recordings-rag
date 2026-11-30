#!/usr/bin/env python3
"""Read-only snapshot manifest (protocol 5.2) and baseline_config dump (WP0) for the global-search experiment.

  PYTHONPATH=src python scripts/make_snapshot_manifest.py --out snapshot_manifest.json
        [--baseline-config baseline_config.yaml] [--db MANIFEST.sqlite] [--snapshot-id ID]
        [--embedder minilm] [--embedding-dim N] [--index-build-ref TEXT] [--access-policy-version TEXT]

The pilot SQLite manifest is opened READ-ONLY (mode=ro) and only counts, dates and hashes are read: never titles, bodies or
raw text. Recordings and organisations appear as truncated SHA-256 hashes; the mapping back to real ids is NOT written
(keep it, if needed, in the restricted private folder). Both outputs are JSON (valid YAML).
"""
import argparse
import dataclasses
import hashlib
import inspect
import json
import re
import sqlite3
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.core import config  # noqa: E402
from meeting_rag.rag import chunking, embedding, evidence, hybrid, indexing  # noqa: E402

KNOWN_DIMENSIONS = {"minilm": 384, "bge-m3": 1024, "qwen3-0.6b": 1024}   # published model dimensions, used only if --embedding-dim is absent
HASH_LEN = 16


def hid(value) -> str:
    """Hashed id for reports (truncated SHA-256 of the real id)."""
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:HASH_LEN]


def open_ro(db_path) -> sqlite3.Connection:
    path = Path(db_path)
    if not path.is_file():
        raise ValueError("manifest database not found")
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _date(ms):
    try:
        return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _distribution(counts) -> dict:
    if not counts:
        return {"min": None, "p25": None, "median": None, "mean": None, "p75": None, "max": None}
    s = sorted(counts)
    q = statistics.quantiles(s, n=4, method="inclusive") if len(s) > 1 else [s[0]] * 3
    return {"min": s[0], "p25": q[0], "median": q[1], "mean": round(sum(s) / len(s), 3), "p75": q[2], "max": s[-1]}


def build_manifest(conn, snapshot_id=None, embedder_key="minilm", embedding_dim=None, index_build_ref=None,
                   access_policy_version=None, now=None) -> dict:
    """Numbers and hashes only. `eligible` = a recording with a current transcript and at least one current chunk."""
    chunk_rows = conn.execute(
        "SELECT c.chunk_id, c.recording_id, c.chunk_no, c.content_sha256 FROM chunks c "
        "JOIN transcripts t USING(transcript_id) WHERE t.is_current=1 ORDER BY c.recording_id, c.chunk_no, c.chunk_id").fetchall()
    per_video = {}
    corpus = hashlib.sha256()
    for r in chunk_rows:
        per_video[r["recording_id"]] = per_video.get(r["recording_id"], 0) + 1
        corpus.update(f"{r['recording_id']}|{r['chunk_no']}|{r['chunk_id']}|{r['content_sha256']}\n".encode("utf-8"))
    corpus_hash = corpus.hexdigest()

    total_recordings = conn.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]
    transcripts = conn.execute("SELECT t.recording_id, t.origin, t.normalized_sha256, r.org_id, r.metadata_json "
                               "FROM transcripts t JOIN recordings r USING(recording_id) WHERE t.is_current=1 "
                               "ORDER BY t.recording_id").fetchall()
    eligible = [t for t in transcripts if t["recording_id"] in per_video]
    dates = []
    for t in eligible:
        try:
            meta = json.loads(t["metadata_json"] or "{}")
        except ValueError:
            meta = {}
        d = _date(meta.get("start_time"))
        if d:
            dates.append(d)
    orgs = {}
    for t in eligible:
        orgs[hid(t["org_id"])] = orgs.get(hid(t["org_id"]), 0) + 1
    origins = {}
    for t in eligible:
        origins[t["origin"]] = origins.get(t["origin"], 0) + 1

    dim = embedding_dim if embedding_dim is not None else KNOWN_DIMENSIONS.get(embedder_key)
    model_id = embedding.MODELS[embedder_key][0] if embedder_key in embedding.MODELS else embedder_key
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "snapshot_id": snapshot_id or f"snap-{corpus_hash[:12]}",
        "generated_at_utc": stamp,
        "video_count": len(eligible),
        "chunk_count": len(chunk_rows),
        "excluded_recordings_count": total_recordings - len(eligible),
        "chunks_per_video": _distribution(list(per_video.values())),
        "chunks_per_video_values": sorted(per_video.values()),
        "transcript_versions": [{"recording": hid(t["recording_id"]), "version": t["normalized_sha256"][:HASH_LEN],
                                 "origin": t["origin"]} for t in eligible],
        "transcript_origin_counts": origins,
        "date_range_utc": {"first": min(dates) if dates else None, "last": max(dates) if dates else None,
                           "videos_with_date": len(dates)},
        "tenants": {"count": len(orgs), "videos_per_tenant_hash": orgs},
        "recording_hashes": sorted(hid(r) for r in per_video),
        "embedding_model_id": model_id,
        "embedding_dimension": dim,
        "embedding_dimension_source": "cli" if embedding_dim is not None else ("known_model_table" if dim else "unknown"),
        "chunker_version": chunking.CHUNKER_VERSION_TOKENS,
        "index_build_ref": index_build_ref,
        "access_policy_version": access_policy_version,
        "corpus_hash": corpus_hash,
        "id_hash": f"sha256[:{HASH_LEN}]",
    }


def build_baseline_config(embedder_key="minilm") -> dict:
    """Retrieval settings read from the code (no model is loaded, nothing is run)."""
    cfg = dataclasses.asdict(evidence.RetrievalConfig())
    pilot = config.load_pilot()
    build = inspect.signature(indexing.build_index).parameters
    hybrid_sig = inspect.signature(hybrid.hybrid_search).parameters
    return {
        "source": "defaults read from src/meeting_rag (evidence.RetrievalConfig, hybrid, indexing, chunking, config/pilot.yaml)",
        "retrieval": {"mode": "hybrid", "top_k_default": pilot.top_k, "max_passages": cfg["max_passages"],
                      "candidate_pool": cfg["candidate_pool"], "bm25_k": cfg["bm25_k"], "dense_k": cfg["dense_k"],
                      "rrf_k": cfg["rrf_k"], "expand_neighbours": cfg["expand"], "excerpt_words": cfg["excerpt_words"],
                      "rerank_top_candidates": hybrid.RERANK_TOP,
                      "hybrid_search_rrf_k_default": hybrid_sig["rrf_k"].default},
        "thresholds": {k: cfg[k] for k in ("dense_strong", "dense_weak", "coverage_strong", "coverage_weak", "rerank_strong")},
        "chunking": {"strategy_default": "tokens", "chunker_version": chunking.CHUNKER_VERSION_TOKENS,
                     "chunker_version_turns": chunking.CHUNKER_VERSION_TURNS,
                     "target_tokens_rule": "200 if embedder max_tokens <= 256 else 250 (indexing.default_target_tokens)",
                     "target_tokens_for_minilm": indexing.default_target_tokens(256),
                     "overlap_ratio": build["overlap_ratio"].default,
                     "pilot_yaml_word_chunker": {"chunk_words": pilot.chunk_words, "overlap_words": pilot.overlap_words}},
        "embedder": {"key": embedder_key,
                     "model_id": embedding.MODELS[embedder_key][0] if embedder_key in embedding.MODELS else embedder_key,
                     "dimension": KNOWN_DIMENSIONS.get(embedder_key), "available_keys": sorted(embedding.MODELS)},
        "flags": {"external_llm_enabled": pilot.external_llm_enabled, "reranker_default": "off (cli --rerank)",
                  "l1_routing_default": "off (cli --route, evidence.answer(route_top_k=None))",
                  "l1_route_top_k_cli_default": 3, "retrieval_backend": pilot.retrieval},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="snapshot_manifest.json to write")
    ap.add_argument("--baseline-config", help="also write baseline_config.yaml (JSON) here")
    ap.add_argument("--db", default=str(config.DB_PATH), help="pilot SQLite manifest (opened read-only)")
    ap.add_argument("--snapshot-id")
    ap.add_argument("--embedder", default="minilm", help="embedder key: " + " | ".join(sorted(embedding.MODELS)))
    ap.add_argument("--embedding-dim", type=int)
    ap.add_argument("--index-build-ref", help="free text: build commit / tool version of the index (no git here)")
    ap.add_argument("--access-policy-version")
    a = ap.parse_args(argv)
    try:
        conn = open_ro(a.db)
        try:
            manifest = build_manifest(conn, a.snapshot_id, a.embedder, a.embedding_dim, a.index_build_ref,
                                      a.access_policy_version)
        finally:
            conn.close()
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if a.baseline_config:
            Path(a.baseline_config).parent.mkdir(parents=True, exist_ok=True)
            Path(a.baseline_config).write_text(json.dumps(build_baseline_config(a.embedder), indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, sqlite3.Error, config.ConfigError) as exc:
        print(f"error: {exc.__class__.__name__}", file=sys.stderr)
        return 2
    print(json.dumps({"snapshot_id": manifest["snapshot_id"], "videos": manifest["video_count"],
                      "chunks": manifest["chunk_count"], "excluded": manifest["excluded_recordings_count"],
                      "corpus_hash": manifest["corpus_hash"], "baseline_config": bool(a.baseline_config)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
