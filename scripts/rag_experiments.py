"""Sweep chunking / retrieval settings and report quality AND cost. MEASUREMENT ONLY: works on a COPY of the pilot database.

  PYTHONPATH=src python scripts/rag_experiments.py [--queries FILE] [--out reports/rag_experiments.md] [--only NAME ...]

Each configuration re-chunks every current transcript of the copy, embeds the chunks into a scratch index, and runs the labeled
evaluation (the same `retrieval_eval.evaluate` as `cli eval`). The pilot database and its real index are never opened for writing.
Output is numbers only (no text). Labels are span-based (`contains`), so they survive re-chunking; `labels_lost` counts labels whose
span is cut by a chunk boundary in that configuration (those questions then count as misses: read them as a cost of small chunks).

Columns: quality (recall@5, MRR, recording_hit@3), abstention (false confidence, confident recall: these depend on the evidence thresholds,
which were calibrated for the base configuration, so compare them with care) and cost (chunks, index size, build seconds, median query ms).
"""
import argparse
import dataclasses
import sqlite3
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from meeting_rag.core import config, fingerprint  # noqa: E402
from meeting_rag.evaluation import retrieval_eval, stats  # noqa: E402
from meeting_rag.rag import chunking, evidence, hybrid, indexing  # noqa: E402
from meeting_rag.rag.embedding import get_embedder  # noqa: E402
from meeting_rag.rag.vector_index import LocalVectorIndex  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

BASE = {"model": "minilm", "target": 150, "overlap": 0.15, "expand": 0, "mode": "hybrid"}
GRID = [
    ("base (150 tok, 15 %)", {}),
    ("chunk 80", {"target": 80}),
    ("chunk 120", {"target": 120}),
    ("chunk 200", {"target": 200}),
    ("chunk 250", {"target": 250}),
    ("overlap 0", {"overlap": 0.0}),
    ("overlap 30 %", {"overlap": 0.30}),
    ("neighbours +1", {"expand": 1}),
    ("chunk 200 + neighbours +1", {"target": 200, "expand": 1}),
    ("keyword only (no vectors)", {"mode": "keyword"}),
    ("200 + nb1, dense 0.60 / 0.45", {"target": 200, "expand": 1, "dense_strong": 0.60, "dense_weak": 0.45}),
    ("200 + nb1, dense 0.65 / 0.50", {"target": 200, "expand": 1, "dense_strong": 0.65, "dense_weak": 0.50}),
    ("200 + nb1, dense 0.70 / 0.55", {"target": 200, "expand": 1, "dense_strong": 0.70, "dense_weak": 0.55}),
    ("200 + nb1, dense 0.50 / 0.35", {"target": 200, "expand": 1, "dense_strong": 0.50, "dense_weak": 0.35}),
]


QUERY_PREFIX = "Represent this sentence for searching relevant passages: "     # documented query instruction of the BGE / Arctic models
HF = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
      "arctic-xs": ("Snowflake/snowflake-arctic-embed-xs", QUERY_PREFIX),
      "bge-small": ("BAAI/bge-small-en-v1.5", QUERY_PREFIX)}
BEST = {"target": 200, "expand": 1}
RANK_ONLY = {"dense_strong": 0.0, "dense_weak": 0.0}                              # every passage passes: measures the ordering only
GRID_EMBEDDERS = [(f"{m}: ranking only (200 + nb1)", {**BEST, **RANK_ONLY, "model": m}) for m in HF] + \
                 [(f"{m}: dense {s} / {w}", {**BEST, "model": m, "dense_strong": s, "dense_weak": w})
                  for m in ("arctic-xs", "bge-small") for s, w in ((0.50, 0.35), (0.60, 0.45), (0.70, 0.55))]


GRID_SEMANTIC = [("fixed 200, overlap 0 + nb1", {**BEST, "overlap": 0.0}),
                 ("fixed 200, overlap 0 + nb1: ranking only", {**BEST, "overlap": 0.0, **RANK_ONLY})]
for _pct, _min, _max in ((70, 60, 200), (80, 80, 200), (60, 100, 250)):
    _o = {"target": _max, "expand": 1, "chunker": "semantic", "pct": _pct, "min": _min}
    GRID_SEMANTIC += [(f"semantic cut>=p{_pct}, min {_min}, max {_max} + nb1", _o),
                      (f"semantic cut>=p{_pct}, min {_min}, max {_max} + nb1: ranking only", {**_o, **RANK_ONLY})]


def semantic_builder(embedder, pct, min_tokens):
    """Chunker that cuts where the topic changes: units (sentences or ASR segments) are embedded, the dissimilarity of the two
    windows around each boundary is computed, and a chunk is closed at a boundary in the top (100 - pct) % of dissimilarity once it
    holds `min_tokens`, or earlier when the next unit would exceed the target. No overlap (the neighbour chunk at search time gives
    the context). Same output shape as `chunking.build_chunks_by_tokens`."""
    def build(transcript_id, recording_id, text=None, segments=None, count_tokens=None, target_tokens=150, overlap_ratio=0.15,
              max_tokens=None):
        cap = max_tokens or target_tokens
        target = min(target_tokens, cap)
        units = chunking._units(text, segments, cap, count_tokens)
        n = len(units)
        if not n:
            return []
        vecs = embedder.embed([u[0] for u in units])
        gap = [0.0] * n
        for i in range(n - 1):
            left, right = vecs[max(i - 1, 0):i + 1].mean(axis=0), vecs[i + 1:min(i + 3, n)].mean(axis=0)
            gap[i] = 1.0 - float(left @ right / ((np.linalg.norm(left) * np.linalg.norm(right)) or 1.0))
        ordered = sorted(gap[:-1])
        thr = ordered[min(len(ordered) - 1, int(pct / 100 * len(ordered)))] if ordered else 1.0
        joined = lambda a, b: " ".join(u[0] for u in units[a:b])  # noqa: E731
        out = []

        def emit(a, b):
            body = joined(a, b)
            sha = fingerprint.sha256_text(body)
            out.append({"chunk_id": fingerprint.chunk_id(transcript_id, len(out), sha), "transcript_id": transcript_id,
                        "recording_id": recording_id, "chunk_no": len(out), "body": body, "content_sha256": sha,
                        "start_ms": units[a][1], "end_ms": units[b - 1][2]})
        start = 0
        for i in range(n):
            if i > start and count_tokens(joined(start, i + 1)) > target:
                emit(start, i)
                start = i
            if i + 1 < n and gap[i] >= thr and count_tokens(joined(start, i + 1)) >= min_tokens:
                emit(start, i + 1)
                start = i + 1
        if start < n:
            emit(start, n)
        return out
    return build


class PrefixedEmbedder:
    """Local-cache embedder (never touches the network) that adds the model's query instruction to queries only."""

    def __init__(self, key):
        from meeting_rag.rag.embedding import SentenceTransformerEmbedder
        name, self.prefix = HF[key]
        self._inner = SentenceTransformerEmbedder(name, local_only=True)
        self.name = name

    dim = property(lambda self: self._inner.dim)
    max_tokens = property(lambda self: self._inner.max_tokens)

    def count_tokens(self, text):
        return self._inner.count_tokens(text)

    def embed(self, texts, is_query=False):
        return self._inner.embed([self.prefix + t for t in texts] if is_query else texts, is_query=is_query)


def scratch_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    for p in (dst, Path(str(dst) + "-wal"), Path(str(dst) + "-shm")):
        p.unlink(missing_ok=True)
    source = sqlite3.connect(f"file:{src}?mode=ro", uri=True)         # read-only on the real database
    target = sqlite3.connect(str(dst))
    with target:
        source.backup(target)
    source.close()
    target.close()


def run_one(name, opts, scratch_db, scratch_dir, queries) -> dict:
    o = {**BASE, **opts}
    m = Manifest(scratch_db)
    cfg = dataclasses.replace(evidence.RetrievalConfig(), expand=o["expand"],
                              **{k: o[k] for k in ("dense_strong", "dense_weak") if k in o})
    embedder = index = None
    build = 0.0
    size = 0
    chunks = 0
    try:
        if o["mode"] == "hybrid":
            embedder = PrefixedEmbedder(o["model"]) if o["model"] in HF else get_embedder(o["model"])
            path = scratch_dir / f"{o['model']}_{abs(hash(name))}.sqlite"
            path.unlink(missing_ok=True)
            index = LocalVectorIndex(path)
            t0 = time.time()
            original = chunking.build_chunks_by_tokens
            if o.get("chunker") == "semantic":
                chunking.build_chunks_by_tokens = semantic_builder(embedder, o["pct"], o["min"])
            try:
                rep = indexing.build_index(m, embedder, index, target_tokens=o["target"], overlap_ratio=o["overlap"])
            finally:
                chunking.build_chunks_by_tokens = original
            build = round(time.time() - t0, 1)
            chunks = rep["chunks"]
            index.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")     # the index runs in WAL mode: flush before measuring the file
            size = path.stat().st_size
        else:
            chunks = m.conn.execute("SELECT COUNT(*) FROM chunks c JOIN transcripts t USING(transcript_id) WHERE t.is_current=1").fetchone()[0]
        times = []

        def answer_fn(question, k):
            t = time.perf_counter()
            r = (evidence.answer(m.conn, index, embedder, question, top_k=k, cfg=cfg) if o["mode"] == "hybrid"
                 else evidence.answer(m.conn, None, None, question, top_k=k, cfg=cfg, mode="keyword"))
            times.append((time.perf_counter() - t) * 1000)
            return r
        rep = retrieval_eval.evaluate(m.conn, queries, 5, answer_fn, recording_k=3)
        pool = "-"
        if o["mode"] == "hybrid":                      # ceiling for any reranker: the labeled passage is among the fused candidates
            answerable = [q for q in queries if not q.get("expect_abstain")]
            hits = 0
            for q in answerable:
                cands = hybrid.hybrid_search(m.conn, index, embedder, q["query"], top_k=cfg.candidate_pool, allow=None,
                                             bm25_k=cfg.bm25_k, dense_k=cfg.dense_k, rrf_k=cfg.rrf_k, rerank=None)
                found = set().union(*[set(p["chunk_ids"]) for p in hybrid.merge_neighbors(m.conn, cands, cfg.expand)] or [set()])
                hits += bool(retrieval_eval._relevant_ids(m.conn, q.get("relevant", [])) & found)
            pool = round(hits / len(answerable), 4)
        ci = stats.report_with_ci(rep, keys=("recall_at_5", "mrr"))
        return {"name": name, "chunks": chunks, "kib": round(size / 1024), "build_s": build,
                "ms": round(statistics.median(times)), "recall5": rep["recall_at_5"], "mrr": rep["mrr"],
                "ndcg5": rep["ndcg_at_5"], "hit1": rep["hit_at_1"], "pool": pool,
                "r5_ci": f"{ci['recall_at_5']['low']:.2f}-{ci['recall_at_5']['high']:.2f}",
                "mrr_ci": f"{ci['mrr']['low']:.2f}-{ci['mrr']['high']:.2f}",
                "rec3": rep["recording_hit_at_k"], "false_conf": rep["false_confidence"],
                "conf_recall": rep["confident_recall"], "labels_lost": rep["labels_without_match"]}
    finally:
        if index is not None:
            index.close()
        m.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--queries", default=str(Path(config.DATA_DIR) / "silver" / "labeling" / "my_queries.json"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reports" / "rag_experiments.md"))
    ap.add_argument("--only", nargs="*", help="run only these configuration names")
    ap.add_argument("--set", choices=("chunking", "embedders", "semantic"), default="chunking")
    a = ap.parse_args()
    grid = {"chunking": GRID, "embedders": GRID_EMBEDDERS, "semantic": GRID_SEMANTIC}[a.set]
    if a.set != "chunking" and "rag_experiments.md" in a.out:
        a.out = a.out.replace("rag_experiments.md", f"{'embedder' if a.set == 'embedders' else 'semantic'}_experiments.md")
    problem = config.synced_problem(Path(config.DATA_DIR))
    if problem:
        print(problem, file=sys.stderr)
        return 2
    scratch_dir = Path(config.DATA_DIR) / "experiments"
    scratch_db = scratch_dir / "scratch.sqlite"
    scratch_copy(Path(config.DB_PATH), scratch_db)
    queries, _ = retrieval_eval.load_queries(a.queries)
    rows = []
    for name, opts in grid:
        if a.only and name not in a.only:
            continue
        scratch_copy(Path(config.DB_PATH), scratch_db)              # every configuration starts from the same copy
        rows.append(run_one(name, opts, scratch_db, scratch_dir, [dict(q) for q in queries]))
        print(f"  done: {name}", file=sys.stderr, flush=True)
    lines = ["# RAG experiments: chunking and retrieval settings (measurement only; the pilot database and index were not changed)", "",
             f"Same {len(queries)} labeled questions for every row, on a copy of the database, embedder MiniLM-L6 unless stated. "
             "Numbers only. n is small: differences of one or two questions are noise. `false confidence` and `confident recall` depend on "
             "the evidence thresholds (calibrated for the base row), so a chunk size that shifts the cosine scores is not judged fairly by them.", "",
             "Intervals are 95 % bootstrap confidence intervals over the answerable questions (they are wide: n = 42).", "",
             "| configuration | chunks | index KiB | build s | median query ms | recall@5 (95 % CI) | MRR (95 % CI) | nDCG@5 | hit@1 | labeled passage in the 20 candidates | recording hit@3 | false confidence | confident recall | labels lost |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['chunks']} | {r['kib']} | {r['build_s']} | {r['ms']} | {r['recall5']} ({r['r5_ci']}) | "
                     f"{r['mrr']} ({r['mrr_ci']}) | {r['ndcg5']} | {r['hit1']} | {r['pool']} | {r['rec3']} | {r['false_conf']} | {r['conf_recall']} | {r['labels_lost']} |")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
