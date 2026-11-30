"""Where does retrieval fail? Numbers only (no question text, no transcript text, no ids of content): by question type, by video letter, per failure.

  PYTHONPATH=src python scripts/failure_analysis.py --queries FILE [--queries FILE2 ...] [--out reports/failure_analysis.md]

For every answerable question it takes the same 20 fused candidates `evidence.answer` uses and records: whether a labeled passage is in the pool,
its rank (RRF order after merging neighbours), which retriever found it (BM25 / dense / both), and the lexical overlap between the question and the
labeled chunk (question terms present in that chunk). Overlap >= 0.6 is called "term-matching", below that "paraphrase". It also times the
retrieval (and the optional reranker) per question and reports peak memory. Nothing is written except the report.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import psutil  # noqa: E402

from meeting_rag import cli  # noqa: E402
from meeting_rag.core import config  # noqa: E402
from meeting_rag.evaluation import retrieval_eval  # noqa: E402
from meeting_rag.rag import evidence, hybrid, keyword as rag  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

TOP = 5


def letters(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {v: k for k, v in data.get("recordings", {}).items()}


def analyse(m, index, embedder, path, reranker):
    cfg = evidence.RetrievalConfig()
    back = letters(path)
    queries, _ = retrieval_eval.load_queries(path)
    rows, times, rtimes = [], [], []
    for n, q in enumerate(queries, 1):
        if q.get("expect_abstain"):
            continue
        t0 = time.perf_counter()
        cands = hybrid.hybrid_search(m.conn, index, embedder, q["query"], top_k=cfg.candidate_pool, allow=None,
                                     bm25_k=cfg.bm25_k, dense_k=cfg.dense_k, rrf_k=cfg.rrf_k)
        passages = hybrid.merge_neighbors(m.conn, cands, cfg.expand)
        times.append(time.perf_counter() - t0)
        if reranker is not None and passages:
            t1 = time.perf_counter()
            reranker(q["query"], [p["scored_text"] for p in passages])
            rtimes.append(time.perf_counter() - t1)
        rel = retrieval_eval._relevant_ids(m.conn, q.get("relevant", []))
        terms = rag.query_terms(q["query"])
        rank = next((i for i, p in enumerate(passages, 1) if rel & set(p["chunk_ids"])), None)
        found_by = None
        for c in cands:
            if c["chunk_id"] in rel:
                found_by = ("both" if c["bm25_rank"] and c["dense_rank"] else "bm25" if c["bm25_rank"] else "dense")
                break
        overlap = 0.0
        body = m.conn.execute(f"SELECT body FROM chunks WHERE chunk_id IN ({','.join('?' * len(rel))})", tuple(rel)).fetchall() if rel else []
        if body and terms:
            overlap = max(rag._coverage(terms, r[0]) for r in body)
        letter = back.get(q["relevant"][0]["recording_id"], "?") if q.get("relevant") else "?"
        rows.append({"n": n, "letter": letter, "rank": rank, "found_by": found_by, "overlap": overlap,
                     "top_recording_ok": bool(passages) and bool(set(p for p in passages[0]["chunk_ids"]) & rel) or
                     bool(passages) and passages[0]["recording_id"] in {m.conn.execute("SELECT recording_id FROM chunks WHERE chunk_id=?", (r,)).fetchone()[0] for r in rel}})
    return rows, times, rtimes


def summarise(rows) -> str:
    def stats(group):
        if not group:
            return "n=0"
        r5 = sum(bool(r["rank"] and r["rank"] <= TOP) for r in group) / len(group)
        mrr = sum((1 / r["rank"]) if r["rank"] else 0 for r in group) / len(group)
        top1 = sum(r["rank"] == 1 for r in group) / len(group)
        return f"n={len(group)} recall@5={r5:.2f} MRR={mrr:.2f} hit@1={top1:.2f}"
    out = ["| group | result |", "|---|---|", f"| all answerable | {stats(rows)} |"]
    out += [f"| term-matching questions (overlap >= 0.6) | {stats([r for r in rows if r['overlap'] >= 0.6])} |",
            f"| paraphrased questions (overlap < 0.6) | {stats([r for r in rows if r['overlap'] < 0.6])} |"]
    for who in ("bm25", "dense", "both"):
        out.append(f"| labeled passage found by {who} | {stats([r for r in rows if r['found_by'] == who])} |")
    out.append(f"| labeled passage NOT in the 20 candidates | n={sum(r['found_by'] is None for r in rows)} |")
    for letter in sorted({r["letter"] for r in rows}):
        out.append(f"| video {letter} | {stats([r for r in rows if r['letter'] == letter])} |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", action="append", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reports" / "failure_analysis.md"))
    ap.add_argument("--rerank", action="store_true", help="also time the optional reranker")
    a = ap.parse_args()
    proc = psutil.Process()
    m = Manifest()
    embedder, index = cli._dense_checked(m, "minilm")
    reranker = None
    if a.rerank:
        from meeting_rag.rag import rerank
        reranker = rerank.CrossEncoderReranker()
    all_rows, times, rtimes = [], [], []
    lines = ["# Failure analysis (numbers only)", "",
             "Same 20 fused candidates as `evidence.answer`. `overlap` = share of the question's terms present in the labeled chunk. Generated by "
             "`scripts/failure_analysis.py`; no question or transcript text appears here.", ""]
    for path in a.queries:
        rows, t, rt = analyse(m, index, embedder, path, reranker)
        all_rows += rows
        times += t
        rtimes += rt
        lines += [f"## {Path(path).stem}", summarise(rows), ""]
    fails = [r for r in all_rows if not (r["rank"] and r["rank"] <= TOP)]
    lines += ["## Failures (answerable questions whose labeled passage is not in the top 5)",
              "| question # | video | rank | found by | overlap |", "|---|---|---|---|---|"]
    lines += [f"| {r['n']} | {r['letter']} | {r['rank'] or 'not in pool'} | {r['found_by'] or '-'} | {r['overlap']:.2f} |" for r in fails]
    lines += ["", "## Cost per question (CPU, one question at a time)",
              f"- retrieval (BM25 + dense + fusion + merge), median {statistics.median(times) * 1000:.0f} ms, p95 "
              f"{sorted(times)[int(0.95 * (len(times) - 1))] * 1000:.0f} ms (query embedding included)"]
    if rtimes:
        lines.append(f"- optional reranker, median {statistics.median(rtimes) * 1000:.0f} ms, p95 {sorted(rtimes)[int(0.95 * (len(rtimes) - 1))] * 1000:.0f} ms")
    lines.append(f"- process memory now: {proc.memory_info().rss / 2**20:.0f} MiB")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
