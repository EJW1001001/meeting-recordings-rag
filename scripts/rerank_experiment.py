"""Measure whether a cross-encoder reranker separates answerable from unanswerable questions better than the dense cosine. MEASUREMENT ONLY.

  PYTHONPATH=src python scripts/rerank_experiment.py [--queries FILE] [--out reports/reranker_heavy_200tok.md] [--model BAAI/bge-reranker-v2-m3]

For every labeled question it takes the real hybrid candidates (the same ones `evidence.answer` uses), scores each candidate passage with the local
cross-encoder (offline: the model must already be in the Hugging Face cache; nothing is downloaded and no text leaves the machine), and reports
numbers only:
  ranking     recall@5 and MRR when the candidates are ordered by reranker score instead of RRF
  separation  AUC of 'best reranker score of the question' for answerable (relevant passage among the candidates) vs no-answer questions
              (the same AUC for the best dense cosine, for comparison)
  threshold   a sweep of reranker thresholds: share of no-answer questions that would get EVIDENCE_FOUND (false certainty) and share of
              answerable questions with EVIDENCE_FOUND and a labeled passage among the top 5 (confident recall)
Scores are cached (numbers only) in `<data dir>/rerank_scores.json` so a rerun is instant.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")                      # never download in this experiment
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import cli  # noqa: E402
from meeting_rag.core import config  # noqa: E402
from meeting_rag.evaluation import retrieval_eval  # noqa: E402
from meeting_rag.rag import evidence, hybrid  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

TOP_K = 5


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def auc(pos: list, neg: list) -> float:
    """P(score of a random positive > score of a random negative), ties count half."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def collect(m, index, embedder, queries, scorer) -> list:
    cfg = evidence.RetrievalConfig()
    out = []
    for n, q in enumerate(queries, 1):
        candidates = hybrid.hybrid_search(m.conn, index, embedder, q["query"], top_k=cfg.candidate_pool, allow=None,
                                          bm25_k=cfg.bm25_k, dense_k=cfg.dense_k, rrf_k=cfg.rrf_k, rerank=None)
        passages = hybrid.merge_neighbors(m.conn, candidates, cfg.expand)
        relevant = set() if q.get("expect_abstain") else retrieval_eval._relevant_ids(m.conn, q.get("relevant", []))
        scores = scorer(q["query"], [p["scored_text"] for p in passages])
        out.append({"abstain": bool(q.get("expect_abstain")),
                    "rows": [{"dense": p["dense_score"] or 0.0, "rrf": p["rrf_score"], "rerank": s, "first": p["chunk_ids"][0],
                              "rel": bool(relevant & set(p["chunk_ids"]))} for p, s in zip(passages, scores)]})
        if n % 10 == 0:
            print(f"  scored {n}/{len(queries)} questions", file=sys.stderr, flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--queries", default=str(Path(config.DATA_DIR) / "silver" / "labeling" / "my_queries.json"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reports" / "reranker_heavy_200tok.md"))
    ap.add_argument("--model", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--max-length", type=int, default=512)
    a = ap.parse_args()
    m = Manifest()
    cfg0 = evidence.RetrievalConfig()                    # the cache is per model AND per chunking setting: scores of another setting are not reusable
    n_chunks = m.conn.execute("SELECT COUNT(*) FROM chunks c JOIN transcripts t USING(transcript_id) WHERE t.is_current=1").fetchone()[0]
    cache = Path(config.DATA_DIR) / f"rerank_scores_{a.model.replace('/', '_')}_x{cfg0.expand}_p{cfg0.candidate_pool}_c{n_chunks}.json"
    embedder, index = cli._dense_checked(m, "minilm")
    queries, _ = retrieval_eval.load_queries(a.queries)
    t0 = time.time()
    if cache.exists() and json.loads(cache.read_text(encoding="utf-8")).get("n") == len(queries):
        data = json.loads(cache.read_text(encoding="utf-8"))["data"]
    else:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(a.model, max_length=a.max_length, device="cpu")

        def scorer(question, texts):
            if not texts:
                return []
            raw = ce.predict([(question, t) for t in texts], batch_size=8, show_progress_bar=False)
            return [float(x) if 0.0 <= float(x) <= 1.0 else sigmoid(float(x)) for x in raw]
        data = collect(m, index, embedder, queries, scorer)
        cache.write_text(json.dumps({"n": len(queries), "data": data}), encoding="utf-8")
    seconds = round(time.time() - t0, 1)

    ans = [d for d in data if not d["abstain"]]
    noa = [d for d in data if d["abstain"]]
    ans_rel = [d for d in ans if any(r["rel"] for r in d["rows"])]            # answerable AND a labeled passage is among the candidates
    best = lambda d, k: max((r[k] for r in d["rows"]), default=0.0)  # noqa: E731

    def ranking(key):
        hit5 = rr = 0.0
        for d in ans:
            order = sorted(d["rows"], key=lambda r: (-r[key], r["first"]))
            ranks = [i for i, r in enumerate(order, 1) if r["rel"]]
            hit5 += bool(ranks and ranks[0] <= TOP_K)
            rr += (1.0 / ranks[0]) if ranks else 0.0
        return round(hit5 / len(ans), 4), round(rr / len(ans), 4)
    rk_rrf, rk_re, rk_dense = ranking("rrf"), ranking("rerank"), ranking("dense")

    def sweep(key, thresholds):
        rows = []
        for t in thresholds:
            fc = sum(best(d, key) >= t for d in noa) / len(noa)
            cr = 0
            for d in ans:
                top = sorted(d["rows"], key=lambda r: (-r[key], r["first"]))[:TOP_K]
                cr += best(d, key) >= t and any(r["rel"] for r in top)
            rows.append((t, round(fc, 4), round(cr / len(ans), 4)))
        return rows
    dens_sweep = sweep("dense", [0.45, 0.50, 0.55, 0.60, 0.65])
    rer_sweep = sweep("rerank", [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90])
    q = lambda xs, p: round(sorted(xs)[min(len(xs) - 1, int(p * len(xs)))], 3) if xs else None  # noqa: E731

    lines = ["# Reranker experiment (measurement only; nothing was changed)", "",
             f"Model `{a.model}` (local cache, CPU, max length {a.max_length}); {len(data)} labeled questions: {len(ans)} answerable "
             f"({len(ans_rel)} with a labeled passage among the hybrid candidates), {len(noa)} without an answer. Scoring took {seconds} s. "
             "Numbers only. n is small: differences of one or two questions are noise, and the questions were not used to train anything.", "",
             "## 1. Ordering the candidates (answerable questions)", "| order by | recall@5 | MRR |", "|---|---|---|",
             f"| RRF (today) | {rk_rrf[0]} | {rk_rrf[1]} |", f"| dense cosine | {rk_dense[0]} | {rk_dense[1]} |", f"| reranker | {rk_re[0]} | {rk_re[1]} |", "",
             "## 2. Separating answerable from unanswerable questions (best score of the question)",
             f"AUC with the reranker: **{auc([best(d, 'rerank') for d in ans_rel], [best(d, 'rerank') for d in noa])}**; AUC with the dense cosine: "
             f"{auc([best(d, 'dense') for d in ans_rel], [best(d, 'dense') for d in noa])} (0.5 = no separation, 1.0 = perfect).", "",
             "| group | n | reranker p25 / p50 / p75 | dense p25 / p50 / p75 |", "|---|---|---|---|",
             f"| answerable with labeled candidate | {len(ans_rel)} | {[q([best(d, 'rerank') for d in ans_rel], p) for p in (.25, .5, .75)]} | {[q([best(d, 'dense') for d in ans_rel], p) for p in (.25, .5, .75)]} |",
             f"| no answer | {len(noa)} | {[q([best(d, 'rerank') for d in noa], p) for p in (.25, .5, .75)]} | {[q([best(d, 'dense') for d in noa], p) for p in (.25, .5, .75)]} |", "",
             "## 3. Threshold sweep (EVIDENCE_FOUND when the best score of the question reaches the threshold)",
             "| score | threshold | false certainty (no-answer) | confident recall (answerable) |", "|---|---|---|---|"]
    lines += [f"| dense cosine | {t} | {fc} | {cr} |" for t, fc, cr in dens_sweep]
    lines += [f"| reranker | {t} | {fc} | {cr} |" for t, fc, cr in rer_sweep]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
