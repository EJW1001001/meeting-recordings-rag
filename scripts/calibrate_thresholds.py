"""Measure how the evidence thresholds (dense cosine and keyword coverage) trade answering well against refusing correctly.

  PYTHONPATH=src python scripts/calibrate_thresholds.py [--queries FILE] [--out reports/threshold_calibration.md]

It runs the real hybrid retrieval once for every labeled question (the same candidates and neighbour merge that `evidence.answer` uses),
keeps each passage's dense score, keyword coverage and relevance to the human label, and then SIMULATES the strong / weak / insufficient rule
for many threshold pairs. Nothing is changed in the configuration: it only measures and prints a table (numbers only, never text).
"found" = the status EVIDENCE_FOUND (some returned passage is strong); "answered" = EVIDENCE_FOUND or PARTIAL.
  false_certainty   share of NO-ANSWER questions that got EVIDENCE_FOUND (lower is better)
  answered_noans    share of NO-ANSWER questions that got any evidence (lower is better)
  confident_recall  share of ANSWERABLE questions with EVIDENCE_FOUND and a labeled passage among the returned ones (higher is better)
  recall_5          share of ANSWERABLE questions with a labeled passage among the returned ones (higher is better)
  score             confident_recall - false_certainty (Youden-style; a way to rank pairs, not a target)
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import cli  # noqa: E402
from meeting_rag.core import config  # noqa: E402
from meeting_rag.evaluation import retrieval_eval  # noqa: E402
from meeting_rag.rag import evidence, hybrid  # noqa: E402
from meeting_rag.rag import keyword as rag  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

TOP_K = 5


def collect(m, index, embedder, queries) -> list:
    cfg = evidence.RetrievalConfig()
    out = []
    for q in queries:
        terms = rag.query_terms(q["query"])
        candidates = hybrid.hybrid_search(m.conn, index, embedder, q["query"], top_k=cfg.candidate_pool, allow=None,
                                          bm25_k=cfg.bm25_k, dense_k=cfg.dense_k, rrf_k=cfg.rrf_k, rerank=None)
        passages = hybrid.merge_neighbors(m.conn, candidates, cfg.expand)
        relevant = set() if q.get("expect_abstain") else retrieval_eval._relevant_ids(m.conn, q.get("relevant", []))
        rows = [{"dense": p["dense_score"] or 0.0, "cov": evidence._coverage(terms, p["scored_text"]), "rrf": p["rrf_score"],
                 "first": p["chunk_ids"][0], "rel": bool(relevant & set(p["chunk_ids"]))} for p in passages]
        out.append({"abstain": bool(q.get("expect_abstain")), "rows": rows})
    return out


def status_of(rows, ds, dw, cs, cw):
    """(status, relevant_returned) for one question under thresholds dense strong/weak and coverage strong/weak."""
    passing = []
    for r in rows:
        strength = "strong" if (r["dense"] >= ds or r["cov"] >= cs) else "weak" if (r["dense"] >= dw or r["cov"] >= cw) else None
        if strength:
            passing.append((strength, r))
    passing.sort(key=lambda x: (x[0] != "strong", -x[1]["rrf"], x[1]["first"]))
    valid = passing[:TOP_K]
    status = "FOUND" if any(s == "strong" for s, _ in valid) else "PARTIAL" if valid else "NONE"
    return status, any(r["rel"] for _, r in valid)


def evaluate(data, ds, dw, cs, cw) -> dict:
    ans = [d for d in data if not d["abstain"]]
    noa = [d for d in data if d["abstain"]]
    res_a = [status_of(d["rows"], ds, dw, cs, cw) for d in ans]
    res_n = [status_of(d["rows"], ds, dw, cs, cw) for d in noa]
    pct = lambda k, n: round(k / n, 4) if n else 0.0  # noqa: E731
    fc = pct(sum(s == "FOUND" for s, _ in res_n), len(noa))
    cr = pct(sum(s == "FOUND" and rel for s, rel in res_a), len(ans))
    return {"false_certainty": fc, "answered_noans": pct(sum(s != "NONE" for s, _ in res_n), len(noa)), "confident_recall": cr,
            "recall_5": pct(sum(rel for _, rel in res_a), len(ans)), "refused_answerable": pct(sum(s == "NONE" for s, _ in res_a), len(ans)),
            "score": round(cr - fc, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--queries", default=str(Path(config.DATA_DIR) / "silver" / "labeling" / "my_queries.json"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reports" / "threshold_calibration.md"))
    a = ap.parse_args()
    m = Manifest()
    embedder, index = cli._dense_checked(m, "minilm")
    queries, _ = retrieval_eval.load_queries(a.queries)
    data = collect(m, index, embedder, queries)
    cfg = evidence.RetrievalConfig()
    base = evaluate(data, cfg.dense_strong, cfg.dense_weak, cfg.coverage_strong, cfg.coverage_weak)
    # distribution of the best dense score and best coverage per question, by group (numbers only)
    def best(d, key):
        return max((r[key] for r in d["rows"]), default=0.0)
    q = lambda xs, p: round(sorted(xs)[min(len(xs) - 1, int(p * len(xs)))], 3) if xs else None  # noqa: E731
    dist = {}
    for name, grp in (("answerable_with_relevant_passage", [d for d in data if not d["abstain"] and any(r["rel"] for r in d["rows"])]),
                      ("no_answer", [d for d in data if d["abstain"]])):
        dens = [max((r["dense"] for r in d["rows"] if (r["rel"] or name == "no_answer")), default=0.0) for d in grp]
        covs = [max((r["cov"] for r in d["rows"] if (r["rel"] or name == "no_answer")), default=0.0) for d in grp]
        dist[name] = {"n": len(grp), "dense_p25_p50_p75": [q(dens, .25), q(dens, .5), q(dens, .75)],
                      "coverage_p25_p50_p75": [q(covs, .25), q(covs, .5), q(covs, .75)]}
    grid = []
    for ds, cs in itertools.product([round(x, 3) for x in [0.40 + 0.025 * i for i in range(0, 13)]], (0.75, 0.85, 1.01)):
        dw, cw = round(ds - 0.15, 3), round(cs - 0.25, 3) if cs <= 1 else 0.75
        grid.append({"dense_strong": ds, "coverage_strong": cs if cs <= 1 else "off", "dense_weak": dw, "coverage_weak": cw, **evaluate(data, ds, dw, cs, cw)})
    grid.sort(key=lambda g: (-g["score"], g["false_certainty"], -g["recall_5"]))
    n_ans, n_noa = sum(not d["abstain"] for d in data), sum(d["abstain"] for d in data)
    lines = ["# Evidence threshold calibration (measurement only; nothing was changed)", "",
             f"{len(data)} labeled questions: {n_ans} answerable, {n_noa} without an answer. Retrieval is the real hybrid search; statuses are simulated "
             "from each passage's dense score and keyword coverage. Numbers only, no transcript text. n is small: treat differences of one or two questions as noise.", "",
             "## Current setting", f"dense strong/weak {cfg.dense_strong}/{cfg.dense_weak}, coverage strong/weak {cfg.coverage_strong}/{cfg.coverage_weak}: "
             + ", ".join(f"{k} {v}" for k, v in base.items()), "",
             "## Score distribution (best passage per question; p25 / p50 / p75)", "| group | n | dense | coverage |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {v['dense_p25_p50_p75']} | {v['coverage_p25_p50_p75']} |" for k, v in dist.items()]
    lines += ["", "## Best 12 threshold pairs by score (confident_recall - false_certainty); weak thresholds = strong minus 0.15 (dense) and minus 0.25 (coverage)",
              "| dense strong | coverage strong | false certainty | answered no-answer | confident recall | recall@5 | refused answerable | score |",
              "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {g['dense_strong']} | {g['coverage_strong']} | {g['false_certainty']} | {g['answered_noans']} | {g['confident_recall']} | {g['recall_5']} | {g['refused_answerable']} | {g['score']} |"
              for g in grid[:12]]
    lines += ["", "## Weak threshold on its own (coverage thresholds fixed at 0.75 / 0.5): the weak cosine decides how many no-answer questions still get PARTIAL evidence",
              "| dense strong | dense weak | false certainty | answered no-answer | confident recall | recall@5 | refused answerable |", "|---|---|---|---|---|---|---|"]
    for ds, dw in itertools.product((0.50, 0.55, 0.60), (0.35, 0.40, 0.45, 0.50)):
        if dw <= ds:
            g = evaluate(data, ds, dw, 0.75, 0.5)
            lines.append(f"| {ds} | {dw} | {g['false_certainty']} | {g['answered_noans']} | {g['confident_recall']} | {g['recall_5']} | {g['refused_answerable']} |")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
