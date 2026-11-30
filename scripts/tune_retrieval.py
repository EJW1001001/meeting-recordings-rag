"""Small sweep of rrf_k and the reranker threshold. Numbers only. Choose on the DEV file, confirm on the HELD-OUT file.

  PYTHONPATH=src python scripts/tune_retrieval.py --dev FILE --heldout FILE [--out reports/retrieval_tuning.md]

Nothing is changed in the pipeline: each row is one RetrievalConfig evaluated with `evidence.answer` (local, free). Reranker scores are memoised.
"""
import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import cli  # noqa: E402
from meeting_rag.evaluation import retrieval_eval  # noqa: E402
from meeting_rag.rag import evidence, rerank  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

KEYS = ("recall_at_5", "mrr", "hit_at_1", "confident_recall", "false_confidence")
GRID = [("baseline", 60, None)] + [(f"rrf_k={k}", k, None) for k in (10, 30, 100)] + \
       [(f"rerank>={t}", 60, t) for t in (0.02, 0.05, 0.10, 0.20, 0.30)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reports" / "retrieval_tuning.md"))
    a = ap.parse_args()
    m = Manifest()
    embedder, index = cli._dense_checked(m, "minilm")
    ce, memo = rerank.CrossEncoderReranker(), {}

    def reranker(question, texts):
        miss = [t for t in texts if (question, t) not in memo]
        for t, s in zip(miss, ce(question, miss)):
            memo[(question, t)] = s
        return [memo[(question, t)] for t in texts]

    lines = ["# Retrieval tuning (measurement only)", "",
             "Chosen on the DEV file, confirmed on the HELD-OUT file. Numbers only; n is small, 1-2 questions are noise.", "",
             "| setting | set | " + " | ".join(KEYS) + " |", "|---|---|" + "---|" * len(KEYS)]
    for name, rrf_k, thr in GRID:
        cfg = replace(evidence.RetrievalConfig(), rrf_k=rrf_k, **({} if thr is None else {"rerank_strong": thr}))
        rr = None if thr is None else reranker
        for label, path in (("dev", a.dev), ("heldout", a.heldout)):
            fn = lambda q, k: evidence.answer(m.conn, index, embedder, q, top_k=k, cfg=cfg, reranker=rr)  # noqa: E731
            res = retrieval_eval.run(m.conn, path, None, answer_fn=fn)
            agg = res.get("aggregate", res)
            lines.append(f"| {name} | {label} | " + " | ".join(str(round(agg[k], 3)) for k in KEYS) + " |")
            print(lines[-1], flush=True)
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
