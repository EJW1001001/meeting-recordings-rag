"""Search-mode ablation: keywords only vs meaning only (vectors only) vs keywords + meaning (hybrid).

Same labeled questions, same chunks, same evidence gate, same neighbour context; only the candidate lists differ:
  keyword = BM25 candidates only (the existing keyword mode)
  dense   = vector candidates only (bm25_k = 0, so RRF is just the vector ranking)
  hybrid  = BM25 + vectors fused by RRF (the production mode)
Numbers only. Usage (data dir outside OneDrive):
  $env:MEETING_LOCAL_DATA_DIR="C:\\...\\data"; python scripts/search_mode_ablation.py --queries q.json [--queries q2.json] [--out report.json]
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import cli  # noqa: E402
from meeting_rag.evaluation import retrieval_eval  # noqa: E402
from meeting_rag.rag import evidence  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

KEYS = ("queries_expecting_evidence", "recall_at_3", "recall_at_5", "mrr", "hit_at_1", "ndcg_at_5", "precision_at_3",
        "abstention_correctness", "false_confidence", "confident_recall", "citation_validity")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", action="append", required=True, help="labeled queries JSON (repeatable)")
    ap.add_argument("--model", default="minilm")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    m = Manifest()
    embedder, index = cli._dense_checked(m, args.model)
    base = evidence.RetrievalConfig()
    cfg_dense = dataclasses.replace(base, bm25_k=0)

    def hybrid(q, k):
        return evidence.answer(m.conn, index, embedder, q, top_k=k, cfg=base)

    def dense(q, k):
        return evidence.answer(m.conn, index, embedder, q, top_k=k, cfg=cfg_dense)

    modes = {"keyword": None, "dense": dense, "hybrid": hybrid}
    report = {}
    for qpath in args.queries:
        for mode, fn in modes.items():
            r = retrieval_eval.run(m.conn, qpath, None, answer_fn=fn)
            report[f"{Path(qpath).name}::{mode}"] = {k: r.get(k) for k in KEYS}
    for name, vals in report.items():
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in vals.items()})
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    m.close()


if __name__ == "__main__":
    main()
