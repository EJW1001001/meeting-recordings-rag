"""Three example searches on SYNTHETIC text (guide T7 acceptance): exact term, paraphrase, and a question with no answer.

  PYTHONPATH=src python scripts/search_examples.py [--out reports/search_examples.md]

Builds a throw-away in-memory manifest and a temporary vector index with the real pipeline (token chunker, MiniLM, hybrid search, evidence gate).
No real data, no network (the embedding model must be cached), nothing is written except the report.
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.rag import indexing, evidence  # noqa: E402
from meeting_rag.rag.embedding import get_embedder  # noqa: E402
from meeting_rag.rag.vector_index import LocalVectorIndex  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

DOCS = {
    "SYNTH-PRICING": ("The finance lead explained that every quote needs a minimum margin of twenty percent. "
                      "Standard discounts above ten percent require written approval from the regional director. "
                      "The team agreed that cost floors are reviewed every quarter by the pricing committee."),
    "SYNTH-ONBOARDING": ("The onboarding session covered customer accounts and role permissions. "
                         "New users receive read only access until the account owner approves editing rights. "
                         "Support tickets about permissions should be answered within two business days."),
    "SYNTH-SEARCH": ("The engineering group described local transcript indexing. "
                     "Transcripts are split into short passages and embedded on the local machine. "
                     "Semantic search returns the closest passages together with the recording they came from."),
}
QUESTIONS = [("Exact business term", "What is the minimum margin requirement?"),
             ("Paraphrased concept", "How are discounts controlled?"),
             ("Negative query (no answer in the corpus)", "What is the company's aircraft maintenance policy?")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reports" / "search_examples.md"))
    a = ap.parse_args()
    m = Manifest(":memory:")
    m.upsert_snapshot("synthetic", len(DOCS), "x", "synthetic", "synthetic")
    for i, (rid, text) in enumerate(DOCS.items()):
        m.upsert_recording(rid, "example-org", "synthetic", i, {})
        m.save_transcript(rid, "PLATFORM_NATIVE", text)
    embedder = get_embedder("minilm")
    with tempfile.TemporaryDirectory() as tmp:
        index = LocalVectorIndex(Path(tmp) / "synthetic.sqlite")
        indexing.build_index(m, embedder, index)
        lines = ["# Search examples (synthetic text, 3 recordings)", "",
                 "Built by `scripts/search_examples.py` with the real pipeline: token chunker, MiniLM, hybrid BM25 + dense, evidence gate. "
                 "The text is invented; no real meeting is involved. Retrieval quality on real data is in `reports/rag_experiments.md`.", ""]
        for title, question in QUESTIONS:
            r = evidence.answer(m.conn, index, embedder, question, top_k=3)
            lines += [f"## {title}", f"Question: {question}", f"Status: **{r['status']}**", ""]
            for e in r["evidence"]:
                s = e["scores"]
                lines.append(f"- `{e['recording_id']}` ({s['strength']}, dense {s['dense']}, coverage {s['coverage']}): {e['excerpt']}")
            if not r["evidence"]:
                lines.append("- no passage passed the evidence thresholds; nothing is returned and no answer is invented.")
            lines.append("")
        index.close()
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    m.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
