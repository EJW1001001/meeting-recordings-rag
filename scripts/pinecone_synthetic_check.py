"""Live Pinecone check with SYNTHETIC text only: same answers as the local index? (guide T7)

  PYTHONPATH=src python scripts/pinecone_synthetic_check.py [--create] [--keep]

Needs PINECONE_API_KEY in .env. --create makes the serverless cosine index (384 dims, Starter plan) if it does not exist. The invented text of
scripts/search_examples.py is indexed in the `dev-synthetic` namespace, both questions are answered with the local index AND with Pinecone,
and the statuses and cited recordings are compared. The namespace is emptied at the end unless --keep. No real data is involved.
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_examples import DOCS, QUESTIONS  # noqa: E402

from meeting_rag.core import config  # noqa: E402,F401  (loads .env)
from meeting_rag.rag import evidence, indexing  # noqa: E402
from meeting_rag.rag.embedding import get_embedder  # noqa: E402
from meeting_rag.rag.pinecone_index import PineconeIndex, ensure_index  # noqa: E402
from meeting_rag.rag.vector_index import LocalVectorIndex  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--create", action="store_true")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    m = Manifest(":memory:")
    m.upsert_snapshot("synthetic", len(DOCS), "x", "synthetic", "synthetic")
    for i, (rid, text) in enumerate(DOCS.items()):
        m.upsert_recording(rid, "example-org", "synthetic", i, {})
        m.save_transcript(rid, "PLATFORM_NATIVE", text)
    embedder = get_embedder("minilm")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        local = LocalVectorIndex(Path(tmp) / "local.sqlite")
        from pinecone import Pinecone
        client = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        name = os.environ.get("PINECONE_INDEX_NAME", "meeting-recordings-rag")
        if a.create:                                    # the SDK needs the index to exist before it can open it
            print("index created:", ensure_index(client, name, embedder.dim))
            for _ in range(30):
                if client.describe_index(name).status["ready"]:
                    break
                time.sleep(2)
        pine = PineconeIndex(index_name=name, synthetic=True, dimension=embedder.dim, meta_dir=tmp, client=client)
        indexing.build_index(m, embedder, local)
        indexing.build_index(m, embedder, pine)
        expected = local.count()
        for _ in range(30):                           # eventual consistency: wait until every vector is counted
            if pine.count() >= expected:
                break
            time.sleep(2)
        print("vectors local/pinecone:", expected, pine.count())
        same = 0
        for title, question in QUESTIONS:
            r1 = evidence.answer(m.conn, local, embedder, question, top_k=3)
            r2 = evidence.answer(m.conn, pine, embedder, question, top_k=3)
            a1 = (r1["status"], [e["recording_id"] for e in r1["evidence"]])
            a2 = (r2["status"], [e["recording_id"] for e in r2["evidence"]])
            same += a1 == a2
            print(f"{title}: local={a1} pinecone={a2} {'SAME' if a1 == a2 else 'DIFFERENT'}")
        if not a.keep:
            pine.delete(pine.ids())
            print("namespace emptied")
        local.close()
    m.close()
    print("RESULT:", f"{same}/{len(QUESTIONS)} identical")
    return 0 if same == len(QUESTIONS) else 1


if __name__ == "__main__":
    sys.exit(main())
