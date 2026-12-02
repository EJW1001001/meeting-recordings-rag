"""Entirely local smoke test (guide T3): fingerprint, chunk, embed and rank a SYNTHETIC transcript. No recordings API, no credentials, no network.

  PYTHONPATH=src python scripts/smoke_local.py

The embedding model must already be in the Hugging Face cache (nothing is downloaded here). Word-window chunks are used for this isolated
smoke only; the real pipeline uses the token-aware chunker (rag/chunking.py).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from meeting_rag.core import fingerprint  # noqa: E402

TRANSCRIPT = """
The team discussed pricing margin protection and approved cost floors.
Standard discounts require approval under the company delegation policy.
The engineering group described local transcript indexing and semantic search.
A separate meeting explained customer onboarding and role permissions.
"""
QUERY = "What did the team say about pricing margins and discounts?"
SIZE, OVERLAP = 14, 4


def main() -> int:
    normalized = fingerprint.canonical_text(TRANSCRIPT)
    sha = fingerprint.sha256_text(normalized)
    words = normalized.split()
    assert OVERLAP < SIZE
    chunks = []
    for start in range(0, len(words), SIZE - OVERLAP):
        chunks.append(" ".join(words[start:start + SIZE]))
        if start + SIZE >= len(words):
            break
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    vectors = np.asarray(model.encode(chunks, normalize_embeddings=True))
    query = model.encode([QUERY], normalize_embeddings=True)[0]
    scores = vectors @ query
    order = np.argsort(-scores)
    print("transcript_sha256:", sha)
    print("chunk_count:", len(chunks))
    print("embedding_dimension:", len(query))
    for rank, i in enumerate(order[:3], 1):
        print(f"{rank}. score={scores[i]:.3f} | {chunks[i]}")
    assert len(chunks) >= 3 and len(sha) == 64 and len(query) > 0
    assert "pricing" in chunks[order[0]] or "discounts" in chunks[order[0]], "top chunk should be about pricing/discounts"
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
