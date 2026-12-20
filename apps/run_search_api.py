"""Run the local search API:  python apps/run_search_api.py   (http://127.0.0.1:8020, /health and /search)

Hybrid search is enabled only when BOTH are set (nothing is downloaded or loaded otherwise; keyword mode):
  MEETING_EMBEDDER=minilm      embedding model key
  MEETING_INDEX_PATH=<path>    vector index built by the indexing step
Summaries (POST /summary) need MEETING_LLM_MODEL=qwen3:4b (local Ollama; MEETING_LLM_URL must be loopback).
Optional: MEETING_API_KEY (bearer token required on /search), PILOT_DB_PATH (see config.py)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import uvicorn  # noqa: E402

from meeting_rag.api import create_app  # noqa: E402
from meeting_rag.rag.evidence import RetrievalConfig  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

HOST, PORT = "127.0.0.1", 8020


def build_app():
    embedder = index = None
    name, index_path = os.getenv("MEETING_EMBEDDER"), os.getenv("MEETING_INDEX_PATH")
    if name and index_path:
        from meeting_rag.rag.embedding import get_embedder  # heavy import only when configured
        from meeting_rag.rag.vector_index import LocalVectorIndex
        embedder, index = get_embedder(name), LocalVectorIndex(index_path)
    llm = llm_model = None
    if os.getenv("MEETING_LLM_MODEL"):                      # local LLM only (Ollama); the client refuses non-local addresses
        from meeting_rag.llm.summarize import DEFAULT_URL, LocalLLM
        llm_model = os.environ["MEETING_LLM_MODEL"]
        llm = LocalLLM(llm_model, os.getenv("MEETING_LLM_URL", DEFAULT_URL))
    reranker = None
    if embedder is not None and os.getenv("MEETING_RERANKER"):      # cross-encoder, must already be in the model cache
        from meeting_rag.rag.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker()
    cfg = RetrievalConfig(excerpt_words=200)                        # the caller's model writes from these passages
    return create_app(Manifest(), embedder=embedder, index=index, llm=llm, llm_model=llm_model, cfg=cfg, reranker=reranker)


if __name__ == "__main__":
    uvicorn.run(build_app(), host=HOST, port=PORT)
