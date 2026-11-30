"""Contracts between the RAG stages (Knowledge Base Analysis PDF, stages 5-8). Concrete classes plug in behind them:
the embedding model, the vector store and the retriever can change without touching the rest (PDF p.7: keep the code
behind a swappable VectorIndex interface; Pinecone/Qdrant adapters come later).

Vectors are float32, L2-normalized, so the dot product is the cosine similarity. One index per embedding model.
"""
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Hit:
    """One search result. `id` is the chunk_id; `score` is a similarity (higher = closer), not a probability."""
    id: str
    score: float
    metadata: dict = field(default_factory=dict)


class Embedder(Protocol):
    name: str          # model identifier stored with the index, e.g. "sentence-transformers/all-MiniLM-L6-v2"
    dim: int           # vector length
    max_tokens: int    # input limit of the model: longer text is silently truncated, so chunks must stay below it

    def count_tokens(self, text: str) -> int:
        """Token count with the model's OWN tokenizer."""

    def embed(self, texts: list, is_query: bool = False) -> np.ndarray:
        """Shape (len(texts), dim), float32, L2-normalized. `is_query` selects a query prompt when the model needs one."""


class VectorIndex(Protocol):
    def upsert(self, ids: list, vectors: np.ndarray, metadata: list) -> None:
        """Insert or overwrite by id (deterministic ids make retries idempotent)."""

    def query(self, vector: np.ndarray, top_k: int, allow: dict | None = None) -> list:
        """Hits sorted by descending score. `allow` = {"recording_id": [ids...]}: only those are searched (the access
        filter is applied INSIDE the search, never after it)."""

    def delete(self, ids: list) -> int:
        """Remove ids; returns how many existed."""

    def count(self) -> int:
        ...

    def ids(self) -> list:
        """Every stored id (used to reconcile stale vectors after a transcript changes)."""

    def get_meta(self, key: str):
        """Small key/value store for the config fingerprint (model, chunker, sizes)."""

    def set_meta(self, key: str, value) -> None:
        ...
