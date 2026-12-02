"""Pinecone adapter behind the VectorIndex interface (guide T7). OPTIONAL: the default backend stays the local SQLite index.

Pinecone only STORES and SEARCHES vectors; the embeddings are still made locally by the embedder. Only the vector and one metadata field
(`recording_id`, for the access filter) are sent: never chunk text, titles or transcripts. The retrieval code is unchanged: BM25, the chunk
text and the evidence gate stay local.

Guard: vectors derived from real meetings must not leave the machine without the owner's approval. The adapter therefore refuses to
work unless the caller declares `synthetic=True` (scripts that use invented text) or the environment has PINECONE_REAL_DATA_APPROVED=1.
The API key is read from PINECONE_API_KEY only (never printed, never stored). Config fingerprint (`get_meta`/`set_meta`) is a small local
JSON file next to the index, because Pinecone has no key/value store.

Pinecone is eventually consistent: a vector may take a few seconds to be searchable after an upsert.
"""
import json
import os
from pathlib import Path

import numpy as np

from ..core import config
from ..core.interfaces import Hit

DEFAULT_INDEX = "meeting-recordings-rag"
DEFAULT_NAMESPACE = "dev-synthetic"
BATCH = 100


class PineconeRefused(RuntimeError):
    """Real-data use without approval, or missing configuration."""


class PineconeIndex:
    def __init__(self, index_name=None, namespace=None, synthetic=False, client=None, meta_dir=None, dimension=384):
        approved = os.environ.get("PINECONE_REAL_DATA_APPROVED") == "1"
        if not (synthetic or approved):
            raise PineconeRefused("Pinecone is hosted outside this machine. Use it with synthetic text only, or set "
                                  "PINECONE_REAL_DATA_APPROVED=1 after the owner approves sending vectors of real meetings.")
        self.index_name = index_name or os.environ.get("PINECONE_INDEX_NAME", DEFAULT_INDEX)
        self.namespace = namespace or os.environ.get("PINECONE_NAMESPACE", DEFAULT_NAMESPACE)
        self.dimension = dimension
        if client is None:
            key = os.environ.get("PINECONE_API_KEY")
            if not key:
                raise PineconeRefused("PINECONE_API_KEY is not set (put it in .env, never in code or chat)")
            from pinecone import Pinecone
            client = Pinecone(api_key=key)
        self.pc = client
        self.index = self.pc.Index(self.index_name)
        folder = Path(meta_dir or (config.DATA_DIR / "index"))
        self._meta_path = folder / f"pinecone_{self.index_name}_{self.namespace}.meta.json"

    # ---- VectorIndex ----------------------------------------------------------------------------
    def upsert(self, ids: list, vectors: np.ndarray, metadata: list) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension or not (len(ids) == len(vectors) == len(metadata)):
            raise ValueError("ids, vectors and metadata must align and the vector width must be the index dimension")
        rows = [{"id": str(i), "values": v.tolist(), "metadata": {"recording_id": str(m.get("recording_id", ""))}}
                for i, v, m in zip(ids, vectors, metadata)]
        for start in range(0, len(rows), BATCH):
            self.index.upsert(vectors=rows[start:start + BATCH], namespace=self.namespace)

    def query(self, vector: np.ndarray, top_k: int, allow: dict | None = None) -> list:
        if top_k < 1:
            return []
        flt = None
        if allow is not None:
            wanted = [str(x) for x in (allow.get("recording_id") or [])]
            if not wanted:
                return []
            flt = {"recording_id": {"$in": wanted}}          # the access filter runs INSIDE the search
        res = self.index.query(vector=np.asarray(vector, dtype=np.float32).reshape(-1).tolist(), top_k=top_k,
                               namespace=self.namespace, filter=flt, include_metadata=True)
        hits = [Hit(id=m["id"], score=float(m["score"]), metadata=dict(m.get("metadata") or {})) for m in _matches(res)]
        return sorted(hits, key=lambda h: (-h.score, h.id))          # same tie rule as the local index

    def delete(self, ids: list) -> int:
        wanted = [str(i) for i in dict.fromkeys(ids)]
        existing = 0
        for start in range(0, len(wanted), BATCH):
            part = wanted[start:start + BATCH]
            found = self.index.fetch(ids=part, namespace=self.namespace)
            existing += len(_fetched(found))
            self.index.delete(ids=part, namespace=self.namespace)
        return existing

    def count(self) -> int:
        stats = self.index.describe_index_stats()
        namespaces = _get(stats, "namespaces") or {}
        ns = namespaces.get(self.namespace)
        return int(_get(ns, "vector_count") or 0) if ns is not None else 0

    def ids(self) -> list:
        out = []
        for page in self.index.list(namespace=self.namespace):
            out.extend(page if isinstance(page, list) else [page])
        return sorted(out)

    def close(self) -> None:
        pass

    def get_meta(self, key: str):
        return self._read_meta().get(key)

    def set_meta(self, key: str, value) -> None:
        meta = self._read_meta()
        meta[key] = value
        self._meta_path.parent.mkdir(parents=True, exist_ok=True)
        self._meta_path.write_text(json.dumps(meta), encoding="utf-8")

    def _read_meta(self) -> dict:
        try:
            return json.loads(self._meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}


def _get(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _matches(res) -> list:
    out = []
    for m in _get(res, "matches") or []:
        out.append({"id": _get(m, "id"), "score": _get(m, "score"), "metadata": _get(m, "metadata")})
    return out


def _fetched(res) -> dict:
    return _get(res, "vectors") or {}


def ensure_index(client, name=DEFAULT_INDEX, dimension=384, cloud="aws", region="us-east-1") -> bool:
    """Create the serverless cosine index when it does not exist (Starter plan). Returns True when it was created."""
    if client.has_index(name):
        return False
    from pinecone import ServerlessSpec
    client.create_index(name=name, dimension=dimension, metric="cosine", spec=ServerlessSpec(cloud=cloud, region=region))
    return True
