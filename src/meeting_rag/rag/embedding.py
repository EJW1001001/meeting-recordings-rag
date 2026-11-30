"""Embedding stage (RAG plan R1; PDF p.5-6): sentence-transformers behind the `Embedder` contract.

torch / sentence-transformers are imported lazily, so importing this module never needs them. Output is validated
on every call (shape, NaN/inf, L2 norm): a bad vector fails loudly instead of corrupting the index.
"""
import numpy as np

# key -> (model id, query prompt name or None). BGE-M3 dense and MiniLM need no query prompt.
MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", None),
    "bge-m3": ("BAAI/bge-m3", None),
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "query"),
}
NORM_TOLERANCE = 1e-3


class EmbeddingError(RuntimeError):
    """The model returned something that must not be indexed."""


def check_vectors(vectors, n, dim):
    """Fail fast: shape (n, dim), finite, L2-normalized. Returns the array as float32."""
    arr = np.asarray(vectors)
    if arr.shape != (n, dim):
        raise EmbeddingError(f"Embedding shape {arr.shape}, expected {(n, dim)}")
    arr = arr.astype(np.float32, copy=False)
    if not np.isfinite(arr).all():
        raise EmbeddingError("Embedding contains NaN or inf")
    if n and not np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=NORM_TOLERANCE):
        raise EmbeddingError("Embedding is not L2-normalized")
    return arr


class SentenceTransformerEmbedder:
    def __init__(self, name, query_prompt_name=None, device="auto", batch_size=32, local_only=False):
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"Unknown device: {device}")
        self.name = name
        self.query_prompt_name = query_prompt_name
        self.batch_size = batch_size
        self._device = device
        self._local_only = local_only    # True: never touch the network (only files already in the HF cache)
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            device = "cuda" if self._device in ("auto", "cuda") and torch.cuda.is_available() else "cpu"
            if self._device == "cuda" and device == "cpu":
                raise RuntimeError("device='cuda' requested but CUDA is not available")
            self._model = SentenceTransformer(self.name, device=device, local_files_only=self._local_only)
        return self._model

    @property
    def dim(self) -> int:
        model = self._load()
        getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        return int(getter())

    @property
    def max_tokens(self) -> int:
        return int(self._load().max_seq_length)

    def count_tokens(self, text: str) -> int:
        """Token count with the model's own tokenizer (special tokens included, no truncation)."""
        return len(self._load().tokenizer(text, truncation=False, verbose=False)["input_ids"])

    def embed(self, texts: list, is_query: bool = False) -> np.ndarray:
        model = self._load()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        kwargs = {"prompt_name": self.query_prompt_name} if is_query and self.query_prompt_name else {}
        vectors = model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False, **kwargs)
        return check_vectors(vectors, len(texts), self.dim)


def get_embedder(key, device="auto", batch_size=32, local_only=False) -> SentenceTransformerEmbedder:
    if key not in MODELS:
        raise ValueError(f"Unknown embedder '{key}'; choose one of {sorted(MODELS)}")
    name, prompt = MODELS[key]
    return SentenceTransformerEmbedder(name, query_prompt_name=prompt, device=device, batch_size=batch_size,
                                      local_only=local_only)


class HashEmbedder:
    """Deterministic, dependency-free embedder for OFFLINE dummy runs and tests (bag of hashed words, L2-normalized).
    It has no semantic quality; never use it for a real index."""
    name = "hash-dummy"
    dim = 64
    max_tokens = 256

    def count_tokens(self, text: str) -> int:
        return len(text.split()) + 2

    def embed(self, texts: list, is_query: bool = False) -> np.ndarray:
        import zlib
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, zlib.crc32(w.encode()) % self.dim] += 1.0
            out[i, 0] += 1e-3
            out[i] /= np.linalg.norm(out[i])
        return check_vectors(out, len(texts), self.dim)
