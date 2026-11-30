"""Local vector index (RAG plan R1; PDF p.6-7): SQLite file + numpy brute-force cosine behind `VectorIndex`.

Holds only ids, float32 vectors and small metadata, never text. Vectors are L2-normalized, so the dot product is the
cosine. The access filter (`allow`) is applied BEFORE ranking. Writes are transactions; the dimension is checked
before anything is touched.
"""
import json
import sqlite3
import threading
from pathlib import Path

import numpy as np

from ..core.interfaces import Hit

SCHEMA = """
CREATE TABLE IF NOT EXISTS vectors (id TEXT PRIMARY KEY, vec BLOB NOT NULL, metadata TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
DIM_KEY = "_dim"
VERSION_KEY = "_version"    # bumped by every write: lets another process notice that its cached matrix is stale


class LocalVectorIndex:
    def __init__(self, path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: a web server calls the index from worker threads; the RLock serializes every use.
        self.conn = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False, timeout=30)
        self._lock = threading.RLock()
        self.conn.execute("PRAGMA journal_mode=WAL")          # readers (API) never block on an indexer write
        self.conn.executescript(SCHEMA)
        self._cache = None        # (version, ids array, matrix, metadata list); reloaded when the stored version moves

    def close(self):
        self.conn.close()

    # ---- helpers ---------------------------------------------------------------------------------
    def _dim(self):
        return self.get_meta(DIM_KEY)

    def _check_dim(self, width):
        dim = self._dim()
        if dim is not None and width != dim:
            raise ValueError(f"Vector dimension {width} does not match the index dimension {dim}")

    def _write(self, work):
        """Run `work(conn)` in one transaction and drop the search cache."""
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                result = work(self.conn)
                version = self._version() + 1
                self.conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)",
                                  (VERSION_KEY, json.dumps(version)))
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            finally:
                self._cache = None
            return result

    def _version(self) -> int:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (VERSION_KEY,)).fetchone()
        return json.loads(row[0]) if row else 0

    def _load(self):
        version = self._version()
        if self._cache is None or self._cache[0] != version:      # also catches writes made by another process
            rows = self.conn.execute("SELECT id, vec, metadata FROM vectors ORDER BY id").fetchall()
            dim = self._dim()
            matrix = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), dim or 0)
            self._cache = (version, np.array([r[0] for r in rows], dtype=str), matrix, [json.loads(r[2]) for r in rows])
        return self._cache[1:]

    # ---- VectorIndex -----------------------------------------------------------------------------
    def upsert(self, ids: list, vectors: np.ndarray, metadata: list) -> None:
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or not (len(ids) == len(vectors) == len(metadata)):
            raise ValueError("ids, vectors and metadata must have the same length and vectors must be 2-D")
        if len(ids) == 0:
            return
        self._check_dim(vectors.shape[1])
        if not np.isfinite(vectors).all():
            raise ValueError("Vectors contain NaN or inf")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)

        def work(c):
            for id_, vec, meta in zip(ids, vectors, metadata):
                c.execute("INSERT INTO vectors (id, vec, metadata) VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET "
                          "vec=excluded.vec, metadata=excluded.metadata",
                          (id_, vec.tobytes(), json.dumps(meta, sort_keys=True)))
            c.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)",
                      (DIM_KEY, json.dumps(int(vectors.shape[1]))))
        self._write(work)

    def query(self, vector: np.ndarray, top_k: int, allow: dict | None = None) -> list:
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        with self._lock:
            self._check_dim(vector.shape[0])
            ids, matrix, metadata = self._load()
        if top_k < 1 or len(ids) == 0:
            return []
        rows = np.arange(len(ids))
        if allow is not None:
            wanted = {k: set(v) for k, v in allow.items()}
            keep = [i for i in rows if all(metadata[i].get(k) in v for k, v in wanted.items())]
            rows = np.array(keep, dtype=int)
        if len(rows) == 0:
            return []
        scores = matrix[rows] @ vector
        order = np.lexsort((ids[rows], -scores))[:top_k]       # score desc, id asc on ties
        return [Hit(id=str(ids[rows[i]]), score=float(scores[i]), metadata=metadata[rows[i]]) for i in order]

    def delete(self, ids: list) -> int:
        def work(c):
            removed = sum(c.execute("DELETE FROM vectors WHERE id=?", (i,)).rowcount for i in set(ids))
            if not c.execute("SELECT 1 FROM vectors LIMIT 1").fetchone():
                c.execute("DELETE FROM meta WHERE key=?", (DIM_KEY,))     # an empty index may change dimension
            return removed
        return self._write(work)

    def count(self) -> int:
        with self._lock:
            return self.conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]

    def ids(self) -> list:
        """All stored ids (needed to reconcile the index with the manifest)."""
        with self._lock:
            return [r[0] for r in self.conn.execute("SELECT id FROM vectors ORDER BY id")]

    def vectors_for(self, ids) -> tuple:
        """Read access for video routing (LOCAL index only, not part of the VectorIndex protocol): (found ids, matrix)
        for the requested ids that are stored, in the order requested; unknown ids are skipped."""
        with self._lock:
            all_ids, matrix, _ = self._load()
        pos = {str(i): n for n, i in enumerate(all_ids)}
        found = [i for i in dict.fromkeys(ids) if i in pos]
        return found, matrix[[pos[i] for i in found]] if found else matrix[:0]

    def fingerprint(self) -> str:
        """Changes with every write (the stored version counter) and with the vector count."""
        with self._lock:
            return f"{self._version()}:{self.count()}"

    def get_meta(self, key: str):
        with self._lock:
            row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_meta(self, key: str, value) -> None:
        self._write(lambda c: c.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)",
                                        (key, json.dumps(value))))
