"""Pinecone adapter against an in-memory fake client: no network, no key."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.rag.pinecone_index import PineconeIndex, PineconeRefused  # noqa: E402

DIM = 4


class FakeIndex:
    def __init__(self):
        self.ns = {}
        self.calls = []

    def upsert(self, vectors, namespace):
        self.calls.append(("upsert", len(vectors)))
        store = self.ns.setdefault(namespace, {})
        for v in vectors:
            store[v["id"]] = v

    def query(self, vector, top_k, namespace, filter=None, include_metadata=True):
        self.calls.append(("query", filter))
        q = np.array(vector)
        rows = []
        for v in self.ns.get(namespace, {}).values():
            if filter and v["metadata"]["recording_id"] not in filter["recording_id"]["$in"]:
                continue
            rows.append({"id": v["id"], "score": float(np.dot(q, v["values"])), "metadata": v["metadata"]})
        rows.sort(key=lambda r: -r["score"])
        return {"matches": rows[:top_k]}

    def fetch(self, ids, namespace):
        store = self.ns.get(namespace, {})
        return {"vectors": {i: store[i] for i in ids if i in store}}

    def delete(self, ids, namespace):
        for i in ids:
            self.ns.get(namespace, {}).pop(i, None)

    def describe_index_stats(self):
        return {"namespaces": {n: {"vector_count": len(s)} for n, s in self.ns.items()}}

    def list(self, namespace):
        yield sorted(self.ns.get(namespace, {}))


class FakeClient:
    def __init__(self):
        self.idx = FakeIndex()

    def Index(self, name):  # noqa: N802 - mirrors the SDK
        return self.idx


def vec(*x):
    v = np.array(x, dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def pc(tmp_path):
    return PineconeIndex(synthetic=True, client=FakeClient(), meta_dir=tmp_path, dimension=DIM, namespace="test-ns")


def test_refuses_real_data_without_approval(monkeypatch, tmp_path):
    monkeypatch.delenv("PINECONE_REAL_DATA_APPROVED", raising=False)
    with pytest.raises(PineconeRefused):
        PineconeIndex(client=FakeClient(), meta_dir=tmp_path)
    monkeypatch.setenv("PINECONE_REAL_DATA_APPROVED", "1")
    PineconeIndex(client=FakeClient(), meta_dir=tmp_path)


def test_missing_key_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    with pytest.raises(PineconeRefused, match="PINECONE_API_KEY"):
        PineconeIndex(synthetic=True, meta_dir=tmp_path)


def test_upsert_sends_only_vector_and_recording_id(pc):
    pc.upsert(["a"], np.array([vec(1, 0, 0, 0)]), [{"recording_id": "R1", "text": "SECRET WORDS"}])
    sent = pc.index.ns["test-ns"]["a"]
    assert sent["metadata"] == {"recording_id": "R1"}
    assert "SECRET" not in str(sent)


def test_wrong_dimension_fails_before_sending(pc):
    with pytest.raises(ValueError):
        pc.upsert(["a"], np.zeros((1, DIM + 1), dtype=np.float32), [{}])
    assert pc.index.calls == []


def test_query_orders_by_score_and_filters_inside_the_search(pc):
    pc.upsert(["a", "b", "c"], np.array([vec(1, 0, 0, 0), vec(1, 1, 0, 0), vec(0, 0, 1, 0)]),
              [{"recording_id": "R1"}, {"recording_id": "R2"}, {"recording_id": "R1"}])
    hits = pc.query(vec(1, 0, 0, 0), 3)
    assert [h.id for h in hits] == ["a", "b", "c"]
    only = pc.query(vec(1, 0, 0, 0), 3, allow={"recording_id": ["R2"]})
    assert [h.id for h in only] == ["b"] and pc.index.calls[-1][1] == {"recording_id": {"$in": ["R2"]}}
    assert pc.query(vec(1, 0, 0, 0), 3, allow={"recording_id": []}) == []        # empty allow list = nothing visible


def test_delete_count_ids_and_meta(pc):
    pc.upsert(["a", "b"], np.array([vec(1, 0, 0, 0), vec(0, 1, 0, 0)]), [{"recording_id": "R"}] * 2)
    assert pc.count() == 2 and pc.ids() == ["a", "b"]
    assert pc.delete(["a", "zzz"]) == 1 and pc.ids() == ["b"]
    assert pc.get_meta("fp") is None
    pc.set_meta("fp", {"model": "x"})
    assert pc.get_meta("fp") == {"model": "x"}


def test_upsert_is_batched(pc):
    n = 250
    pc.upsert([str(i) for i in range(n)], np.tile(vec(1, 0, 0, 0), (n, 1)), [{"recording_id": "R"}] * n)
    assert [c[1] for c in pc.index.calls if c[0] == "upsert"] == [100, 100, 50]
