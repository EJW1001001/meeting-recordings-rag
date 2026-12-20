"""POST /transcripts: stores text, embeds it, and it becomes searchable. Fake embedder, synthetic text."""
from fastapi.testclient import TestClient

from meeting_rag.api import create_app
from meeting_rag.rag.embedding import HashEmbedder
from meeting_rag.rag.vector_index import LocalVectorIndex
from meeting_rag.storage.manifest import Manifest

AUTH = {"Authorization": "Bearer k"}
TEXT = "The pelican budget was approved for the warehouse project next quarter."


def client(tmp_path, monkeypatch, key="k"):
    monkeypatch.delenv("MEETING_API_KEY", raising=False)
    monkeypatch.setenv("MEETING_ALLOW_SYNCED_DIR", "1")
    index = LocalVectorIndex(tmp_path / "v.sqlite")
    return TestClient(create_app(Manifest(tmp_path / "m.sqlite"), embedder=HashEmbedder(), index=index, api_key=key))


def test_upload_then_search(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    body = {"title": "t", "text": TEXT}
    first = c.post("/transcripts", json=body, headers=AUTH).json()
    assert first["created"] is True and first["vectors"] == first["chunks"] == 1
    again = c.post("/transcripts", json=body, headers=AUTH).json()
    assert again["created"] is False and again["vectors"] == 1
    found = c.post("/search", json={"question": "pelican budget warehouse"}, headers=AUTH).json()
    assert found["evidence"][0]["recording_id"] == first["recording_id"]


def test_upload_needs_a_key_and_a_size_limit(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    assert c.post("/transcripts", json={"title": "t", "text": TEXT}).status_code == 401
    assert c.post("/transcripts", json={"title": "t", "text": "x" * 300_000}, headers=AUTH).status_code == 413
    assert c.post("/search", json={"question": "x" * 5000}, headers=AUTH).status_code == 413
    (tmp_path / "open").mkdir()
    assert client(tmp_path / "open", monkeypatch, key=None).post("/transcripts", json={"title": "t", "text": TEXT}).status_code == 403
