"""Answer-first Ask area: the local LLM (mocked) writes the answer, compact "used" passages, identical passages collapse,
duplicate-content files are flagged and re-embedding never appends duplicate vectors. Synthetic text only."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi.testclient import TestClient  # noqa: E402

from meeting_rag.llm import summarize  # noqa: E402
from visual_lab import server as lab_server  # noqa: E402

TEXT = "Maria will send the budget report on Friday. John reviews the plan."


class Emb:
    max_tokens = 256

    def count_tokens(self, text):
        return len(text.split())

    def embed(self, texts, is_query=False):
        out = []
        for t in texts:
            v = np.zeros(8, dtype=np.float32)
            for w in t.lower().split():
                v[int(hashlib.sha1(w.encode()).hexdigest(), 16) % 8] += 1
            out.append(v / (np.linalg.norm(v) or 1))
        return np.vstack(out)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(lab_server, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(lab_server, "_get_embedder", lambda: Emb())
    return TestClient(lab_server.create_app(), base_url="http://127.0.0.1:8030", headers={"X-Lab": "1"}), tmp_path


def seed(client, tmp, name="a.wav", text=TEXT):
    fid = client.post(f"/api/upload?name={name}", content=b"RIFFfake").json()["file_id"]
    d = tmp / "files" / fid
    st = lab_server._state(d)
    st.update(segments=[{"start_ms": 0, "end_ms": 5000, "text": text}], text=text)
    lab_server._save(d, st)
    assert client.post("/api/chunk", json={"file_id": fid}).status_code == 200
    assert client.post("/api/embed", json={"file_id": fid}).status_code == 200
    return fid


def hits(client):
    return client.post("/api/ask", json={"question": "budget report", "top_k": 5, "mode": "hybrid"}).json()


def test_answer_returns_answer_about_used_and_grounding_from_a_mocked_llm(lab, monkeypatch):
    client, tmp = lab
    seed(client, tmp)
    monkeypatch.setattr(summarize.LocalLLM, "__call__", lambda self, s, u: (
        "ANSWER: Maria sends the budget report on Friday.\nABOUT: It seems this recording is generally about a budget report."))
    ids = [h["chunk_id"] for h in hits(client)["hits"]]
    out = client.post("/api/answer", json={"question": "Who sends it?", "chunk_ids": ids, "verdict": "EVIDENCE_FOUND"}).json()
    assert out["by"] == "llm" and out["answer"] == "Maria sends the budget report on Friday."
    assert out["about"].startswith("It seems this recording is generally about")
    assert out["evidence"] == "found" and out["grounding"]["grounded"] is True and out["message"] is None
    assert [u["chunk_id"] for u in out["used"]] == ids and all(len(u["short"]) == 8 for u in out["used"])


def test_weak_evidence_is_flagged_in_the_prompt_and_insufficient_evidence_never_calls_the_llm(lab, monkeypatch):
    client, tmp = lab
    seed(client, tmp)
    ids = [h["chunk_id"] for h in hits(client)["hits"]]
    seen = {}
    monkeypatch.setattr(summarize.LocalLLM, "__call__", lambda self, s, u: seen.setdefault("s", s) and "ANSWER: Maybe.\nABOUT: A budget.")
    weak = client.post("/api/answer", json={"question": "x?", "chunk_ids": ids, "verdict": "PARTIAL_EVIDENCE"}).json()
    assert weak["evidence"] == "weak" and "evidence is weak" in seen["s"]

    def boom(self, s, u):
        raise AssertionError("the model must not be called without evidence")
    monkeypatch.setattr(summarize.LocalLLM, "__call__", boom)
    none = client.post("/api/answer", json={"question": "x?", "chunk_ids": ids, "verdict": "INSUFFICIENT_EVIDENCE"}).json()
    assert none["evidence"] == "insufficient" and "not enough evidence" in none["answer"] and none["by"] == "none"
    assert none["used"]


def test_answer_without_a_local_llm_gives_a_clear_message_and_the_compact_sources(lab, monkeypatch):
    client, tmp = lab
    seed(client, tmp)

    def down(self, s, u):
        raise summarize.SummaryError("down")
    monkeypatch.setattr(summarize.LocalLLM, "__call__", down)
    ids = [h["chunk_id"] for h in hits(client)["hits"]]
    out = client.post("/api/answer", json={"question": "Who reviews the plan?", "chunk_ids": ids}).json()
    assert out["by"] == "extract" and "not available" in out["message"] and out["used"] and out["about"] == ""


def test_identical_passages_from_two_copies_of_a_video_collapse_into_one_hit(lab):
    client, tmp = lab
    a = seed(client, tmp, "a.wav")
    b = seed(client, tmp, "b.wav")                         # same video added twice
    r = hits(client)
    assert len({h["text"] for h in r["hits"]}) == len(r["hits"])
    assert r["hits"][0]["copies"] == 2
    for col in r["columns"].values():
        assert len({c["preview"] for c in col}) == len(col)
    both = [c["chunk_id"] for f in (a, b) for c in lab_server._state(tmp / "files" / f)["chunks"]]
    used = client.post("/api/answer", json={"question": "x", "chunk_ids": both}).json()["used"]
    assert len(both) == 2 and len(used) == 1                 # the model reads the identical passage once
    assert a != b


def test_library_flags_a_file_whose_text_repeats_an_earlier_one(lab):
    client, tmp = lab
    a = seed(client, tmp, "first.wav")
    b = seed(client, tmp, "second.wav")
    c = seed(client, tmp, "other.wav", text="The garden needs soil for the tomatoes.")
    files = {f["file_id"]: f for f in client.get("/api/library").json()["files"]}
    assert files[a]["duplicate_of"] is None and files[c]["duplicate_of"] is None
    assert files[b]["duplicate_of"] == {"file_id": a, "name": "first.wav"}


def test_embedding_the_same_file_again_replaces_its_vectors_instead_of_adding(lab):
    client, tmp = lab
    fid = seed(client, tmp)
    before = client.get("/api/db_peek").json()["counts"]
    for _ in range(2):
        assert client.post("/api/embed", json={"file_id": fid}).status_code == 200
    assert client.get("/api/db_peek").json()["counts"] == before
    assert client.get("/api/library").json()["orphan_vectors"] == 0


def test_page_is_answer_first_with_compact_chips_and_a_collapsed_how_it_was_found(lab):
    html = lab[0].get("/").text
    for needle in ('id="answertext"', 'id="aboutline"', 'id="gline"', 'id="bchips"', "Based on:", 'id="chipopen"'):
        assert needle in html, needle
    assert '<details class="howfound" id="howfound">' in html and "Show how it was found" in html     # closed: no `open`
    assert html.index('id="answertext"') < html.index('id="bchips"') < html.index('id="howfound"') < html.index('id="how3"')
    assert html.index('id="howfound"') < html.index('id="answers"')                 # cards live inside the collapsed section
    assert "same passage found in" in html and "; remove one" in html and "const sid=" in html
