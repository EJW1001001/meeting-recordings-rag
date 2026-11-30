"""Visual lab: library (several files stay stored), compare view and the dense/keyword/hybrid question. A tiny topic
embedder replaces MiniLM: each known word has its own dimension, so which texts are close is fully controlled."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi.testclient import TestClient  # noqa: E402

from visual_lab import server as lab_server  # noqa: E402

VOCAB = ["budget", "report", "friday", "garden", "tomatoes", "soil", "plan", "review", "server", "outage", "database"]


class TopicEmbedder:
    max_tokens = 256

    def count_tokens(self, text):
        return len(text.split())

    def embed(self, texts, is_query=False):
        out = []
        for t in texts:
            v = np.full(len(VOCAB), 0.01, dtype=np.float32)
            for w in t.lower().replace(".", " ").split():
                if w in VOCAB:
                    v[VOCAB.index(w)] += 1
            out.append(v / np.linalg.norm(v))
        return np.vstack(out)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(lab_server, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(lab_server, "_get_embedder", lambda: TopicEmbedder())
    return TestClient(lab_server.create_app(), base_url="http://127.0.0.1:8030", headers={"X-Lab": "1"}), tmp_path


def add_file(client, tmp, name, texts, embed=True):
    """Upload a file and give it one chunk per text (written straight into its state, then embedded)."""
    fid = client.post(f"/api/upload?name={name}", content=b"RIFFfake").json()["file_id"]
    d = tmp / "files" / fid
    chunks = [{"chunk_id": f"{fid}-{i}", "chunk_no": i, "body": t, "start_ms": i * 1000, "end_ms": i * 1000 + 900,
               "tokens": len(t.split())} for i, t in enumerate(texts)]
    lab_server._update(d, chunks=chunks, segments=[{"start_ms": 0, "end_ms": 900, "text": texts[0]}], text=" ".join(texts),
                       duration_s=12.5)
    if embed:
        assert client.post("/api/embed", json={"file_id": fid}).status_code == 200
    return fid


BUDGET = ["The budget report is due friday.", "John will review the plan."]
GARDEN = ["The garden needs soil for the tomatoes.", "Plant tomatoes in the garden."]
OUTAGE = ["The server outage hit the database.", "Review the database outage plan."]


def counts(client):
    return client.get("/api/db_peek").json()["counts"]


def test_library_lists_every_file_and_survives_relisting(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET)
    b = add_file(client, tmp, "b.wav", GARDEN)
    c = add_file(client, tmp, "c.wav", OUTAGE, embed=False)
    first = client.get("/api/library").json()
    assert [f["file_id"] for f in first["files"]] == [a, b, c]
    fa, _, fc = first["files"]
    assert fa["name"] == "a.wav" and fa["chunks"] == 2 and fa["vectors"] == 2 and fa["duration_s"] == 12.5
    assert fa["steps"] == {"transcribed": True, "chunked": True, "embedded": True}
    assert fc["steps"]["embedded"] is False and fc["vectors"] == 0
    assert first["orphan_vectors"] == 0
    assert client.get("/api/library").json() == first                        # listing twice changes nothing


def test_adding_a_second_file_keeps_the_first_files_chunks_and_vectors(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET)
    assert counts(client) == {"chunks": 2, "vectors": 2}
    b = add_file(client, tmp, "b.wav", GARDEN)
    assert counts(client) == {"chunks": 4, "vectors": 4}
    by_id = {f["file_id"]: f for f in client.get("/api/library").json()["files"]}
    assert by_id[a]["vectors"] == 2 and by_id[b]["vectors"] == 2
    points = client.get("/api/map").json()["points"]
    assert {p["file_id"] for p in points} == {a, b}


def test_remove_deletes_only_that_files_rows_vectors_and_folder(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET)
    b = add_file(client, tmp, "b.wav", GARDEN)
    assert client.post("/api/remove", json={"file_id": a}).json() == {"ok": True}
    assert not (tmp / "files" / a).exists() and (tmp / "files" / b).is_dir()
    assert counts(client) == {"chunks": 2, "vectors": 2}
    assert [f["file_id"] for f in client.get("/api/library").json()["files"]] == [b]
    assert {p["file_id"] for p in client.get("/api/map").json()["points"]} == {b}
    assert client.post("/api/remove", json={"file_id": a}).status_code == 404            # already gone


def test_remove_also_cleans_orphan_vectors_of_that_file(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET)
    idx = lab_server._index()
    idx.upsert(["ghost"], TopicEmbedder().embed(["budget"]), [{"recording_id": a, "transcript_id": a}])
    idx.close()
    assert client.get("/api/library").json()["orphan_vectors"] == 1
    client.post("/api/remove", json={"file_id": a})
    assert counts(client)["vectors"] == 0


def test_file_detail_and_media_serve_a_stored_file(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET)
    d = client.get(f"/api/file/{a}").json()
    assert d["name"] == "a.wav" and len(d["chunks"]) == 2 and len(d["vectors"]) == 2
    assert client.get(f"/api/media/{a}").content == b"RIFFfake"
    assert client.get("/api/file/ffffffffffff").status_code == 404
    assert client.get("/api/media/..%2F..").status_code == 404


def test_compare_finds_a_shared_topic_pair_across_files(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET + ["Server outage database."])
    b = add_file(client, tmp, "b.wav", ["The budget report is due friday.", "Tomatoes grow in soil."])
    out = client.post("/api/compare", json={"file_ids": [a, b]}).json()
    assert out["verdict"] == "SHARED_TOPICS" and out["pairs"]
    top = out["pairs"][0]
    assert {top["a"]["file_id"], top["b"]["file_id"]} == {a, b} and top["similarity"] > 0.99
    assert top["a"]["chunk_no"] == 0 and top["b"]["chunk_no"] == 0
    assert all(p["a"]["file_id"] != p["b"]["file_id"] for p in out["pairs"])
    assert {"budget", "report", "friday"} <= {k["term"] for k in out["keywords"]}
    assert "the" not in {k["term"] for k in out["keywords"]}
    [ov] = out["overlap"]
    assert ov["files"] == [a, b] and 0 < ov["score"] <= 1 and ov["linked_a"] >= 1 and ov["linked_b"] >= 1
    assert {c["file_id"] for c in out["files"]} == {a, b} and {p["file_id"] for p in out["points"]} == {a, b}


def test_compare_says_no_overlap_for_unrelated_files_and_invents_no_links(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET)
    b = add_file(client, tmp, "b.wav", GARDEN)
    out = client.post("/api/compare", json={"file_ids": [a, b]}).json()
    assert out["verdict"] == "NO_CLEAR_OVERLAP" and out["pairs"] == [] and out["keywords"] == []
    assert out["overlap"][0]["score"] == 0.0 and "No clear overlap" in out["message"]
    assert out["threshold"] == lab_server.LINK_THRESHOLD and out["provisional"] is True


def test_compare_input_checks(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET)
    b = add_file(client, tmp, "b.wav", GARDEN)
    c = add_file(client, tmp, "c.wav", OUTAGE, embed=False)
    assert client.post("/api/compare", json={"file_ids": [a, "ffffffffffff"]}).status_code == 404
    assert client.post("/api/compare", json={"file_ids": [a, a]}).status_code == 422
    assert client.post("/api/compare", json={"file_ids": [a]}).status_code == 422
    assert client.post("/api/compare", json={"file_ids": [a, c]}).status_code == 409        # c is not embedded
    assert client.post("/api/compare", json={"file_ids": [a, b]}).status_code == 200


def test_compare_ask_remove_and_upload_need_our_header_and_origin(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET)
    b = add_file(client, tmp, "b.wav", GARDEN)
    plain = TestClient(lab_server.create_app(), base_url="http://127.0.0.1:8030")
    calls = [("/api/compare", {"file_ids": [a, b]}), ("/api/ask", {"question": "budget"}), ("/api/remove", {"file_id": a})]
    for path, body in calls:
        assert plain.post(path, json=body).status_code == 403
        assert client.post(path, json=body, headers={"Origin": "https://evil.example"}).status_code == 403
    assert counts(client) == {"chunks": 4, "vectors": 4}                                   # nothing was removed
    assert client.post("/api/remove", json={"file_id": a}, headers={"Origin": "http://127.0.0.1:8030"}).status_code == 200


def test_ask_with_file_ids_only_returns_hits_from_those_files(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET)
    b = add_file(client, tmp, "b.wav", ["The budget report moved to friday.", "Garden soil."])
    both = client.post("/api/ask", json={"question": "budget report friday", "top_k": 4}).json()
    assert {h["file_id"] for h in both["hits"]} == {a, b}
    for mode in ("dense", "keyword", "hybrid"):
        out = client.post("/api/ask", json={"question": "budget report friday", "top_k": 4, "mode": mode, "file_ids": [b]}).json()
        assert out["hits"] and {h["file_id"] for h in out["hits"]} == {b}
        for col in out["columns"].values():
            assert {x["file_id"] for x in col} <= {b}
    assert client.post("/api/ask", json={"question": "budget", "file_ids": [a, "ffffffffffff"]}).status_code == 404


def test_default_ask_is_still_dense_only(lab):
    client, tmp = lab
    add_file(client, tmp, "a.wav", BUDGET)
    out = client.post("/api/ask", json={"question": "budget report", "top_k": 2}).json()
    assert out["mode"] == "dense" and [h["rank"] for h in out["hits"]] == [1, 2]
    assert out["hits"][0]["score"] == out["hits"][0]["dense_score"] == out["top_dense_score"]
    assert out["verdict"] == "EVIDENCE_FOUND"


def test_hybrid_returns_dense_bm25_and_fused_ranks(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", ["The budget report is due friday.", "Review the plan with John Smith.", "Garden soil."])
    # "smith" is outside the embedder's vocabulary: only the keyword side can find it
    out = client.post("/api/ask", json={"question": "smith", "top_k": 3, "mode": "hybrid"}).json()
    top = out["hits"][0]
    assert top["file_id"] == a and top["chunk_no"] == 1 and top["bm25_rank"] == 1 and top["bm25_score"] > 0
    assert top["rrf_score"] == pytest.approx(1 / (lab_server.RRF_K + top["bm25_rank"]) + 1 / (lab_server.RRF_K + top["dense_rank"]), abs=1e-4)
    assert set(out["columns"]) == {"dense", "keyword", "hybrid"}
    assert [x["chunk_id"] for x in out["columns"]["keyword"]] == [top["chunk_id"]]       # only one chunk contains "smith"
    assert len(out["columns"]["dense"]) == 3 and out["columns"]["hybrid"][0]["chunk_id"] == top["chunk_id"]
    kw = client.post("/api/ask", json={"question": "smith", "top_k": 3, "mode": "keyword"}).json()
    assert [h["chunk_no"] for h in kw["hits"]] == [1]
    none = client.post("/api/ask", json={"question": "zzzz", "top_k": 3, "mode": "keyword"}).json()
    assert none["hits"] == [] and none["verdict"] == "INSUFFICIENT_EVIDENCE"


def test_hybrid_fuses_a_chunk_found_by_both_lists_above_the_rest(lab):
    client, tmp = lab
    add_file(client, tmp, "a.wav", ["Budget report friday.", "Budget plan.", "Garden soil tomatoes."])
    out = client.post("/api/ask", json={"question": "budget report friday", "top_k": 3, "mode": "hybrid"}).json()
    first = out["hits"][0]
    assert first["dense_rank"] == 1 and first["bm25_rank"] == 1
    assert [h["rrf_score"] for h in out["hits"]] == sorted((h["rrf_score"] for h in out["hits"]), reverse=True)


def test_an_unknown_mode_is_refused(lab):
    client, tmp = lab
    add_file(client, tmp, "a.wav", BUDGET)
    assert client.post("/api/ask", json={"question": "x", "mode": "magic"}).status_code == 422


# ---------- 3-D memory map
def _reference_2d(texts_by_id):
    """The old 2-D picture, recomputed independently: PCA on the stored vectors, two components, largest entry positive."""
    ids = sorted(texts_by_id)
    m = TopicEmbedder().embed([texts_by_id[i] for i in ids]).astype(np.float32)
    _, _, vt = np.linalg.svd(m - m.mean(axis=0), full_matrices=False)
    basis = np.zeros((2, m.shape[1]), dtype=np.float32)
    basis[:min(2, len(vt))] = vt[:2]
    for i in range(2):
        if basis[i][np.argmax(np.abs(basis[i]))] < 0:
            basis[i] = -basis[i]
    return {i: p for i, p in zip(ids, (m - m.mean(axis=0)) @ basis.T)}


def test_map_points_carry_x_y_z_and_variance_and_xy_is_the_old_2d_picture(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET)
    b = add_file(client, tmp, "b.wav", GARDEN)
    out = client.get("/api/map").json()
    assert len(out["variance"]) == 3 and all(0 <= v <= 1 for v in out["variance"]) and sum(out["variance"]) <= 1 + 1e-6
    assert out["variance"][0] >= out["variance"][1] >= out["variance"][2]
    ref = _reference_2d({f"{f}-{i}": t for f, texts in ((a, BUDGET), (b, GARDEN)) for i, t in enumerate(texts)})
    assert len(out["points"]) == 4
    for p in out["points"]:
        assert isinstance(p["z"], float)
        assert abs(p["x"] - float(ref[p["id"]][0])) < 2e-4 and abs(p["y"] - float(ref[p["id"]][1])) < 2e-4


@pytest.mark.parametrize("texts", [BUDGET[:1], BUDGET, BUDGET + GARDEN[:1]])
def test_map_works_with_one_two_or_three_stored_vectors(lab, texts):
    client, tmp = lab
    add_file(client, tmp, "a.wav", texts)
    out = client.get("/api/map").json()
    assert len(out["points"]) == len(texts)
    assert all({"x", "y", "z"} <= set(p) and all(np.isfinite(p[k]) for k in "xyz") for p in out["points"])
    assert len(out["variance"]) == 3 and sum(out["variance"]) <= 1 + 1e-6
    if len(texts) == 1:
        assert out["variance"] == [0.0, 0.0, 0.0] and out["points"][0]["z"] == 0
    if len(texts) == 2:
        assert out["variance"][2] == 0 and all(p["z"] == 0 for p in out["points"])    # padded: two points span one axis


def test_ask_returns_query_xyz_where_the_identical_stored_text_lands(lab):
    client, tmp = lab
    add_file(client, tmp, "a.wav", BUDGET)
    add_file(client, tmp, "b.wav", GARDEN)
    pts = {p["id"]: p for p in client.get("/api/map").json()["points"]}
    out = client.post("/api/ask", json={"question": GARDEN[0], "top_k": 1}).json()
    hit = pts[out["hits"][0]["chunk_id"]]
    assert len(out["query_xyz"]) == 3 and out["query_xy"] == out["query_xyz"][:2]
    assert np.allclose(out["query_xyz"], [hit["x"], hit["y"], hit["z"]], atol=2e-4)


def test_compare_points_carry_z_and_variance(lab):
    client, tmp = lab
    a = add_file(client, tmp, "a.wav", BUDGET)
    b = add_file(client, tmp, "b.wav", GARDEN)
    out = client.post("/api/compare", json={"file_ids": [a, b]}).json()
    assert all("z" in p for p in out["points"]) and len(out["variance"]) == 3
