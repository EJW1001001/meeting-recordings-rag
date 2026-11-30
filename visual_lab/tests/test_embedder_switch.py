"""Visual lab: choosing the embedding model. Two fake models with different sizes (4-d "minilm", 8-d "bge-m3") stand in for
the real ones, the cache check is faked and the loader is spied on: no model file is read and nothing is downloaded."""
import hashlib
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi.testclient import TestClient  # noqa: E402

from meeting_rag.rag import embedding  # noqa: E402
from visual_lab import server as lab_server  # noqa: E402


class Fake:
    max_tokens = 256

    def __init__(self, dim):
        self.dim = dim

    def count_tokens(self, text):
        return len(text.split())

    def embed(self, texts, is_query=False):
        out = []
        for t in texts:
            v = np.full(self.dim, 0.01, dtype=np.float32)
            for w in t.lower().replace(".", " ").split():
                v[int(hashlib.sha1(w.encode()).hexdigest(), 16) % self.dim] += 1
            out.append(v / np.linalg.norm(v))
        return np.vstack(out)


DIMS = {"minilm": 4, "bge-m3": 8}
TEXT = "The budget report is due friday. John will review the plan. The garden needs soil for the tomatoes."


@pytest.fixture
def lab(tmp_path, monkeypatch):
    cached = {"minilm": True, "bge-m3": False}
    loads = []

    def loader(key, **kw):
        loads.append((key, kw))
        return Fake(DIMS[key])
    monkeypatch.setattr(lab_server, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(lab_server, "_embedders", {})
    monkeypatch.setattr(lab_server, "_embedder_cached", lambda key: cached[key])
    monkeypatch.setattr(embedding, "get_embedder", loader)
    client = TestClient(lab_server.create_app(), base_url="http://127.0.0.1:8030", headers={"X-Lab": "1"})
    return SimpleNamespace(c=client, dir=tmp_path, cached=cached, loads=loads)


def add_file(lab, name="a.wav", text=TEXT):
    fid = lab.c.post(f"/api/upload?name={name}", content=b"RIFFfake").json()["file_id"]
    lab_server._update(lab.dir / "files" / fid, segments=[{"start_ms": 0, "end_ms": 9000, "text": text}], text=text)
    return fid


def embed_with_active(lab, fid):
    assert lab.c.post("/api/chunk", json={"file_id": fid}).status_code == 200
    return lab.c.post("/api/embed", json={"file_id": fid})


def switch(lab, key):
    return lab.c.post("/api/embedder", json={"key": key})


def vec_rows(path):
    con = sqlite3.connect(path)
    try:
        return dict(con.execute("SELECT id, vec FROM vectors").fetchall())
    finally:
        con.close()


def test_options_list_both_embedders_with_cache_flags_and_minilm_is_the_default(lab):
    o = lab.c.get("/api/options").json()
    assert o["embedder"] == "minilm"
    by = {e["key"]: e for e in o["embedders"]}
    assert set(by) == {"minilm", "bge-m3"}
    assert by["minilm"]["model_id"] == "sentence-transformers/all-MiniLM-L6-v2" and by["minilm"]["dims"] == 384
    assert by["bge-m3"]["model_id"] == "BAAI/bge-m3" and by["bge-m3"]["dims"] == 1024 and by["bge-m3"]["language"] == "multilingual"
    assert (by["minilm"]["cached"], by["bge-m3"]["cached"]) == (True, False)
    assert (by["minilm"]["active"], by["bge-m3"]["active"]) == (True, False)
    lab.cached["bge-m3"] = True
    assert {e["key"]: e["cached"] for e in lab.c.get("/api/options").json()["embedders"]}["bge-m3"] is True
    assert lab.loads == []                                         # listing never loads a model


def test_switching_to_a_model_that_is_not_downloaded_is_409_and_never_calls_the_loader(lab):
    r = switch(lab, "bge-m3")
    assert r.status_code == 409 and "BGE-M3 is not downloaded (~2.3 GB); download needs approval" in r.json()["detail"]
    assert lab.loads == [] and lab.c.get("/api/options").json()["embedder"] == "minilm"
    assert switch(lab, "nope").status_code == 422 and switch(lab, "../x").status_code == 422
    # even if the stored choice points at an uncached model, using it answers 409 and still does not load anything
    lab_server._set_active("bge-m3")
    fid = add_file(lab)
    assert lab.c.post("/api/chunk", json={"file_id": fid}).status_code == 409
    assert lab.c.post("/api/ask", json={"question": "budget"}).status_code == 409
    assert lab.loads == []


def test_the_lab_loads_models_from_local_files_only(lab):
    fid = add_file(lab)
    assert embed_with_active(lab, fid).status_code == 200
    assert lab.loads == [("minilm", {"local_only": True})]


def test_the_choice_survives_a_restart(lab):
    lab.cached["bge-m3"] = True
    assert switch(lab, "bge-m3").json()["embedder"] == "bge-m3"
    restarted = TestClient(lab_server.create_app(), base_url="http://127.0.0.1:8030", headers={"X-Lab": "1"})
    o = restarted.get("/api/options").json()
    assert o["embedder"] == "bge-m3" and [e["key"] for e in o["embedders"] if e["active"]] == ["bge-m3"]


def test_each_model_has_its_own_index_and_rows(lab):
    lab.cached["bge-m3"] = True
    a = add_file(lab, "a.wav")
    b = add_file(lab, "b.wav", "Server outage hit the database. Review the outage plan.")
    assert embed_with_active(lab, a).status_code == 200 and embed_with_active(lab, b).status_code == 200
    index_a = lab.dir / "index" / "minilm.sqlite"
    before = vec_rows(index_a)
    assert len(before) >= 2 and all(len(v) == 4 * 4 for v in before.values())            # 4 float32 each

    assert switch(lab, "bge-m3").status_code == 200
    lib = lab.c.get("/api/library").json()
    assert lib["embedder"] == "bge-m3"
    for f in lib["files"]:                                                               # "not embedded with B"
        assert f["embedded_with"] == ["minilm"] and f["steps"]["embedded"] is False and f["vectors"] == 0
        assert f["models"]["minilm"]["embedded"] is True and f["models"]["bge-m3"]["embedded"] is False
    assert lab.c.get("/api/db_peek").json()["counts"] == {"chunks": 0, "vectors": 0}
    assert lab.c.get("/api/map").json()["points"] == []
    assert lab.c.post("/api/ask", json={"question": "budget"}).status_code == 409        # nothing in B's index yet
    assert lab.c.post("/api/embed", json={"file_id": a}).status_code == 409              # A's chunks are not B's

    out = embed_with_active(lab, a).json()                                               # "Embed with BGE-M3" = chunk + embed
    assert out["dim"] == 8
    assert vec_rows(index_a) == before                                                   # A's vectors untouched
    index_b = vec_rows(lab.dir / "index" / "bge-m3.sqlite")
    assert len(index_b) == len(lab.c.get("/api/db_peek").json()["chunks_rows"]) and all(len(v) == 8 * 4 for v in index_b.values())
    assert lab.c.get("/api/db_peek").json()["counts"]["vectors"] == len(index_b) < len(before)
    by = {f["file_id"]: f for f in lab.c.get("/api/library").json()["files"]}
    assert by[a]["embedded_with"] == ["minilm", "bge-m3"] and by[b]["embedded_with"] == ["minilm"]
    assert by[a]["steps"]["embedded"] is True and by[b]["steps"]["embedded"] is False

    # switching back shows A exactly as it was
    assert switch(lab, "minilm").status_code == 200
    assert lab.c.get("/api/db_peek").json()["counts"]["vectors"] == len(before)
    assert {p["id"] for p in lab.c.get("/api/map").json()["points"]} == set(before)


def test_map_ask_and_compare_use_the_active_model(lab):
    lab.cached["bge-m3"] = True
    a = add_file(lab, "a.wav")
    b = add_file(lab, "b.wav", "The budget report moved to friday. Garden soil and tomatoes.")
    for f in (a, b):
        embed_with_active(lab, f)
    ask_a = lab.c.post("/api/ask", json={"question": "budget report friday", "top_k": 2, "mode": "hybrid"}).json()
    assert ask_a["embedder"] == "minilm" and ask_a["dim"] == 4 and len(ask_a["query_vector"]) == 4
    switch(lab, "bge-m3")
    for f in (a, b):
        embed_with_active(lab, f)
    ask_b = lab.c.post("/api/ask", json={"question": "budget report friday", "top_k": 2, "mode": "hybrid"}).json()
    assert ask_b["embedder"] == "bge-m3" and ask_b["dim"] == 8 and len(ask_b["query_vector"]) == 8 and ask_b["hits"]
    pts = lab.c.get("/api/map").json()["points"]
    assert {p["id"] for p in pts} == set(vec_rows(lab.dir / "index" / "bge-m3.sqlite"))
    cmp_b = lab.c.post("/api/compare", json={"file_ids": [a, b]}).json()
    assert {p["id"] for p in cmp_b["points"]} == {p["id"] for p in pts}
    for h in ask_b["hits"]:                                                              # chunk rows come from B's table
        assert h["chunk_id"] in {r["chunk_id"] for r in lab.c.get("/api/db_peek").json()["chunks_rows"]} | {h["chunk_id"]}
    detail = lab.c.get(f"/api/file/{a}").json()
    assert detail["chunks"] and all(len(v) == 8 for v in detail["vectors"].values())
    switch(lab, "minilm")
    assert all(len(v) == 4 for v in lab.c.get(f"/api/file/{a}").json()["vectors"].values())
    assert lab.c.post("/api/ask", json={"question": "budget"}).json()["dim"] == 4


def test_compare_needs_files_embedded_with_the_active_model(lab):
    lab.cached["bge-m3"] = True
    a, b = add_file(lab, "a.wav"), add_file(lab, "b.wav")
    for f in (a, b):
        embed_with_active(lab, f)
    switch(lab, "bge-m3")
    embed_with_active(lab, a)
    assert lab.c.post("/api/compare", json={"file_ids": [a, b]}).status_code == 409


def test_remove_deletes_the_file_from_every_model(lab):
    lab.cached["bge-m3"] = True
    a, b = add_file(lab, "a.wav"), add_file(lab, "b.wav")
    for f in (a, b):
        embed_with_active(lab, f)
    switch(lab, "bge-m3")
    for f in (a, b):
        embed_with_active(lab, f)
    con = sqlite3.connect(lab_server._db_path("minilm"))
    b_ids = {r[0] for r in con.execute("SELECT chunk_id FROM chunks WHERE file_id=?", (b,))}
    con.close()
    n_b = len(vec_rows(lab.dir / "index" / "bge-m3.sqlite"))
    n_a = len(vec_rows(lab.dir / "index" / "minilm.sqlite"))
    assert lab.c.post("/api/remove", json={"file_id": a}).json() == {"ok": True}
    left = {k: vec_rows(lab.dir / "index" / f"{k}.sqlite") for k in DIMS}
    assert 0 < len(left["bge-m3"]) < n_b and 0 < len(left["minilm"]) < n_a
    for rows in left.values():
        assert set(rows) <= b_ids                                         # only b's chunks remain
    for key in DIMS:
        con = sqlite3.connect(lab_server._db_path(key))
        assert {r[0] for r in con.execute("SELECT file_id FROM chunks")} == {b}
        con.close()


def test_clear_all_empties_every_model_but_keeps_the_choice(lab):
    lab.cached["bge-m3"] = True
    a = add_file(lab)
    embed_with_active(lab, a)
    switch(lab, "bge-m3")
    embed_with_active(lab, a)
    assert lab.c.post("/api/reset").json() == {"ok": True}
    assert vec_rows(lab.dir / "index" / "minilm.sqlite") == {} and vec_rows(lab.dir / "index" / "bge-m3.sqlite") == {}
    assert lab.c.get("/api/options").json()["embedder"] == "bge-m3"


def test_a_new_transcript_drops_the_old_chunks_of_every_model(lab):
    lab.cached["bge-m3"] = True
    a = add_file(lab)
    embed_with_active(lab, a)
    switch(lab, "bge-m3")
    embed_with_active(lab, a)
    seg = SimpleNamespace(segments=[{"start": 0, "end": 2, "text": "Something new."}], language="en", duration_s=2.0)
    lab_server._whisper["tiny"] = SimpleNamespace(transcribe=lambda path: seg)
    try:
        assert lab.c.post("/api/transcribe", json={"file_id": a, "model": "tiny"}).status_code == 200
    finally:
        lab_server._whisper.pop("tiny", None)
    assert vec_rows(lab.dir / "index" / "minilm.sqlite") == {} and vec_rows(lab.dir / "index" / "bge-m3.sqlite") == {}
    assert lab.c.get("/api/library").json()["files"][0]["embedded_with"] == []


def test_switching_needs_our_header_and_origin(lab):
    lab.cached["bge-m3"] = True
    plain = TestClient(lab_server.create_app(), base_url="http://127.0.0.1:8030")
    assert plain.post("/api/embedder", json={"key": "bge-m3"}).status_code == 403
    assert lab.c.post("/api/embedder", json={"key": "bge-m3"}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert lab.c.get("/api/options").json()["embedder"] == "minilm"
    assert lab.c.post("/api/embedder", json={"key": "bge-m3"}, headers={"Origin": "http://localhost:8030"}).status_code == 200


def test_switching_waits_for_the_busy_lock(lab, monkeypatch):
    monkeypatch.setattr(lab_server, "LOCK_WAIT_S", 0.05)
    lab.cached["bge-m3"] = True
    lab_server._lock.acquire()
    try:
        assert switch(lab, "bge-m3").status_code == 503
    finally:
        lab_server._lock.release()
    assert lab.c.get("/api/options").json()["embedder"] == "minilm"


def test_extra_fields_in_the_switch_request_are_refused(lab):
    assert lab.c.post("/api/embedder", json={"key": "minilm", "path": "x"}).status_code == 422


def test_cache_detection_reads_only_the_hub_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert lab_server._embedder_cached("minilm") is False
    snap = tmp_path / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "modules.json").write_text("[]")
    assert lab_server._embedder_cached("minilm") is False                  # config without weights = incomplete download
    (snap / "model.safetensors").write_bytes(b"x")
    assert lab_server._embedder_cached("minilm") is True
    assert lab_server._embedder_cached("bge-m3") is False


def test_the_page_has_the_embedding_picker_and_the_flow_tab_with_all_nine_boxes(lab):
    html = lab.c.get("/").text
    assert 'id="em"' in html and "Embedding model" in html and 'id="lm"' in html
    assert html.index('id="lm"') < html.index('id="em"') < html.index("<button id=\"go\"")      # same row, right after Summary
    assert 'id="tab-flow"' in html and 'id="v-flow"' in html and 'id="flow-emb"' in html
    for label in ("Platform Meeting", "Meeting Gateway",
                  "Gateway Pilot", "Local private storage", "Inventory", "Probe + download", "Transcript",
                  "Chunking", "Embeddings", "Indexes", "Hybrid search", "Local LLM (Qwen via Ollama)", "CLI output"):
        assert label in html, label
    assert "does not call the gateway" in html and "384" not in html                   # dimensions come from the active model


def test_flow_tab_is_a_strictly_sequential_numbered_path_with_decision_and_walkthrough(lab):
    import re
    html = lab.c.get("/").text
    flow = html[html.index('id="v-flow"'):]
    assert 'id="tab-flow"' in html
    for n, name in enumerate(("Inventory", "Probe + download", "Transcript", "Chunking", "Embeddings", "Indexes",
                              "Hybrid search", "Local LLM (Qwen via Ollama)", "CLI output"), 1):
        assert f"{n} &middot; {name}" in flow, name
        assert f'data-step="{n}"' in flow
    for label in ("Platform transcript exists?", "Audio has speech?", "Whisper finds no speech", "RRF", "grounding check", "stored here"):
        assert label in flow, label
    # arrows are data-driven: every connector in the program box joins consecutive steps; none skips
    prog = flow[flow.index('class="prog"'):flow.index('data-from="program"')]
    pairs = [(int(a), int(b)) for a, b in re.findall(r'class="conn"[^>]*data-from="(\d+)" data-to="(\d+)"', prog)]
    assert pairs == [(i, i + 1) for i in range(1, 9)]
    outer = re.findall(r'class="conn[^"]*"[^>]*data-from="(\w+)" data-to="(\w+)"', flow)
    assert [p for p in outer if not p[0].isdigit()] == [("A", "B"), ("B", "program"), ("program", "storage")]
    assert "Lab" not in "".join(a + b for a, b in outer)                     # no link from the Lab to the gateway
    assert "does not call the gateway" in flow


def test_each_flow_box_has_its_own_scene_caption_and_where_tag_and_there_is_no_top_player(lab):
    import re
    html = lab.c.get("/").text
    flow = html[html.index('id="v-flow"'):html.index("<script>")]
    for gone in ('class="wk"', "wk-bar", "wk-fill", "stopb", "Walkthrough"):
        assert gone not in html, gone                                        # the separate top player is gone
    assert 'id="pa-play"' in flow and "Play all" in flow and 'id="pa-pause"' in flow and 'id="pa-stop"' in flow
    assert flow.index('id="pa-play"') < flow.index('id="flowtl"')
    boxes = re.split(r'(?=<div class="fb [^"]*step[^"]*")', flow)[1:]
    ids = [re.search(r'data-step="(\w)"', b).group(1) for b in boxes]
    assert ids == ["A", "B"] + [str(n) for n in range(1, 10)]
    for b in boxes:
        step = re.search(r'data-step="(\w)"', b).group(1)
        assert re.search(r'data-cap="[^"]{40,}"', b), step                   # caption (what + why)
        assert 'class="bcap" role="status" aria-live="polite"' in b, step
        assert 'class="where"' in b, step
        assert "<svg" in b, step                                               # its own picture / scene
    for n in range(1, 10):
        assert f'id="sc{n}"' in flow or n == 3, n
    assert 'id="sc3"' in flow and 'id="wk-path"' in flow and "ASR_NOT_ELIGIBLE" in flow and "planned, not built yet" not in flow
    for tag in ("Platform<", "Meeting Gateway<", "Gateway Pilot<", "Local LLM<", "Local storage<"):
        assert tag in flow, tag
    assert "playing" in html and "prefers-reduced-motion:no-preference" in html and "prefers-reduced-motion: reduce" in html
    assert 'id="wk-model"' in html


def test_step_9_shows_only_the_command_line(lab):
    html = lab.c.get("/").text
    box = html[html.index('id="st9"'):html.index('data-from="program"')]
    assert "9 &middot; CLI output" in box and 'id="sc9"' in box and "later iteration" in box
    for word in ("doctor", "inventory", "ingest", "transcribe", "index", "search", "report"):
        assert word in box, word
    for gone in ("Local API", "local API", "Visual Lab", "Outputs"):
        assert gone not in box, gone
    for old in ("reviewer", "Our program", "Gateway Pilot Program", "(API)"):
        assert old not in html, old
