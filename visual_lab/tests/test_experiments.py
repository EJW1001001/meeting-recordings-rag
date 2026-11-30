"""Experiments tab: the static data file is valid and complete, the server serves it, the page has the tab."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi.testclient import TestClient  # noqa: E402

from visual_lab import server as demo_lab  # noqa: E402

DATA = Path(demo_lab.__file__).with_name("web") / "data" / "experiments.json"
STATUSES = {"winner", "kept", "no_gain", "replaced", "baseline"}
PIPELINE = ["transcription", "chunking", "embedding", "search", "gate", "reranker", "routing"]   # only stages with a real experiment


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(demo_lab, "DEMO_DIR", tmp_path)
    return TestClient(demo_lab.create_app(), base_url="http://127.0.0.1:8030")


def test_data_file_is_valid_json_with_the_pipeline_in_order():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    assert [s["id"] for s in data["stages"]] == PIPELINE
    assert "69 tuning questions / 57 new questions" in data["caption"] and "0.024" in data["caption"]
    assert {s["id"] for s in data["stages"] if s["optional"]} == {"reranker", "routing"}


def test_every_decision_has_exactly_one_winner_or_kept():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    decisions = [d for s in data["stages"] for d in s["decisions"]]
    assert all(s["decisions"] for s in data["stages"])          # no stage without an experiment is listed
    for d in decisions:
        statuses = [o["status"] for o in d["options"]]
        assert set(statuses) <= STATUSES
        if d["type"] == "pick":
            assert statuses.count("winner") == 1, d["id"]
        else:                                   # optional stage: nothing wins, exactly one option is kept off
            assert d["type"] == "optional" and statuses.count("winner") == 0 and statuses.count("kept") == 1, d["id"]
        for o in d["options"]:                  # numbers only: every metric used is a declared column
            assert set(o["metrics"]) <= {c["key"] for c in d["columns"]}


def test_key_numbers_are_exactly_the_measured_ones():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    by = {o["id"]: o["metrics"] for s in data["stages"] for d in s["decisions"] for o in d["options"]}
    assert by["tok-v1"]["chunks"]["value"] == 327 and by["tok-v1"]["recall5"] == {"tuning": 0.82, "new": 0.86}
    assert by["words-v1"]["chunks"]["value"] == 436 and by["turns-v1"]["chunks"]["value"] == 364
    assert by["turns-v1"]["false_certainty"] == {"tuning": 0.37, "new": 0.07}
    assert by["semantic"]["chunks"]["value"] == 423 and by["semantic"]["false_certainty"] == {"tuning": 0.41}
    assert by["arctic-xs"]["recall5"] == {"tuning": 0.845} and by["bge-small"]["recall5"] == {"tuning": 0.821}
    assert by["bm25"]["recall5"] == {"tuning": 0.46, "new": 0.14}
    assert by["rerank"]["mrr"] == {"tuning": 0.738, "new": 0.736}
    assert by["cv-a"]["cov_all"]["value"] == 0.69 and by["cv-a"]["cov_multi"]["value"] == 0.54    # cross-video experiment, 20 questions
    assert by["cv-aplus"]["cov_all"]["value"] == 0.84 and by["cv-aplus"]["cov_multi"]["value"] == 0.88
    assert by["cv-b"]["cov_all"]["value"] == 0.81 and by["cv-b"]["cov_multi"]["value"] == 0.88
    assert by["hybrid"]["recall5"] == {"tuning": 0.82, "new": 0.86}


def test_server_serves_the_data_file_and_the_page_has_the_tab(client):
    r = client.get("/data/experiments.json")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
    assert r.json() == json.loads(DATA.read_text(encoding="utf-8"))
    page = client.get("/").text
    assert 'id="tab-exp"' in page and 'id="v-exp"' in page and "prefers-reduced-motion:no-preference" in page
    assert client.get("/data/other.json").status_code == 404


def test_no_crossvideo_stage_and_search_options_renamed():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    assert "crossvideo" not in [s["id"] for s in data["stages"]]        # the cross-video results live inside the routing stage
    search = next(s for s in data["stages"] if s["id"] == "search")["decisions"][0]
    assert [o["name"] for o in search["options"]] == ["Keywords only", "Meaning only", "Keywords + meaning"]
    assert search["options"][0]["desc"] == "Exact words" and search["options"][2]["desc"] == "Exact words + similar meaning"
    by = {o["id"]: o["metrics"] for o in search["options"]}                 # measured with scripts/search_mode_ablation.py
    assert by["dense"]["recall5"] == {"tuning": 0.76, "new": 0.76} and by["dense"]["mrr"] == {"tuning": 0.667, "new": 0.683}
    assert by["hybrid"]["mrr"] == {"tuning": 0.696, "new": 0.754}


def test_lab_js_has_no_arrows_between_stages_and_no_gear_art():
    js = (Path(demo_lab.__file__).with_name("web") / "js" / "lab.js").read_text(encoding="utf-8").lower()
    assert "exparrow" not in js and "gear" not in js
