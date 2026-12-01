"""Round-2 review fixes (2026-10-28): purge validation, synced-folder guards, atomic labeling writes."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from meeting_rag import api, cli  # noqa: E402
from meeting_rag.core import config  # noqa: E402
from meeting_rag.evaluation import labeling  # noqa: E402
from meeting_rag.ops import purge  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402


# ---- purge ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("target", [config.ROOT.parent, config.ROOT.parent.parent, Path.home().parent, Path(os.environ.get("SystemRoot", r"C:\Windows"))])
def test_purge_refuses_ancestors_of_the_project_and_system_folders(target):
    with pytest.raises(purge.PurgeRefused):
        purge.plan(target)


def test_purge_refuses_a_folder_without_any_pilot_subfolder(tmp_path):
    (tmp_path / "holiday_photos").mkdir()
    (tmp_path / "holiday_photos" / "a.jpg").write_bytes(b"x")
    with pytest.raises(purge.PurgeRefused, match="does not look like a pilot data directory"):
        purge.purge(tmp_path, confirm=True, include_other=True)
    assert (tmp_path / "holiday_photos" / "a.jpg").exists()


def test_purge_refuses_a_file_as_data_dir(tmp_path):
    f = tmp_path / "file.txt"
    f.write_text("x")
    with pytest.raises(purge.PurgeRefused):
        purge.plan(f)


def test_purge_reports_what_it_could_not_delete_instead_of_crashing(tmp_path, monkeypatch):
    (tmp_path / "bronze").mkdir()
    (tmp_path / "state").mkdir()
    real = purge.shutil.rmtree

    def locked(path, *a, **k):
        if Path(path).name == "bronze":
            raise PermissionError("in use")
        return real(path, *a, **k)
    monkeypatch.setattr(purge.shutil, "rmtree", locked)
    out = purge.purge(tmp_path, confirm=True)
    assert out["deleted"] is False and out["not_deleted"] == {"bronze": "PermissionError"}
    assert not (tmp_path / "state").exists() and (tmp_path / "bronze").exists()


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows feature")
def test_a_top_level_junction_is_skipped_not_followed(tmp_path):
    import subprocess
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("precious")
    data = tmp_path / "data"
    (data / "state").mkdir(parents=True)
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(data / "bronze"), str(outside)], capture_output=True)
    if r.returncode:
        pytest.skip("cannot create a junction here")
    assert "bronze" not in purge.plan(data)["folders"]
    purge.purge(data, confirm=True)
    assert (outside / "keep.txt").read_text() == "precious"


# ---- synced-folder guards ------------------------------------------------------------------------------------
def synced_db(tmp_path):
    return tmp_path / "OneDrive" / "state" / "x.sqlite"


def test_the_api_refuses_a_database_in_a_synced_folder(tmp_path):
    db = synced_db(tmp_path)
    db.parent.mkdir(parents=True)
    m = Manifest(db)
    with pytest.raises(RuntimeError, match="synced folder"):
        api.create_app(m)
    m.close()


def test_the_api_still_serves_an_in_memory_database():
    m = Manifest(":memory:")
    assert TestClient(api.create_app(m)).get("/health").status_code == 200


def test_eval_add_refuses_a_synced_database(tmp_path, monkeypatch, capsys):
    local = tmp_path / "local"
    monkeypatch.setattr(config, "DATA_DIR", local)
    monkeypatch.setattr(config, "DB_PATH", synced_db(tmp_path))
    assert cli.main(["eval-add", "--query", "q", "--abstain"]) == 2
    assert "synced folder" in capsys.readouterr().err


def test_embed_checks_the_database_path_too(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "local")
    monkeypatch.setattr(config, "DB_PATH", synced_db(tmp_path))
    assert cli.main(["embed", "--model", "minilm"]) == 2
    assert "synced folder" in capsys.readouterr().err


# ---- labeling file is written atomically ---------------------------------------------------------------------
def test_labeling_file_keeps_its_old_content_when_the_write_fails(tmp_path, monkeypatch):
    path = tmp_path / "q.json"
    path.write_text('{"ok": true}', encoding="utf-8")

    def boom(self, *a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(Path, "write_text", boom)
    with pytest.raises(OSError):
        labeling._write_atomic(path, "NEW")
    monkeypatch.undo()
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}


# ---- retrieval evaluation: confident_recall needs a relevant passage; broken labels are counted ---------------------
from meeting_rag.evaluation import retrieval_eval  # noqa: E402
from test_review_rag import build_world  # noqa: E402


def _first_chunk_id(m, rid="R1"):
    return m.conn.execute("SELECT chunk_id FROM chunks WHERE recording_id=? ORDER BY chunk_no LIMIT 1", (rid,)).fetchone()[0]


def _answer(status, chunk_id, excerpt="x"):
    return lambda q, k: {"status": status, "evidence": [{"chunk_ids": [chunk_id], "excerpt": excerpt}]}


def test_a_confident_answer_that_cites_the_wrong_passage_is_not_confident_recall():
    m, _, _ = build_world()
    ids = [r[0] for r in m.conn.execute("SELECT chunk_id FROM chunks ORDER BY chunk_no")]
    assert len(ids) > 1
    query = [{"query": "q", "relevant": [{"recording_id": "R1", "contains": "Delivery blockers"}], "expect_abstain": False}]
    wrong = next(i for i in ids if "Delivery blockers" not in m.conn.execute("SELECT body FROM chunks WHERE chunk_id=?", (i,)).fetchone()[0])
    right = next(i for i in ids if "Delivery blockers" in m.conn.execute("SELECT body FROM chunks WHERE chunk_id=?", (i,)).fetchone()[0])
    assert retrieval_eval.evaluate(m.conn, query, answer_fn=_answer("EVIDENCE_FOUND", wrong))["confident_recall"] == 0.0
    assert retrieval_eval.evaluate(m.conn, query, answer_fn=_answer("EVIDENCE_FOUND", right))["confident_recall"] == 1.0


def test_labels_that_match_nothing_are_reported():
    m, _, _ = build_world()
    cid = _first_chunk_id(m)
    queries = [{"query": "q", "relevant": [{"recording_id": "R1", "contains": "typo that is nowhere"}], "expect_abstain": False}]
    report = retrieval_eval.evaluate(m.conn, queries, answer_fn=_answer("EVIDENCE_FOUND", cid))
    assert report["labels_without_match"] == 1 and report["recall_at_5"] == 0.0


def test_abstention_questions_do_not_count_toward_confident_recall():
    m, _, _ = build_world()
    cid = _first_chunk_id(m)
    queries = [{"query": "q", "relevant": [], "expect_abstain": True}]
    report = retrieval_eval.evaluate(m.conn, queries, answer_fn=_answer("EVIDENCE_FOUND", cid))
    assert report["confident_recall"] is None and report["false_confidence"] == 1.0
