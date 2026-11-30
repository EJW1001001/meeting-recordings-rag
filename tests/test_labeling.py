"""Labeling kit: readable transcripts, fill-in template, alias resolution, skip of unfilled queries."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import cli  # noqa: E402
from meeting_rag.core import config  # noqa: E402
from meeting_rag.evaluation import labeling, retrieval_eval  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from meeting_rag.ingestion.pipeline import index_transcript  # noqa: E402

TEXT_A = "The finance lead said the margin floor is twenty percent. Discounts need written approval from finance."
TEXT_B = "Onboarding starts with account creation. Role permissions are assigned to each new user afterwards."


@pytest.fixture
def manifest():
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 2, "h", "t")
    for i, (rid, text) in enumerate((("rec-aaaaaaaa-1111", TEXT_A), ("rec-bbbbbbbb-2222", TEXT_B))):
        m.upsert_recording(rid, "ORG", "s", i, {"duration": 600000 * (i + 1)})
        index_transcript(m, rid, "PLATFORM_NATIVE", text)
    m.set_recording_status("rec-bbbbbbbb-2222", video_path="C:/x/v.mp4", media_status="MEDIA_DOWNLOADED")
    yield m
    m.close()


def test_export_writes_readable_files_and_reports_the_video_link(manifest, tmp_path):
    listing = labeling.export_transcripts(manifest, tmp_path)
    assert [x["alias"] for x in listing] == ["A", "B"]
    assert (tmp_path / "A_aaa-1111.txt").read_text(encoding="utf-8").strip() == TEXT_A
    assert "text" not in listing[0] and listing[0]["media_status"] == "NOT_CHECKED" and listing[0]["video_path"] is None
    assert listing[1]["video_path"] == "C:/x/v.mp4" and listing[1]["duration_min"] == 20.0


def test_template_is_valid_json_with_aliases_and_blank_slots(manifest, tmp_path):
    out = labeling.write_template(manifest, tmp_path / "q.json")
    data = json.loads((tmp_path / "q.json").read_text(encoding="utf-8"))
    assert out["query_slots"] == 5 and data["recordings"] == {"A": "rec-aaaaaaaa-1111", "B": "rec-bbbbbbbb-2222"}
    assert all(q["query"] == "" for q in data["queries"]) and data["queries"][-1]["expect_abstain"] is True
    assert data["_instructions"]


def test_untouched_template_evaluates_to_zero_queries(manifest, tmp_path):
    labeling.write_template(manifest, tmp_path / "q.json")
    report = retrieval_eval.run(manifest.conn, tmp_path / "q.json")
    assert report["queries"] == 0 and report["queries_skipped_unfilled"] == 5


def test_filled_template_resolves_aliases_and_scores(manifest, tmp_path):
    labeling.write_template(manifest, tmp_path / "q.json")
    data = json.loads((tmp_path / "q.json").read_text(encoding="utf-8"))
    data["queries"][0].update(query="what is the margin floor", relevant=[{"recording_id": "A", "contains": "margin floor"}])
    data["queries"][1].update(query="role permissions assigned", relevant=[{"recording_id": "B", "contains": "Role permissions"}])
    data["queries"][4].update(query="aircraft maintenance hangar")
    (tmp_path / "q.json").write_text(json.dumps(data), encoding="utf-8")
    report = retrieval_eval.run(manifest.conn, tmp_path / "q.json", tmp_path / "report.json")
    assert report["queries"] == 3 and report["queries_skipped_unfilled"] == 2
    assert report["precision_at_3"] == 1.0 and report["recall_at_5"] == 1.0 and report["abstention_correctness"] == 1.0
    assert "margin" not in (tmp_path / "report.json").read_text(encoding="utf-8")       # aggregates only


def test_wrong_alias_label_scores_zero_recall(manifest, tmp_path):
    q = tmp_path / "q.json"
    q.write_text(json.dumps({"recordings": {"A": "rec-aaaaaaaa-1111", "B": "rec-bbbbbbbb-2222"}, "queries": [
        {"query": "what is the margin floor", "relevant": [{"recording_id": "B", "contains": "margin floor"}]}]}), encoding="utf-8")
    assert retrieval_eval.run(manifest.conn, q)["recall_at_5"] == 0.0


def test_commands_that_write_real_text_refuse_a_synced_folder(manifest, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "state" / "x.sqlite")
    for argv in (["export-transcripts", "--out-dir", str(tmp_path / "OneDrive" / "t")],
                 ["eval-template", "--out", str(tmp_path / "OneDrive" / "q.json")]):
        assert cli.main(argv) == 2
    assert "synced folder" in capsys.readouterr().err


# ---- add_query: a person dictates, the tool writes and verifies (never invents) ----------------------------------------------
def test_add_query_writes_the_dictated_question_and_verifies_the_words(manifest, tmp_path):
    labeling.write_template(manifest, tmp_path / "q.json")
    out = labeling.add_query(manifest, tmp_path / "q.json", "  What is the   margin floor? ",
                             [("A", "margin FLOOR is twenty")])
    assert out["added"] and out["labels"] == 1 and out["matching_chunks"] == [1] and "margin" not in str(out)
    data = json.loads((tmp_path / "q.json").read_text(encoding="utf-8"))
    last = data["queries"][-1]
    assert last["query"] == "What is the margin floor?" and last["expect_abstain"] is False
    assert last["relevant"] == [{"recording_id": "A", "contains": "margin floor is twenty"}]     # span as stored
    queries, skipped = retrieval_eval.load_queries(tmp_path / "q.json")
    assert len(queries) == 1 and skipped == 5


def test_punctuation_between_the_words_is_tolerated_and_the_stored_span_is_kept(manifest, tmp_path):
    labeling.write_template(manifest, tmp_path / "q.json")
    labeling.add_query(manifest, tmp_path / "q.json", "who needs approval", [("A", "percent discounts need written")])
    data = json.loads((tmp_path / "q.json").read_text(encoding="utf-8"))
    assert data["queries"][-1]["relevant"][0]["contains"] == "percent. Discounts need written"


def test_words_that_are_not_in_the_transcript_are_rejected_not_guessed(manifest, tmp_path):
    labeling.write_template(manifest, tmp_path / "q.json")
    before = (tmp_path / "q.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="not found"):
        labeling.add_query(manifest, tmp_path / "q.json", "q", [("A", "words that never appear anywhere")])
    with pytest.raises(ValueError, match="Unknown transcript alias"):
        labeling.add_query(manifest, tmp_path / "q.json", "q", [("Z", "margin floor")])
    with pytest.raises(ValueError, match="at least one"):
        labeling.add_query(manifest, tmp_path / "q.json", "q", [])
    with pytest.raises(ValueError, match="empty"):
        labeling.add_query(manifest, tmp_path / "q.json", "   ", [("A", "margin floor")])
    assert (tmp_path / "q.json").read_text(encoding="utf-8") == before            # a rejected question changes nothing


def test_abstention_question_needs_no_words_and_several_relevant_passages_are_allowed(manifest, tmp_path):
    labeling.write_template(manifest, tmp_path / "q.json")
    labeling.add_query(manifest, tmp_path / "q.json", "What is the weather on Mars?", abstain=True)
    labeling.add_query(manifest, tmp_path / "q.json", "Which topics came up?", [("A", "margin floor"), ("B", "Role permissions")])
    data = json.loads((tmp_path / "q.json").read_text(encoding="utf-8"))
    assert data["queries"][-2]["expect_abstain"] is True and data["queries"][-2]["relevant"] == []
    assert [x["recording_id"] for x in data["queries"][-1]["relevant"]] == ["A", "B"]
