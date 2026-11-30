"""scripts/make_gold.py and scripts/import_cross_video_questions.py on a synthetic temp SQLite manifest (no real data)."""
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meeting_rag.ingestion.pipeline import index_transcript  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name + "_t", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mg = load("make_gold")
imp = load("import_cross_video_questions")

TEXTS = {
    "rec-aaaa": "alpha budget review happens monthly. the zebra migration finishes in march. nothing else here today.",
    "rec-bbbb": "bravo hiring plan for spring. the zebra migration was delayed to june. closing remarks follow.",
    "rec-cccc": "charlie vendor contract renewal. quarterly planning notes and agenda items.",
}
Q1 = "QUESTION-TEXT-SENTINEL one"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "m.sqlite"
    m = Manifest(path)
    m.upsert_snapshot("s", 3, "h", "t")
    for i, (rid, text) in enumerate(TEXTS.items()):
        m.upsert_recording(rid, "ORG", "s", i, {"start_time": 1700000000000 + i * 86400000})
        index_transcript(m, rid, "PLATFORM_NATIVE", text, words_per=8, overlap=2)      # several small chunks per recording
    m.close()
    return path


def chunks_with(db, word):
    c = sqlite3.connect(db)
    try:
        return {r[0] for r in c.execute("SELECT chunk_id FROM chunks WHERE lower(body) LIKE ?", (f"%{word}%",))}
    finally:
        c.close()


def test_open_ro_cannot_write(db):
    conn = mg.open_ro(db)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM chunks")
    conn.close()
    with pytest.raises(ValueError):
        mg.open_ro(db.with_name("missing.sqlite"))


def write_queries(tmp_path, queries, recordings=None):
    path = tmp_path / "q.json"
    path.write_text(json.dumps({"recordings": recordings or {"A": "rec-aaaa", "B": "rec-bbbb"}, "queries": queries}), encoding="utf-8")
    return path


def test_queries_json_to_gold_ids_only(db, tmp_path, capsys):
    q = write_queries(tmp_path, [
        {"type": "human", "query": Q1, "relevant": [{"recording_id": "A", "contains": "budget review"}], "expect_abstain": False},
        {"type": "abstention", "query": "no answer " + Q1, "relevant": [], "expect_abstain": True},
        {"type": "human", "query": "", "relevant": [], "expect_abstain": False},          # unfilled: skipped
    ])
    out = tmp_path / "gold.jsonl"
    assert mg.main(["--queries", str(q), "--out", str(out), "--db", str(db)]) == 0
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["query_id"] for r in rows] == ["Q-001", "Q-002"]
    assert rows[0]["category"] == "single_meeting_factual" and rows[0]["relevant_recording_ids"] == ["rec-aaaa"]
    assert set(rows[0]["relevant_chunk_ids"]) == chunks_with(db, "budget review") and rows[0]["label_reviewed_by"] == "author_only"
    assert rows[1]["category"] == "no_evidence" and rows[1]["expects_abstain"] is True and rows[1]["relevant_chunk_ids"] == []
    assert set(rows[0]) == {"query_id", "category", "expects_abstain", "relevant_recording_ids", "relevant_chunk_ids",
                            "family_id", "label_reviewed_by"}
    text = out.read_text(encoding="utf-8") + capsys.readouterr().out
    assert "QUESTION-TEXT-SENTINEL" not in text and "budget review" not in text
    assert not list(tmp_path.glob("*.restricted.jsonl"))                           # text file is off by default


def test_with_text_writes_the_separate_restricted_file(db, tmp_path):
    q = write_queries(tmp_path, [{"query": Q1, "relevant": [{"recording_id": "A", "contains": "zebra migration"}], "expect_abstain": False}])
    out = tmp_path / "gold.jsonl"
    assert mg.main(["--queries", str(q), "--out", str(out), "--db", str(db), "--with-text"]) == 0
    restricted = tmp_path / "gold.questions.restricted.jsonl"
    assert json.loads(restricted.read_text(encoding="utf-8").splitlines()[0]) == {"query_id": "Q-001", "text": Q1}
    assert Q1 not in out.read_text(encoding="utf-8")


def test_unmatched_label_fails_unless_allowed(db, tmp_path):
    q = write_queries(tmp_path, [{"query": Q1, "relevant": [{"recording_id": "A", "contains": "text that is absent"}], "expect_abstain": False}])
    out = tmp_path / "gold.jsonl"
    assert mg.main(["--queries", str(q), "--out", str(out), "--db", str(db)]) == 2 and not out.exists()
    assert mg.main(["--queries", str(q), "--out", str(out), "--db", str(db), "--allow-unmatched"]) == 0


def test_chunk_id_label_and_plain_list_format(db, tmp_path):
    cid = sorted(chunks_with(db, "bravo"))[0]
    path = tmp_path / "list.json"
    path.write_text(json.dumps([{"query": Q1, "relevant": [cid, "no-such-chunk"], "expect_abstain": False}]), encoding="utf-8")
    out = tmp_path / "gold.jsonl"
    assert mg.main(["--queries", str(path), "--out", str(out), "--db", str(db), "--allow-unmatched"]) == 0
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["relevant_chunk_ids"] == [cid] and row["relevant_recording_ids"] == ["rec-bbbb"]


# ---------------------------------------------------------------------------------------------- template
TEMPLATE = f"""# comment lines are ignored
Category: single
Question: {Q1} single
File: A
Words: "budget review happens"

Category: multi
Question: {Q1} multi
File: A
Words: "zebra migration"
File: B
Words: "zebra migration"
Family: Z1

Category: time
Question: {Q1} time
File: A, B

Category: none
Question: {Q1} none
Sin respuesta

Category: permission
Question: {Q1} permission
File: A
"""


def alias_file(tmp_path):
    return write_queries(tmp_path, [])


def test_template_parse_and_build(db, tmp_path):
    items = imp.parse_template(TEMPLATE)
    assert [i["category"] for i in items] == ["single", "multi", "time", "none", "permission"]
    assert items[1]["files"] == [["A", "zebra migration"], ["B", "zebra migration"]] and items[2]["files"] == [["A", None], ["B", None]]
    conn = mg.open_ro(db)
    entries, texts, report = imp.build_from_template(conn, TEMPLATE, imp.load_aliases(alias_file(tmp_path)))
    conn.close()
    assert report["failed"] == 0 and report["written"] == 4 and report["permission_blocks_skipped"] == 1
    by = {e["category"]: e for e in entries}
    assert set(by) == {"single_meeting_factual", "multi_meeting_discovery", "topic_over_time", "no_evidence"}
    multi = by["multi_meeting_discovery"]
    assert multi["query_id"] == "D-MULTI-001" and multi["family_id"] == "Z1"
    assert multi["relevant_recording_ids"] == ["rec-aaaa", "rec-bbbb"] and len(multi["relevant_chunk_ids"]) >= 2      # overlap can put the words in two chunks
    assert by["topic_over_time"]["relevant_chunk_ids"] == [] and by["topic_over_time"]["relevant_recording_ids"] == ["rec-aaaa", "rec-bbbb"]
    assert by["no_evidence"]["expects_abstain"] is True and by["no_evidence"]["relevant_recording_ids"] == []
    assert report["recording_level_only_queries"] == 1
    assert report["count_gaps_vs_target"]["single"] == -3                       # 1 written of the 4 asked for
    assert all(Q1 not in json.dumps(e) for e in entries) and len(texts) == 4


def test_template_errors_are_reported_by_kind_without_text(db, tmp_path, capsys):
    bad = (f"Category: single\nQuestion: {Q1} a\nFile: Z\n\n"
           f"Category: single\nQuestion: {Q1} b\nFile: A\nWords: \"phrase that is absent\"\n\n"
           f"Category: single\nQuestion: {Q1} a\nFile: A\n\n"
           f"Category: bogus\nQuestion: {Q1} c\nFile: A\n\n"
           f"Category: none\nQuestion: {Q1} d\nFile: A\n\n"
           f"Category: multi\nQuestion: {Q1} e\n\n"
           f"Question: {Q1} f\nFile: A\n")
    tpl = tmp_path / "t.txt"
    tpl.write_text(bad, encoding="utf-8")
    out = tmp_path / "gold.jsonl"
    code = imp.main([str(tpl), "--labeling", str(alias_file(tmp_path)), "--out", str(out), "--db", str(db)])
    printed = capsys.readouterr().out
    assert code == 1 and not out.exists()
    report = json.loads(printed)
    kinds = [f["error"] for f in report["failures"]]
    assert any("unknown alias" in k for k in kinds) and any("words not found" in k for k in kinds)
    assert any("duplicate" in k for k in kinds) and any("Category" in k for k in kinds)
    assert report["failed"] == 7 and "QUESTION-TEXT-SENTINEL" not in printed and "absent" not in printed


def test_importer_writes_gold_and_make_gold_from_template_matches(db, tmp_path, capsys):
    tpl = tmp_path / "t.txt"
    tpl.write_text(TEMPLATE, encoding="utf-8")
    lab = str(alias_file(tmp_path))
    out1, out2 = tmp_path / "g1.jsonl", tmp_path / "g2.jsonl"
    assert imp.main([str(tpl), "--labeling", lab, "--out", str(out1), "--db", str(db)]) == 0
    assert mg.main(["--from-template", str(tpl), "--labeling", lab, "--out", str(out2), "--db", str(db)]) == 0
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8") and len(out1.read_text().splitlines()) == 4
    assert "QUESTION-TEXT-SENTINEL" not in capsys.readouterr().out
    assert imp.main([str(tpl), "--labeling", lab, "--db", str(db), "--dry-run", "--strict"]) == 1     # counts differ from the 20 targets
    dry = tmp_path / "never.jsonl"
    assert imp.main([str(tpl), "--labeling", lab, "--db", str(db), "--dry-run"]) == 0 and not dry.exists()


def test_dev_set_targets_match_protocol_6_1():
    assert imp.TARGETS == {"single": 4, "multi": 6, "time": 4, "rare": 4, "none": 2, "permission": 4}
    assert sum(imp.TARGETS.values()) == 24 and sum(imp.REAL_TARGETS.values()) == 20
