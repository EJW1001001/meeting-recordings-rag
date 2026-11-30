"""scripts/import_dictation.py: the dictation format parser (synthetic text only, no database, no transcripts)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("import_dictation", Path(__file__).resolve().parents[1] / "scripts" / "import_dictation.py")
imp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(imp)

TEXT = '''Question: When was the release moved?
File: k
Words: "moved to March"

Question: What is the office address?
Sin respuesta

Question: Who owns the fixes?
File: C
Words: “Maria will own”

Question: No answer given
Words: "orphan words"

Question: Missing words
File: D
'''


def test_blocks_are_parsed_with_alias_uppercased_and_quotes_removed():
    items = imp.parse(TEXT)
    assert len(items) == 5
    assert (items[0]["query"], items[0]["alias"], items[0]["words"], items[0]["abstain"]) == ("When was the release moved?", "K", "moved to March", False)
    assert items[2]["words"] == "Maria will own"                      # typographic quotes are removed too


def test_no_answer_blocks_need_no_file_or_words():
    item = imp.parse(TEXT)[1]
    assert item["abstain"] is True and "error" not in item


def test_incomplete_blocks_are_reported_not_guessed():
    items = imp.parse(TEXT)
    assert "error" in items[3] and "error" in items[4]               # words without a file; a file without words
    assert "error" not in items[0] and "error" not in items[2]


def test_english_no_answer_marker_and_missing_question_line():
    items = imp.parse("Question: A?\nNo answer\n\nFile: B\nWords: \"x y z\"")
    assert items[0]["abstain"] is True
    assert items[1]["error"] == "no Question line"
