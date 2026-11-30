"""Grounding check: numbers may be written with digits in the summary and with words in the transcript (and back)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.llm import summarize  # noqa: E402

SOURCE = "We shipped 45 units, the fee is twenty five dollars, and two hundred people attended. Maria agreed."


def test_source_numbers_understand_digits_and_english_words():
    found = summarize.source_numbers(SOURCE.lower().replace(",", "").replace(".", "").split())
    assert {45, 20, 25, 2, 200} <= found


def test_digits_in_the_summary_match_number_words_in_the_source():
    assert summarize.check_grounding("- The fee is 25 dollars.", SOURCE)["grounded"]
    assert summarize.check_grounding("- 200 people attended.", SOURCE)["grounded"]
    assert summarize.check_grounding("- 45 units were shipped.", SOURCE)["grounded"]


def test_a_number_that_is_not_in_the_source_is_flagged_in_any_form():
    out = summarize.check_grounding("- The fee is 26 dollars and 300 people came.", SOURCE)
    assert out["grounded"] is False and set(out["unsupported"]) == {"26", "300"}


def test_names_must_come_from_the_source_too():
    assert summarize.check_grounding("- Maria agreed.", SOURCE)["grounded"]
    assert summarize.check_grounding("- Pedro agreed.", SOURCE)["unsupported"] == ["Pedro"]
