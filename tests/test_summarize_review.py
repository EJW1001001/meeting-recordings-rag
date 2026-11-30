"""Regression tests for the independent review of summarize.py (2026-10-28): loopback guard, redirects, empty answers,
grounding with accents/possessives/number formats."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.llm import summarize  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from meeting_rag.ingestion.pipeline import index_transcript  # noqa: E402


# ---- finding 1: the loopback guard must agree with the parser that `requests` uses ------------------------------------
@pytest.mark.parametrize("url", [
    "http://evil.com\\@127.0.0.1:11434",       # urlparse says 127.0.0.1, urllib3/requests connect to evil.com
    "http://127.0.0.1@evil.com:11434",
    "http://user:pw@127.0.0.1:11434",           # userinfo is never needed locally
    "ftp://127.0.0.1:11434",
    "file:///etc/passwd",
    "http://127.0.0.1.evil.com",
    "http://localhost.evil.com",
    "http://127.1:11434", "http://2130706433:11434",
    "http://127.0.0.1 :11434", "", "http://",
    "https://api.example.com",
])
def test_non_local_or_tricky_addresses_are_refused(url):
    with pytest.raises(summarize.SummaryError):
        summarize.check_local_url(url)


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434/", "http://[::1]:11434", "https://localhost"])
def test_real_loopback_addresses_pass_and_lose_the_trailing_slash(url):
    assert summarize.check_local_url(url) == url.rstrip("/")


# ---- finding 2: redirects are never followed ---------------------------------------------------------------------------------
def test_a_redirect_from_the_local_server_is_refused_and_not_followed():
    seen = {}

    class Redirecting:
        trust_env = True

        def post(self, url, **kw):
            seen.update(kw)
            return SimpleNamespace(status_code=307, headers={"Location": "https://evil.example/steal"}, json=lambda: {})
    with pytest.raises(summarize.SummaryError, match="redirect"):
        summarize.LocalLLM("m", session=Redirecting())("sys", "user text")
    assert seen["allow_redirects"] is False


# ---- finding 3: empty or reasoning-only answers are errors, never stored --------------------------------------------------------
@pytest.mark.parametrize("raw,expected", [
    ("<think>hidden</think>- Bullet", "- Bullet"),
    ("- Bullet<think>truncated reasoning that never closes", "- Bullet"),
    ("reasoning leaked without an opening tag</think>- Bullet", "- Bullet"),
    ("<think>a</think>- One <think>b</think>- Two", "- One - Two"),
])
def test_hidden_reasoning_is_removed_in_every_shape(raw, expected):
    assert summarize.clean(raw) == expected


@pytest.mark.parametrize("raw", ["<think>only reasoning</think>", "<think>cut off", "   ", ""])
def test_an_empty_answer_raises_and_nothing_is_stored(tmp_path, raw):
    m = Manifest(tmp_path / "p.sqlite")
    m.upsert_snapshot("s", 1, "h", "t")
    m.upsert_recording("R1", "ORG", "s", 0, {})
    index_transcript(m, "R1", "PLATFORM_NATIVE", "Maria will send the report on Friday.")
    with pytest.raises(summarize.SummaryError, match="empty"):
        summarize.summarize_recording(m, "R1", lambda system, user: raw, "m1")
    assert m.conn.execute("SELECT COUNT(*) FROM summaries").fetchone()[0] == 0
    m.close()


def test_split_parts_cuts_a_space_free_run_at_part_chars():
    parts = summarize.split_parts("x" * 1200, 500)
    assert [len(p) for p in parts] == [500, 500, 200]


# ---- finding 4: grounding with accents, possessives and number formats --------------------------------------------------------------
def test_accented_names_are_checked_not_ignored():
    src = "José Álvarez will present the plan."
    assert summarize.check_grounding("- José Álvarez presents.", src)["grounded"]
    bad = summarize.check_grounding("- Álvaro presents.", src)
    assert not bad["grounded"] and bad["unsupported"] == ["Álvaro"]
    assert summarize.check_grounding("- José presents.", "Pedro presents.")["unsupported"] == ["José"]


def test_possessives_match_their_base_name():
    assert summarize.check_grounding("- Maria owns it.", "Maria's team owns it.")["grounded"]
    assert summarize.check_grounding("- Maria's team owns it.", "Maria owns it, the team follows.")["grounded"]


def test_thousands_separators_and_decimals_match_the_source():
    assert summarize.check_grounding("- 1,000 units.", "We sold 1000 units.")["grounded"]
    assert summarize.check_grounding("- 1000 units.", "We sold 1,000 units.")["grounded"]
    assert summarize.check_grounding("- Growth was 3.5 percent.", "Growth was 3.5 percent.")["grounded"]
    assert summarize.check_grounding("- 3.6 percent.", "Growth was 3.5 percent.")["unsupported"] == ["3.6"]


def test_generic_sentence_starters_are_not_facts():
    out = summarize.check_grounding("- Growth slowed.\n- Action: Maria sends it.\n- Decided to wait.", "Maria sends it. We wait.")
    assert out["grounded"] and out["claims_checked"] == 1                       # only "Maria" is a fact to check


def test_an_invented_name_still_fails_even_at_the_start_of_a_bullet():
    assert summarize.check_grounding("- Pedro sends the report.", "Maria sends the report.")["unsupported"] == ["Pedro"]
