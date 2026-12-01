"""Overview questions ("what is the video about?") are answered from the recording summary, not from passage search.
LLM mocked; synthetic text only."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from meeting_rag.llm import summarize  # noqa: E402
from visual_lab import server as lab_server  # noqa: E402
from visual_lab.tests.test_answer_first import lab, seed  # noqa: E402,F401  (fixture + helper)


@pytest.mark.parametrize("q", ["whats\\ the video about ??", "What's the video about?", "WHAT IS THE RECORDING ABOUT", "Summarize it",
                               "give me an overview", "What was discussed in the meeting?", "main points?", "tl;dr",
                               "what are these videos about"])
def test_overview_questions_are_detected(q):
    assert lab_server.is_overview_question(q)


@pytest.mark.parametrize("q", ["what did they decide about the budget", "Who sends the report?", "when is the report due",
                               "what is the budget about", "does John review the plan"])
def test_specific_questions_are_not_overview(q):
    assert not lab_server.is_overview_question(q)


def use(monkeypatch, fn):
    """Replace the LLM call; the instance is a plain callable, so it must not be bound as a method."""
    monkeypatch.setattr(summarize.LocalLLM, "__call__", lambda self, system, user: fn(system, user))


class Spy:
    """Mock LLM: tells a summary request (the long-transcript prompts) from an overview-answer request."""
    def __init__(self):
        self.summary_calls = 0
        self.overview_calls = 0

    def __call__(self, system, user):
        if system.startswith("You describe what a recording is about"):
            self.overview_calls += 1
            return "It seems this recording is generally about a budget report and a plan review."
        self.summary_calls += 1
        return "Maria sends the budget report. John reviews the plan."


def test_overview_answer_uses_the_summary_and_generates_a_missing_one_once(lab, monkeypatch):
    client, tmp = lab
    fid = seed(client, tmp)
    spy = Spy()
    use(monkeypatch, spy)
    first = client.post("/api/answer", json={"question": "whats\\ the video about ??", "chunk_ids": []}).json()
    assert first["evidence"] == "overview" and first["source"] == "summary" and first["by"] == "llm"
    assert first["answer"].startswith("It seems this recording is generally about")
    assert first["used"][0]["kind"] == "summary" and first["used"][0]["file_id"] == fid and first["grounding"]["grounded"]
    assert spy.summary_calls == 1 and lab_server._state(tmp / "files" / fid)["summary"]       # generated and cached
    client.post("/api/answer", json={"question": "Give me a summary", "chunk_ids": []})
    assert spy.summary_calls == 1 and spy.overview_calls == 2                                  # no second summary call


def test_overview_never_abstains_even_with_zero_matching_passages(lab, monkeypatch):
    client, tmp = lab
    seed(client, tmp)
    use(monkeypatch, Spy())
    out = client.post("/api/answer", json={"question": "What is the video about?", "chunk_ids": [],
                                           "verdict": "INSUFFICIENT_EVIDENCE", "best_similarity": 0.13}).json()
    assert out["evidence"] == "overview" and "not enough evidence" not in out["answer"]


def test_a_stored_summary_is_reused_and_a_copy_of_the_video_is_summarised_once(lab, monkeypatch):
    client, tmp = lab
    a = seed(client, tmp, "first.wav")
    b = seed(client, tmp, "second.wav")                      # identical content
    c = seed(client, tmp, "other.wav", text="The garden needs soil for the tomatoes.")
    lab_server._update(tmp / "files" / c, summary="Gardening tips.")
    spy = Spy()
    use(monkeypatch, spy)
    out = client.post("/api/answer", json={"question": "summarize", "chunk_ids": []}).json()
    assert spy.summary_calls == 1                           # only a.wav lacked a summary; b.wav is a copy; c.wav had one
    assert [u["file_id"] for u in out["used"]] == [a, c] and out["used"][0]["copies"] == 2
    assert "first.wav: " in out["answer"] and "other.wav: " in out["answer"] and b not in str(out["used"])


def test_scope_limits_the_files_summarised(lab, monkeypatch):
    client, tmp = lab
    a = seed(client, tmp, "first.wav")
    seed(client, tmp, "other.wav", text="The garden needs soil for the tomatoes.")
    use(monkeypatch, Spy())
    out = client.post("/api/answer", json={"question": "overview", "chunk_ids": [], "file_ids": [a]}).json()
    assert [u["file_id"] for u in out["used"]] == [a]


def test_llm_down_shows_the_stored_summary_or_a_clear_notice(lab, monkeypatch):
    client, tmp = lab
    a = seed(client, tmp, "first.wav")
    b = seed(client, tmp, "other.wav", text="The garden needs soil for the tomatoes.")
    lab_server._update(tmp / "files" / a, summary="Maria sends the budget report.")

    def down(self, s, u):
        raise summarize.SummaryError("down")
    monkeypatch.setattr(summarize.LocalLLM, "__call__", down)
    out = client.post("/api/answer", json={"question": "what is it about", "chunk_ids": [], "file_ids": [a]}).json()
    assert out["by"] == "extract" and out["answer"] == "Maria sends the budget report." and "not available" in out["message"]
    none = client.post("/api/answer", json={"question": "what is it about", "chunk_ids": [], "file_ids": [b]}).json()
    assert none["by"] == "none" and "No summary is available" in none["answer"] and none["evidence"] == "overview"


def test_abstention_wording_differs_for_weak_and_zero_hits(lab):
    client, tmp = lab
    seed(client, tmp)
    ids = [h["chunk_id"] for h in client.post("/api/ask", json={"question": "budget", "top_k": 3}).json()["hits"]]
    weak = client.post("/api/answer", json={"question": "tomatoes?", "chunk_ids": ids, "verdict": "INSUFFICIENT_EVIDENCE",
                                            "best_similarity": 0.13}).json()
    assert "No passage is similar enough (best 0.13)" in weak["answer"] and "not enough evidence" in weak["answer"]
    zero = client.post("/api/answer", json={"question": "tomatoes?", "chunk_ids": [], "verdict": "INSUFFICIENT_EVIDENCE"}).json()
    assert "No matching passage was found" in zero["answer"] and zero["used"] == [] and zero["by"] == "none"
    assert client.post("/api/answer", json={"question": "x", "chunk_ids": ["nope"]}).status_code == 404


def test_page_shows_the_neutral_summary_badge_and_no_old_wording(lab):
    html = lab[0].get("/").text
    assert "Answered from the recording summary" in html and "summary · " in html
    assert "the search found no matching passage" not in html
