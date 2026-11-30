"""Recall@3 / MRR and hybrid-compatible citation checks of the retrieval evaluation (hand-computed values)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.evaluation import retrieval_eval  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from meeting_rag.ingestion.pipeline import index_transcript  # noqa: E402


@pytest.fixture
def db():
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "t")
    m.upsert_recording("R1", "ORG", "s", 0, {})
    words = " ".join(f"w{i}" for i in range(60))
    index_transcript(m, "R1", "PLATFORM_NATIVE", words, words_per=20, overlap=5)       # chunks: 0-19, 15-34, 30-49, 45-59
    yield m
    m.close()


def chunk_ids(m):
    return [r["chunk_id"] for r in m.conn.execute("SELECT chunk_id FROM chunks ORDER BY chunk_no")]


def fake_answer(ids):
    def fn(question, k):
        ev = [{"chunk_ids": [c], "excerpt": "w1"} for c in ids]
        return {"status": "EVIDENCE_FOUND" if ev else "INSUFFICIENT_EVIDENCE", "evidence": ev}
    return fn


def test_mrr_recall3_recall5_hand_computed(db):
    c = chunk_ids(db)
    queries = [{"query": "q1", "relevant": [c[2]]},                    # relevant ranked 3rd  -> RR 1/3, R@3 1, R@5 1
               {"query": "q2", "relevant": [c[3]]},                    # relevant ranked 4th  -> RR 1/4, R@3 0, R@5 1
               {"query": "q3", "relevant": [c[0], c[1]]}]              # ranked 1st and 2nd   -> RR 1,   R@3 1, R@5 1
    rep = retrieval_eval.evaluate(db.conn, queries, 5, fake_answer(c))
    assert rep["mrr"] == round((1 / 3 + 1 / 4 + 1) / 3, 4)
    assert rep["recall_at_3"] == round((1 + 0 + 1) / 3, 4) and rep["recall_at_5"] == 1.0
    assert rep["per_query"][1]["reciprocal_rank"] == 0.25


def test_nothing_relevant_returned_scores_zero(db):
    c = chunk_ids(db)
    rep = retrieval_eval.evaluate(db.conn, [{"query": "q", "relevant": [c[3]]}], 5, fake_answer(c[:2]))
    assert rep["mrr"] == 0.0 and rep["recall_at_3"] == 0.0 and rep["recall_at_5"] == 0.0


def test_default_answer_function_is_the_keyword_rag(db):
    rep = retrieval_eval.evaluate(db.conn, [{"query": "zzz unknownterm", "expect_abstain": True}])
    assert rep["abstention_correctness"] == 1.0 and rep["mrr"] is None


def test_merged_passage_cites_several_chunks_and_its_excerpt_may_span_them(db):
    c = chunk_ids(db)
    bodies = [r["body"] for r in db.conn.execute("SELECT body FROM chunks ORDER BY chunk_no")]
    span = " ".join(bodies[0].split()[-3:] + bodies[1].split()[5:8])           # contiguous words across two chunks
    flags = retrieval_eval._citation_flags(db.conn, [{"chunk_ids": [c[0], c[1]], "excerpt": span}])
    assert flags == [True]


def test_invented_excerpt_or_missing_chunk_is_not_a_valid_citation(db):
    c = chunk_ids(db)
    flags = retrieval_eval._citation_flags(db.conn, [
        {"chunk_ids": [c[0]], "excerpt": "w1 w3"},                             # words not contiguous in the stored text
        {"chunk_ids": ["nope"], "excerpt": "w1"},
        {"chunk_ids": [], "excerpt": "w1"},
        {"chunk_ids": [c[0]], "excerpt": ""},
        {"chunk_id": c[0], "excerpt": "w1 w2"}])                               # legacy keyword shape still accepted
    assert flags == [False, False, False, False, True]


def test_a_merged_passage_is_ranked_as_one_result_not_chunk_by_chunk(db):
    """The relevant chunk is the LAST chunk of the first (merged) passage: reciprocal rank must be 1, not 1/3."""
    c = chunk_ids(db)

    def fn(question, k):
        return {"status": "EVIDENCE_FOUND", "evidence": [{"chunk_ids": [c[0], c[1], c[2]], "excerpt": "w1"},
                                                          {"chunk_ids": [c[3]], "excerpt": "w1"}]}
    rep = retrieval_eval.evaluate(db.conn, [{"query": "q", "relevant": [c[2]]}], 5, fn)
    assert rep["mrr"] == 1.0 and rep["precision_at_3"] == 0.5 and rep["recall_at_3"] == 1.0
    assert rep["per_query"][0]["returned"] == 2                    # two passages, not four chunks


def test_confidence_metrics_count_only_evidence_found(db):
    c = chunk_ids(db)
    answers = iter(["EVIDENCE_FOUND", "PARTIAL", "EVIDENCE_FOUND", "INSUFFICIENT_EVIDENCE", "PARTIAL"])

    def fn(question, k):
        status = next(answers)
        return {"status": status, "evidence": [{"chunk_ids": [c[0]], "excerpt": "w1"}] if status != "INSUFFICIENT_EVIDENCE" else []}
    queries = [{"query": "a", "relevant": [c[0]]}, {"query": "b", "relevant": [c[0]]},        # answerable: FOUND, PARTIAL
               {"query": "c", "expect_abstain": True}, {"query": "d", "expect_abstain": True},   # no-answer: FOUND (bad), INSUFFICIENT
               {"query": "e", "expect_abstain": True}]                                            # no-answer: PARTIAL (not certain)
    rep = retrieval_eval.evaluate(db.conn, queries, 5, fn)
    assert rep["confident_recall"] == 0.5 and rep["false_confidence"] == round(1 / 3, 4)
    assert rep["abstention_correctness"] == 0.6          # a, b (answerable, shown) and d (abstained) are right; c and e are not
