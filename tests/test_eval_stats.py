"""hit@1 / nDCG@5 (hand-computed) and the bootstrap confidence intervals of the retrieval evaluation."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.evaluation import retrieval_eval, stats  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from meeting_rag.ingestion.pipeline import index_transcript  # noqa: E402


@pytest.fixture
def db():
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "t")
    m.upsert_recording("R1", "ORG", "s", 0, {})
    words = " ".join(f"w{i}" for i in range(60))
    index_transcript(m, "R1", "PLATFORM_NATIVE", words, words_per=20, overlap=5)
    yield m
    m.close()


def chunk_ids(m):
    return [r["chunk_id"] for r in m.conn.execute("SELECT chunk_id FROM chunks ORDER BY chunk_no")]


def fake_answer(ids):
    def fn(question, k):
        ev = [{"chunk_ids": [c], "excerpt": "w1"} for c in ids]
        return {"status": "EVIDENCE_FOUND" if ev else "INSUFFICIENT_EVIDENCE", "evidence": ev}
    return fn


def test_hit_at_1_and_ndcg_hand_computed(db):
    c = chunk_ids(db)
    queries = [{"query": "q1", "relevant": [c[0]]},              # rank 1 -> hit 1, nDCG 1
               {"query": "q2", "relevant": [c[2]]},              # rank 3 -> hit 0, nDCG (1/log2 4) / 1 = 0.5
               {"query": "q3", "relevant": [c[0], c[2]]}]        # ranks 1 and 3 -> DCG 1.5, ideal 1 + 1/log2(3)
    rep = retrieval_eval.evaluate(db.conn, queries, 5, fake_answer(c))
    pq = rep["per_query"]
    assert [e["hit_at_1"] for e in pq] == [1.0, 0.0, 1.0]
    assert pq[0]["ndcg_at_5"] == 1.0 and pq[1]["ndcg_at_5"] == pytest.approx(0.5)
    assert pq[2]["ndcg_at_5"] == pytest.approx(1.5 / (1 + 1 / math.log2(3)))
    assert rep["hit_at_1"] == round(2 / 3, 4)


def test_nothing_relevant_scores_zero_hit_and_ndcg(db):
    c = chunk_ids(db)
    rep = retrieval_eval.evaluate(db.conn, [{"query": "q", "relevant": [c[3]]}], 5, fake_answer(c[:2]))
    assert rep["hit_at_1"] == 0.0 and rep["ndcg_at_5"] == 0.0


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    values = [0.0, 1.0, 1.0, 0.5, 0.25, 1.0]
    first = stats.bootstrap_ci(values, seed=7)
    assert first == stats.bootstrap_ci(values, seed=7)
    mean, low, high = first
    assert mean == pytest.approx(sum(values) / len(values)) and low <= mean <= high


def test_bootstrap_ci_empty_input_gives_none():
    assert stats.bootstrap_ci([]) == (None, None, None)


def test_report_with_ci_reads_per_query_entries(db):
    c = chunk_ids(db)
    queries = [{"query": "q1", "relevant": [c[0]]}, {"query": "q2", "relevant": [c[2]]},
               {"query": "q3", "expect_abstain": True}]
    rep = retrieval_eval.evaluate(db.conn, queries, 5, fake_answer(c))
    ci = stats.report_with_ci(rep)
    assert set(ci) == {"recall_at_5", "mrr", "precision_at_3", "hit_at_1", "ndcg_at_5"}
    assert ci["hit_at_1"]["n"] == 2 and ci["hit_at_1"]["mean"] == 0.5
    assert ci["mrr"]["mean"] == pytest.approx((1 + 1 / 3) / 2)
    assert stats.report_with_ci({"per_query": []})["mrr"]["mean"] is None
