"""scripts/evaluate.py: metrics on hand-computed cases, family bootstrap, invariant, gate verdicts, no text in outputs.
Synthetic ids only; nothing reads a database or a transcript."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("experiment_evaluate", Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

SENTINEL = "SENTINEL-QUESTION-TEXT-do-not-leak"


def run(qid, evidence, **extra):
    return {"query_id": qid, "arm": "X", "evidence": [{"chunk_id": c, "recording_id": v, "rank": i} for i, (c, v) in enumerate(evidence, 1)],
            **extra}


def test_score_hand_computed_multi_video_case():
    gold = {"query_id": "q", "relevant_chunk_ids": ["c1", "c2"], "relevant_recording_ids": ["v1", "v2"]}
    s = ev.score(gold, run("q", [("c1", "v1"), ("x", "v3")]))
    assert s["recall5"] == 0.5 and s["hit1"] == 1 and s["mrr"] == 1.0 and s["hit20"] == 1
    assert s["video_coverage_at_5"] == 0.5 and s["video_coverage_at_10"] == 0.5 and s["all_videos_at_10"] == 0
    s = ev.score(gold, run("q", [("x", "v3"), ("y", "v3"), ("c2", "v2"), ("c1", "v1")]))
    assert s["recall5"] == 1.0 and s["hit1"] == 0 and s["mrr"] == pytest.approx(1 / 3)
    assert s["video_coverage_at_5"] == 1.0 and s["all_videos_at_10"] == 1


def test_coverage_counts_unique_videos_and_respects_k():
    gold = {"query_id": "q", "relevant_chunk_ids": ["c6"], "relevant_recording_ids": ["v1", "v2"]}
    evidence = [(f"a{i}", "v1") for i in range(5)] + [("c6", "v2")]
    s = ev.score(gold, run("q", evidence))
    assert s["video_coverage_at_5"] == 0.5 and s["video_coverage_at_10"] == 1.0       # v2 sits at rank 6
    assert s["recall5"] == 0.0 and s["mrr"] == pytest.approx(1 / 6) and s["hit20"] == 1


def test_no_evidence_query_keeps_none_and_scores_abstention():
    gold = {"query_id": "q", "expects_abstain": True, "relevant_chunk_ids": [], "relevant_recording_ids": []}
    confident = ev.score(gold, run("q", [("c", "v")], answer_abstained=False))
    assert confident["recall5"] is None and confident["mrr"] is None and confident["video_coverage_at_10"] is None
    assert confident["false_certainty"] == 1 and confident["abstain_correct"] == 0
    abstained = ev.score(gold, run("q", [], answer_abstained=True))
    assert abstained["false_certainty"] == 0 and abstained["abstain_correct"] == 1
    unknown = ev.score(gold, run("q", []))                       # run carries no answer_abstained: undefined, not zero
    assert unknown["false_certainty"] is None and unknown["abstain_correct"] is None


def test_over_abstention_on_answerable_question():
    gold = {"query_id": "q", "relevant_chunk_ids": ["c"], "relevant_recording_ids": ["v"]}
    s = ev.score(gold, run("q", [("c", "v")], answer_abstained=True))
    assert s["over_abstention"] == 1 and s["abstain_correct"] == 0 and s["false_certainty"] is None


def test_all_videos_is_none_when_more_than_k_relevant_videos():
    videos = [f"v{i}" for i in range(11)]
    gold = {"query_id": "q", "relevant_chunk_ids": ["c0"], "relevant_recording_ids": videos}
    s = ev.score(gold, run("q", [(f"c{i}", v) for i, v in enumerate(videos)]))
    assert s["all_videos_at_10"] is None and s["video_coverage_at_10"] == pytest.approx(10 / 11)
    agg = ev.macro({"q": s})
    assert agg["all_videos_at_10"] == {"mean": None, "n": 0}


def test_evidence_is_sorted_by_rank_and_deduplicated():
    gold = {"query_id": "q", "relevant_chunk_ids": ["c1"], "relevant_recording_ids": ["v1"]}
    shuffled = {"query_id": "q", "evidence": [{"chunk_id": "x", "recording_id": "v9", "rank": 2},
                                              {"chunk_id": "c1", "recording_id": "v1", "rank": 1},
                                              {"chunk_id": "c1", "recording_id": "v1", "rank": 3}]}
    s = ev.score(gold, shuffled)
    assert s["hit1"] == 1 and s["mrr"] == 1.0
    with pytest.raises(ValueError):
        ev.score(gold, {"query_id": "q", "evidence": [{"chunk_id": "c"}]})


def test_l1_shortlist_is_a_separate_diagnostic_from_final_coverage():
    gold = {"query_id": "q", "relevant_chunk_ids": ["c1"], "relevant_recording_ids": ["v1", "v2"]}
    s = ev.score(gold, run("q", [("c1", "v1")], l1_shortlist=["v2", "v7"]))
    assert s["l1_video_hit_at_k"] == 1 and s["l1_video_coverage"] == 0.5
    assert s["video_coverage_at_10"] == 0.5                       # final evidence only has v1
    assert ev.score(gold, run("q", [("c1", "v1")]))["l1_video_hit_at_k"] is None       # key absent -> undefined
    dicts = ev.score(gold, run("q", [], l1_shortlist=[{"recording_id": "v1"}]))
    assert dicts["l1_video_hit_at_k"] == 1


def test_bootstrap_resamples_families_not_queries():
    family = {f"q{i}": ("F1" if i < 5 else "F2") for i in range(10)}
    diffs = {q: (1.0 if family[q] == "F1" else 0.0) for q in family}      # perfectly correlated inside a family
    clustered = ev.paired_bootstrap(diffs, family, trials=2000, seed=42)
    per_query = ev.paired_bootstrap(diffs, {q: q for q in diffs}, trials=2000, seed=42)
    assert clustered["n_families"] == 2 and per_query["n_families"] == 10
    assert clustered["mean_delta"] == 0.5 == per_query["mean_delta"]
    assert (clustered["ci_low"], clustered["ci_high"]) == (0.0, 1.0)      # two families can only give 0, .5 or 1
    assert per_query["ci_high"] - per_query["ci_low"] < 1.0
    assert ev.paired_bootstrap(diffs, family, trials=2000, seed=42) == clustered       # deterministic
    assert ev.paired_bootstrap({}, {}) is None


def test_bootstrap_without_variation_gives_a_degenerate_interval():
    b = ev.paired_bootstrap({"a": 0.2, "b": 0.2, "c": 0.2}, {}, trials=500)
    assert b["ci_low"] == pytest.approx(0.2) and b["ci_high"] == pytest.approx(0.2)


def test_invariant_detects_a_dropped_l0_candidate():
    ok = {"A": {"q": {"candidate_chunk_ids_l0": ["c1", "c2"]}},
          "B": {"q": {"candidate_chunk_ids_l0": ["c1", "c2"], "candidate_chunk_ids_union": ["c1", "c2", "c9"]}}}
    assert ev.check_invariant(ok) == []
    own = {"A": {"q": {}}, "B": {"q": {"candidate_chunk_ids_l0": ["c1", "c2"], "candidate_chunk_ids_union": ["c1"]}}}
    assert ev.check_invariant(own) == ["q"]
    vs_a = {"A": {"q": {"candidate_chunk_ids_l0": ["c1", "c2"]}},                  # the reference evaluator missed this case
            "B": {"q": {"candidate_chunk_ids_l0": ["c1"], "candidate_chunk_ids_union": ["c1", "c3"]}}}
    assert ev.check_invariant(vs_a) == ["q"]


def metrics(**kw):
    base = {k: {"mean": None, "n": 0} for k in ev.ALL_METRICS}
    for k, v in kw.items():
        base[k] = {"mean": v, "n": 5}
    return base


def both(recall5, hit1, mrr, fc, **hist):
    """Macro metrics with the protocol values and (unless overridden) identical historical values."""
    h = {"hit5": recall5, "hist_recall5": recall5, "hist_hit1": hit1, "hist_mrr": mrr, "hist_false_confidence": fc}
    h.update(hist)
    return metrics(recall5=recall5, hit1=hit1, mrr=mrr, false_certainty=fc, **h)


def test_gate2_verdicts():
    a = both(0.80, 0.70, 0.75, 0.2)
    rows, verdict = ev.gate2(a, both(0.78, 0.69, 0.73, 0.2))
    assert verdict == "PASS"                                          # exactly -2 points / -0.02 is allowed
    assert ev.gate2(a, both(0.77, 0.70, 0.75, 0.2))[1] == "FAIL"      # recall -3 points
    assert ev.gate2(a, both(0.80, 0.70, 0.72, 0.2))[1] == "FAIL"      # MRR -0.03
    assert ev.gate2(a, both(0.80, 0.70, 0.75, 0.3))[1] == "FAIL"      # false certainty went up
    nofc = metrics(recall5=0.8, hit1=0.7, mrr=0.7, hit5=0.8, hist_recall5=0.8, hist_hit1=0.7, hist_mrr=0.7)
    assert ev.gate2(nofc, nofc)[1] == "INCONCLUSIVE"                  # no no-evidence question: false certainty undefined


def test_gate2_needs_both_protocol_and_historical_definitions_to_pass():
    a = both(0.80, 0.70, 0.75, 0.2)
    protocol_ok_hist_bad = both(0.80, 0.70, 0.75, 0.2, hit5=0.70)             # historical hit@5 fell 10 points
    rows, verdict = ev.gate2(a, protocol_ok_hist_bad)
    assert verdict == "FAIL" and ev.gate2_by_definition(rows) == {"protocol": "PASS", "historical": "FAIL"}
    hist_ok_protocol_bad = both(0.70, 0.70, 0.75, 0.2, hit5=0.80, hist_recall5=0.80)
    rows, verdict = ev.gate2(a, hist_ok_protocol_bad)
    assert verdict == "FAIL" and ev.gate2_by_definition(rows) == {"protocol": "FAIL", "historical": "PASS"}
    rows, verdict = ev.gate2(a, both(0.80, 0.70, 0.75, 0.2, hist_false_confidence=0.4))
    assert verdict == "FAIL"                                                   # historical false confidence rose


def test_historical_hit5_vs_protocol_recall5_with_overlapping_gold_chunks():
    """A `contains` label resolving to 4 overlapping chunks: one hit in the top 5 is a historical hit, recall5 = 1/4."""
    gold = {"query_id": "q", "relevant_chunk_ids": ["g1", "g2", "g3", "g4"], "relevant_recording_ids": ["v1"]}
    s = ev.score(gold, run("q", [("x", "v9"), ("g2", "v1"), ("y", "v9")], answer_abstained=False))
    assert s["recall5"] == 0.25 and s["hit5"] == 1 and s["recall3_any"] == 1
    assert s["hist_recall5"] == 0.25 and s["hist_recall3"] == 0.25          # retrieval_eval: share of ALL relevant chunks
    assert s["hist_mrr"] == 0.5 and s["hist_hit1"] == 0 and s["hist_precision3"] == pytest.approx(1 / 3)
    late = ev.score(gold, run("q", [("x", "v9")] * 0 + [(f"n{i}", "v9") for i in range(4)] + [("g3", "v1")] * 1 + [("g4", "v1")]))
    assert late["hit5"] == 1 and late["recall3_any"] == 0 and late["hist_recall5"] == 0.25


def test_historical_metrics_rank_a_merged_passage_as_one_result():
    gold = {"query_id": "q", "relevant_chunk_ids": ["g1", "g2"], "relevant_recording_ids": ["v1"]}
    merged = {"query_id": "q", "answer_abstained": False, "evidence": [
        {"chunk_id": "x", "recording_id": "v9", "rank": 1},
        {"chunk_id": "g1", "chunk_ids": ["g1", "g2"], "recording_id": "v1", "rank": 2}]}
    s = ev.score(gold, merged)
    assert s["hist_recall3"] == 1.0 and s["hist_recall5"] == 1.0 and s["hist_mrr"] == 0.5 and s["hist_precision3"] == 0.5
    assert s["recall5"] == 0.5                                              # protocol view counts the representative chunk only
    only_ids = ev.score(gold, {"query_id": "q", "evidence": [{"chunk_ids": ["g1", "g2"], "recording_id": "v1"}]})
    assert only_ids["hist_hit1"] == 1 and only_ids["hit1"] == 1


def test_historical_confidence_and_abstention_use_answer_abstained_and_top_strength():
    ans = {"query_id": "q", "relevant_chunk_ids": ["g"], "relevant_recording_ids": ["v"]}
    none = {"query_id": "n", "expects_abstain": True, "relevant_chunk_ids": [], "relevant_recording_ids": []}
    strong = ev.score(ans, run("q", [("g", "v")], answer_abstained=False, top_strength="strong"))
    assert strong["hist_confident_recall"] == 1 and strong["hist_abstention_correctness"] == 1
    weak = ev.score(ans, run("q", [("g", "v")], answer_abstained=False, top_strength="weak"))      # PARTIAL: not confident
    assert weak["hist_confident_recall"] == 0 and weak["hist_abstention_correctness"] == 1
    assert ev.score(ans, run("q", [("g", "v")], answer_abstained=False))["hist_confident_recall"] == 1   # no strength: confident
    wrong = ev.score(ans, run("q", [("x", "v")], answer_abstained=False, top_strength="strong"))
    assert wrong["hist_confident_recall"] == 0                                # confident but no relevant passage
    assert ev.score(ans, run("q", [("g", "v")]))["hist_confident_recall"] is None
    assert ev.score(none, run("n", [("x", "v")], answer_abstained=False, top_strength="strong"))["hist_false_confidence"] == 1
    assert ev.score(none, run("n", [("x", "v")], answer_abstained=False, top_strength="weak"))["hist_false_confidence"] == 0
    abst = ev.score(none, run("n", [], answer_abstained=True))
    assert abst["hist_false_confidence"] == 0 and abst["hist_abstention_correctness"] == 1
    assert ev.score(none, run("n", []))["hist_false_confidence"] is None


def test_gate3_verdicts():
    boot = lambda d, lo, hi: {"mean_delta": d, "ci_low": lo, "ci_high": hi}          # noqa: E731
    assert ev.gate3(boot(0.08, 0.02, 0.14)) == "PASS"
    assert ev.gate3(boot(0.08, -0.02, 0.18)) == "INCONCLUSIVE"        # big point estimate, CI crosses zero
    assert ev.gate3(boot(0.03, -0.01, 0.04)) == "FAIL"                # whole CI below the +5 target
    assert ev.gate3(boot(0.03, -0.05, 0.10)) == "INCONCLUSIVE"
    assert ev.gate3(None) == "INCONCLUSIVE"


# ---------------------------------------------------------------------------------------------- end to end
def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def make_files(tmp_path, b_union_ok=True):
    gold, a, ap, b = [], [], [], []
    for i in range(1, 7):
        cat = "multi_meeting_discovery" if i <= 4 else "no_evidence"
        if cat == "no_evidence":
            gold.append({"query_id": f"q{i}", "category": cat, "expects_abstain": True, "relevant_chunk_ids": [],
                         "relevant_recording_ids": [], "family_id": f"F{i}", "text": SENTINEL})
            for rows, abst in ((a, False), (ap, False), (b, True)):
                rows.append({"query_id": f"q{i}", "evidence": [], "answer_abstained": abst, "answer_text": SENTINEL})
            continue
        gold.append({"query_id": f"q{i}", "category": cat, "expects_abstain": False, "relevant_chunk_ids": [f"c{i}a", f"c{i}b"],
                     "relevant_recording_ids": [f"v{i}a", f"v{i}b"], "family_id": f"F{i}", "text": SENTINEL})
        first = (f"c{i}a", f"v{i}a")
        second = (f"c{i}b", f"v{i}b")
        a.append(run(f"q{i}", [first], answer_abstained=False, candidate_chunk_ids_l0=[first[0]], answer_text=SENTINEL))
        ap.append(run(f"q{i}", [first], answer_abstained=False))
        union = [first[0], second[0]] if b_union_ok else [second[0]]
        b.append(run(f"q{i}", [first, second], answer_abstained=False, candidate_chunk_ids_l0=[first[0]],
                     candidate_chunk_ids_union=union, l1_shortlist=[f"v{i}b"]))
    return [write_jsonl(tmp_path / n, rows) for n, rows in (("g.jsonl", gold), ("a.jsonl", a), ("p.jsonl", ap), ("b.jsonl", b))]


def test_end_to_end_outputs_numbers_only_and_gates(tmp_path, capsys):
    g, a, p, b = make_files(tmp_path)
    out_json, out_csv = tmp_path / "m.json", tmp_path / "wl.csv"
    code = ev.main([g, a, p, b, "--out-json", str(out_json), "--out-csv", str(out_csv), "--draws", "500"])
    printed = capsys.readouterr().out
    assert code == 0
    assert "decision support, exploratory when n < 60" in printed and "EXPLORATORY" in printed
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["n_queries"] == 6 and data["arms"]["A"]["video_coverage_at_10"] == {"mean": 0.5, "n": 4}
    assert data["arms"]["B"]["video_coverage_at_10"]["mean"] == 1.0 and data["arms"]["B"]["recall5"]["mean"] == 1.0
    assert data["arms"]["A"]["false_certainty"] == {"mean": 1.0, "n": 2} and data["arms"]["B"]["false_certainty"]["mean"] == 0.0
    assert data["arms"]["B"]["l1_video_hit_at_k"] == {"mean": 1.0, "n": 4}
    assert data["per_category"]["no_evidence"]["n_queries"] == 2 and data["per_category"]["multi_meeting_discovery"]["n_queries"] == 4
    boot = data["bootstrap"]["B-A+"]["video_coverage_at_10"]
    assert boot["mean_delta"] == 0.5 and boot["n_families"] == 4 and boot["draws"] == 500
    assert data["bootstrap"]["B-A+"]["video_coverage_at_10_wins_losses_ties"] == [4, 0, 0]
    assert data["gates"]["gate3_value_B_vs_Aplus"]["verdict_video_coverage_at_10"] == "PASS"
    assert data["gates"]["gate2_non_regression_B_vs_A"]["verdict"] == "PASS"
    assert data["invariant"]["violations"] == 0
    assert data["historical_definition_label"] == "historical definition (comparable with cli eval)"
    assert data["arms"]["B"]["hit5"] == {"mean": 1.0, "n": 4} and data["arms"]["A"]["hist_false_confidence"] == {"mean": 1.0, "n": 2}
    assert data["gates"]["gate2_non_regression_B_vs_A"]["verdict_by_definition"] == {"protocol": "PASS", "historical": "PASS"}
    assert "historical definition (comparable with cli eval)" in printed and "[hist]" in printed
    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert {r["outcome"] for r in rows} <= {"win", "loss", "tie", "n/a"}
    assert {r["comparison"] for r in rows} == {"B-A+", "B-A", "A+-A"}
    assert any(r["query_id"] == "q5" and r["metric"] == "recall5" and r["outcome"] == "n/a" for r in rows)
    for text in (printed, out_json.read_text(encoding="utf-8"), out_csv.read_text(encoding="utf-8")):
        assert SENTINEL not in text


def test_invariant_violation_gives_exit_1_and_gate2_fail(tmp_path, capsys):
    g, a, p, b = make_files(tmp_path, b_union_ok=False)
    out_json = tmp_path / "m.json"
    assert ev.main([g, a, p, b, "--out-json", str(out_json), "--draws", "100"]) == 1
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["invariant"]["violations"] == 4 and data["gates"]["gate2_non_regression_B_vs_A"]["verdict"] == "FAIL"
    assert "violations=4" in capsys.readouterr().out


def test_aplus_budget_arm_is_compared_with_b(tmp_path):
    g, a, p, b = make_files(tmp_path)
    out_json = tmp_path / "m.json"
    assert ev.main([g, a, p, b, "--aplus-budget", p, "--out-json", str(out_json), "--draws", "100"]) == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "A+budget" in data["arms"] and "B-A+budget" in data["bootstrap"]


def test_mismatched_ids_and_bad_input_exit_2(tmp_path, capsys):
    g, a, p, b = make_files(tmp_path)
    rows = [json.loads(x) for x in Path(b).read_text(encoding="utf-8").splitlines()][:-1]
    write_jsonl(Path(b), rows)
    assert ev.main([g, a, p, b]) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n", encoding="utf-8")
    assert ev.main([g, a, p, str(bad)]) == 2
    dup = tmp_path / "dup.jsonl"
    write_jsonl(dup, [{"query_id": "x"}, {"query_id": "x"}])
    with pytest.raises(ValueError):
        ev.read_jsonl(dup)
    assert "error" in capsys.readouterr().err


def test_gate3_falls_back_to_queries_with_two_gold_videos_when_no_categories():
    gold = {"q1": {"query_id": "q1", "relevant_chunk_ids": ["c1"], "relevant_recording_ids": ["v1", "v2"]},
            "q2": {"query_id": "q2", "relevant_chunk_ids": ["c2"], "relevant_recording_ids": ["v3"]}}
    runs = {n: {"q1": run("q1", [("c1", "v1"), ("d", "v2")] if n == "B" else [("c1", "v1")]), "q2": run("q2", [("c2", "v3")])}
            for n in ("A", "A+", "B")}
    summary, _ = ev.evaluate_all(gold, runs, trials=200)
    g3 = summary["gates"]["gate3_value_B_vs_Aplus"]
    assert g3["subset_basis"] == "gold_videos>=2" and g3["subset_n_queries"] == 1


def test_historical_metrics_match_retrieval_eval_on_the_same_synthetic_answers():
    """Parity with the cli-eval implementation (evaluation/retrieval_eval.evaluate), using chunk-id labels."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from meeting_rag.evaluation import retrieval_eval
    from meeting_rag.storage.manifest import Manifest
    cases = [
        (["g1", "g2", "g3"], [["x"], ["g1", "g2"], ["g3"]], "EVIDENCE_FOUND"),
        (["g1", "g2"], [["x"], ["y"], ["z"], ["w"], ["v"], ["g2"]], "PARTIAL"),
        (["g1"], [["g1"]], "EVIDENCE_FOUND"),
        (["g1"], [], "INSUFFICIENT_EVIDENCE"),
    ]
    results = {f"question {i}": {"status": st, "evidence": [{"chunk_ids": ids, "excerpt": "e", "recording_id": "v"} for ids in ev_]}
               for i, (_, ev_, st) in enumerate(cases)}
    queries = [{"query": f"question {i}", "relevant": g, "expect_abstain": False} for i, (g, _, _) in enumerate(cases)]
    m = Manifest(":memory:")
    report = retrieval_eval.evaluate(m.conn, queries, answer_fn=lambda q, k: results[q])
    m.close()
    macro_rows = {}
    for i, (g, ev_, st) in enumerate(cases):
        gold = {"query_id": f"q{i}", "relevant_chunk_ids": g, "relevant_recording_ids": ["v"]}
        run_ = {"query_id": f"q{i}", "answer_abstained": st == "INSUFFICIENT_EVIDENCE",
                "top_strength": "weak" if st == "PARTIAL" else "strong",
                "evidence": [{"chunk_ids": ids, "chunk_id": ids[0], "recording_id": "v", "rank": r} for r, ids in enumerate(ev_, 1)]}
        macro_rows[f"q{i}"] = ev.score(gold, run_)
    agg = ev.macro(macro_rows)
    assert agg["hist_recall5"]["mean"] == pytest.approx(report["recall_at_5"], abs=1e-4)
    assert agg["hist_recall3"]["mean"] == pytest.approx(report["recall_at_3"], abs=1e-4)
    assert agg["hist_mrr"]["mean"] == pytest.approx(report["mrr"], abs=1e-4)
    assert agg["hist_hit1"]["mean"] == pytest.approx(report["hit_at_1"], abs=1e-4)
    assert agg["hist_precision3"]["mean"] == pytest.approx(report["precision_at_3"], abs=1e-4)
    assert agg["hist_confident_recall"]["mean"] == pytest.approx(report["confident_recall"], abs=1e-4)
    assert agg["hist_abstention_correctness"]["mean"] == pytest.approx(report["abstention_correctness"], abs=1e-4)


def test_historical_metrics_use_passages_and_protocol_metrics_use_evidence():
    gold = {"query_id": "q", "relevant_chunk_ids": ["g1", "g2"], "relevant_recording_ids": ["v1", "v2"]}
    record = {"query_id": "q", "answer_abstained": False,
              "passages": [{"rank": 1, "recording_id": "v1", "chunk_ids": ["g1", "n1"], "strength": "strong"},
                           {"rank": 2, "recording_id": "v9", "chunk_ids": ["n2"], "strength": "weak"}],
              # diversified final evidence: a different order and different content
              "evidence": [{"chunk_id": "n3", "recording_id": "v9", "rank": 1}, {"chunk_id": "g2", "recording_id": "v2", "rank": 2}]}
    s = ev.score(gold, record)
    assert s["hist_hit1"] == 1 and s["hist_mrr"] == 1.0 and s["hist_recall5"] == 0.5 and s["hit5"] == 1      # from passages
    assert s["hit1"] == 0 and s["mrr"] == 0.5 and s["recall5"] == 0.5                                           # from evidence
    assert s["video_coverage_at_10"] == 0.5                                                                      # v2 only, from evidence


def test_abstained_strict_drives_historical_abstention_but_answer_abstained_drives_confidence():
    ans = {"query_id": "q", "relevant_chunk_ids": ["g"], "relevant_recording_ids": ["v"]}
    partial = run("q", [("g", "v")], answer_abstained=True, abstained_strict=False)         # PARTIAL: status != EVIDENCE_FOUND
    s = ev.score(ans, partial)
    assert s["hist_abstention_correctness"] == 1 and s["hist_confident_recall"] == 0 and s["abstain_correct"] == 0
    none = {"query_id": "n", "expects_abstain": True, "relevant_chunk_ids": [], "relevant_recording_ids": []}
    s = ev.score(none, run("n", [("x", "v")], answer_abstained=True, abstained_strict=False))
    assert s["hist_abstention_correctness"] == 0 and s["hist_false_confidence"] == 0       # weak evidence is not false confidence
    s = ev.score(none, run("n", [("x", "v")], answer_abstained=False, abstained_strict=False))
    assert s["hist_false_confidence"] == 1


def test_records_without_passages_fall_back_with_a_warning():
    gold = {"q": {"query_id": "q", "relevant_chunk_ids": ["c"], "relevant_recording_ids": ["v"]}}
    old = {"q": run("q", [("c", "v")], answer_abstained=False)}
    new = {"q": run("q", [("c", "v")], answer_abstained=False, abstained_strict=False,
                    passages=[{"rank": 1, "recording_id": "v", "chunk_ids": ["c"], "strength": "strong"}])}
    summary, _ = ev.evaluate_all(gold, {"A": new, "A+": old, "B": old}, trials=50)
    assert any(w.startswith("A+:") and "no `passages`" in w for w in summary["warnings"])
    assert not any(w.startswith("A:") and "no `passages`" in w for w in summary["warnings"])
    assert summary["arms"]["A+"]["hit5"]["mean"] == 1.0                      # fallback still computes from evidence
