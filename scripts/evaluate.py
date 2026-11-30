#!/usr/bin/env python3
"""Offline paired retrieval evaluation for the global-search controlled experiment (protocol sections 7, 8, 11).

  python scripts/evaluate.py gold.jsonl A.jsonl Aplus.jsonl B.jsonl [--aplus-budget runs.jsonl]
                             [--out-json metrics.json] [--out-csv win_loss.csv]

Standard library only. Reads IDS only (query ids, chunk ids, recording ids): it never opens a database and never
prints a question, an excerpt or a title. Output is DECISION SUPPORT, exploratory when n < 60.

Started from the reference evaluator of protocol section 11.2; the defects fixed relative to it are listed in
docs/experiments/evaluation_howto.md ("Fixes to the reference evaluator").
"""
import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path

ARMS = ("A", "A+", "B")
BUDGET_ARM = "A+budget"
RETRIEVAL_METRICS = ("recall5", "hit1", "mrr", "hit20", "video_coverage_at_5", "video_coverage_at_10",
                     "all_videos_at_10")
# Historical definition (comparable with `cli eval`, evaluation/retrieval_eval.py): per PASSAGE (an evidence item that cites
# several chunks is ONE result), recall = share of the relevant chunks found in the top passages. hit5 / recall3_any are the
# "any relevant passage" readings (the protocol's recall5 is a share of ALL gold chunks, so it reads lower by construction
# when `contains` labels resolve to several overlapping chunks).
HIST_METRICS = ("hit5", "recall3_any", "hist_recall3", "hist_recall5", "hist_mrr", "hist_hit1", "hist_precision3",
                "hist_confident_recall", "hist_false_confidence", "hist_abstention_correctness")
HIST_LABEL = "historical definition (comparable with cli eval)"
ALL_METRICS = RETRIEVAL_METRICS + ("abstain_correct", "false_certainty", "over_abstention",
                                   "l1_video_hit_at_k", "l1_video_coverage") + HIST_METRICS
BOOT_METRICS = ("video_coverage_at_10", "recall5", "hit1", "mrr", "hit5", "hist_recall5", "hist_hit1", "hist_mrr")
COMPARISONS = (("B", "A+"), ("B", "A"), ("A+", "A"))           # (new, base): delta = new - base
GATE3_CATEGORIES = ("multi_video_discovery", "multi_meeting_discovery", "topic_over_time", "temporal_change")
NON_REGRESSION_POINTS = 0.02          # recall@5, hit@1 (2 absolute points) and MRR (0.02 absolute)
GATE3_TARGET = 0.05                   # +5 absolute points
EXPLORATORY_BELOW = 60
EPS = 1e-9


# --------------------------------------------------------------------------------------------- input
def read_jsonl(path):
    """{query_id: row}. UTF-8 explicit (the reference used the platform default, cp1252 on Windows)."""
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}: line {n} is not valid JSON ({exc.__class__.__name__})") from None
        if not isinstance(row, dict) or "query_id" not in row:
            raise ValueError(f"{path}: line {n} has no query_id")
        rows.append(row)
    result = {r["query_id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate query IDs in {path}")
    return result


def ranked_evidence(run):
    """[(chunk_id, recording_id)] best first. Sorted by `rank` when every item has one (the reference trusted list
    order), validated, and de-duplicated by chunk_id keeping the best position (a repeated chunk must not take two ranks)."""
    items = run.get("evidence") or []
    for item in items:
        if not isinstance(item, dict) or "recording_id" not in item or not (item.get("chunk_id") or item.get("chunk_ids")):
            raise ValueError(f"query {run.get('query_id')!r}: an evidence item lacks chunk_id/recording_id")
    if items and all(isinstance(i.get("rank"), (int, float)) for i in items):
        items = [i for _, i in sorted(enumerate(items), key=lambda p: (p[1]["rank"], p[0]))]
    seen, out = set(), []
    for item in items:
        cid = item.get("chunk_id") or item["chunk_ids"][0]
        if cid not in seen:
            seen.add(cid)
            out.append((cid, item["recording_id"]))
    return out


def passages(run):
    """One set of cited chunk ids per passage, best first, NOT de-duplicated: as retrieval_eval._passages (a merged passage
    cites several chunks and is ranked as a unit). Uses the run's `passages` key ([{rank, recording_id, chunk_ids,
    strength}], the pre-diversification ranking cli eval sees); older runs without it fall back to `evidence` (the caller
    reports that as a warning)."""
    items = run["passages"] if run.get("passages") is not None else (run.get("evidence") or [])
    for item in items:
        if not isinstance(item, dict) or not (item.get("chunk_id") or item.get("chunk_ids")):
            raise ValueError(f"query {run.get('query_id')!r}: a passage lacks chunk_id/chunk_ids")
    if items and all(isinstance(i.get("rank"), (int, float)) for i in items):
        items = [i for _, i in sorted(enumerate(items), key=lambda p: (p[1]["rank"], p[0]))]
    return [set(i.get("chunk_ids") or [i["chunk_id"]]) for i in items]


def is_confident(run):
    """retrieval_eval's status == EVIDENCE_FOUND, rebuilt from the run: not abstained and, when the runner supplies
    `top_strength`, that strength is "strong" (PARTIAL = weak evidence is NOT a claim of certainty). None when the run
    has no `answer_abstained`."""
    abstained = run.get("answer_abstained")
    if abstained is None:
        return None
    if abstained:
        return False
    strength = run.get("top_strength")
    return True if strength is None else str(strength).lower() == "strong"


def _shortlist_ids(run):
    """Recording ids of the diagnostic L1 shortlist (strings or {recording_id: ...}); None when the key is absent."""
    if "l1_shortlist" not in run or run["l1_shortlist"] is None:
        return None
    return [x["recording_id"] if isinstance(x, dict) else x for x in run["l1_shortlist"]]


# --------------------------------------------------------------------------------------------- metrics
def score(gold, run):
    """Per-query metrics. None = undefined (never zero)."""
    ranked = ranked_evidence(run)
    chunk_ids = [c for c, _ in ranked]
    video_ids = [v for _, v in ranked]
    expects_abstain = bool(gold.get("expects_abstain", False))
    gold_chunks = set(gold.get("relevant_chunk_ids") or [])
    gold_videos = set(gold.get("relevant_recording_ids") or [])
    out = dict.fromkeys(ALL_METRICS)

    if gold_chunks and not expects_abstain:
        first = next((i + 1 for i, cid in enumerate(chunk_ids) if cid in gold_chunks), None)
        out["recall5"] = len(gold_chunks.intersection(chunk_ids[:5])) / len(gold_chunks)
        out["hit1"] = int(bool(chunk_ids) and chunk_ids[0] in gold_chunks)
        out["mrr"] = 1 / first if first else 0.0
        out["hit20"] = int(bool(gold_chunks.intersection(chunk_ids[:20])))
    if gold_videos and not expects_abstain:
        out["video_coverage_at_5"] = len(gold_videos.intersection(video_ids[:5])) / len(gold_videos)
        out["video_coverage_at_10"] = len(gold_videos.intersection(video_ids[:10])) / len(gold_videos)
        # Structurally impossible with more than K relevant videos: undefined, not a failure.
        out["all_videos_at_10"] = int(gold_videos.issubset(set(video_ids[:10]))) if len(gold_videos) <= 10 else None

    abstained = run.get("answer_abstained")
    if abstained is not None:
        abstained = bool(abstained)
        out["abstain_correct"] = int(abstained == expects_abstain)
        if expects_abstain:
            out["false_certainty"] = int(not abstained)         # answered confidently with no evidence to support it
        else:
            out["over_abstention"] = int(abstained)             # refused a question that has an answer

    # ---- historical definitions (retrieval_eval.evaluate), per passage
    psg = passages(run)
    confident = is_confident(run)
    if gold_chunks and not expects_abstain:
        def found(ps):
            return gold_chunks & set().union(*ps) if ps else set()
        top3, top5 = psg[:3], psg[:5]
        first_p = next((r for r, ps in enumerate(psg, 1) if ps & gold_chunks), None)
        out["hit5"] = int(bool(found(top5)))
        out["recall3_any"] = int(bool(found(top3)))
        out["hist_recall3"] = len(found(top3)) / len(gold_chunks)
        out["hist_recall5"] = len(found(top5)) / len(gold_chunks)
        out["hist_mrr"] = 1 / first_p if first_p else 0.0
        out["hist_hit1"] = 1 if psg[:1] and psg[0] & gold_chunks else 0
        out["hist_precision3"] = sum(bool(ps & gold_chunks) for ps in top3) / len(top3) if top3 else 0.0
        if confident is not None:
            out["hist_confident_recall"] = int(confident and first_p is not None)
    if expects_abstain and confident is not None:
        out["hist_false_confidence"] = int(confident)
    strict = run.get("abstained_strict", run.get("answer_abstained"))      # cli eval: abstained = INSUFFICIENT_EVIDENCE only
    if strict is not None:
        out["hist_abstention_correctness"] = int(bool(strict) == expects_abstain)

    shortlist = _shortlist_ids(run)
    if shortlist is not None and gold_videos and not expects_abstain:
        out["l1_video_hit_at_k"] = int(bool(gold_videos.intersection(shortlist)))
        out["l1_video_coverage"] = len(gold_videos.intersection(shortlist)) / len(gold_videos)
    return out


def mean_defined(items):
    values = [x for x in items if x is not None]
    return statistics.mean(values) if values else None


def macro(scores, qids=None):
    """{metric: {"mean": float|None, "n": int}} over `qids` (default every query in `scores`)."""
    qids = list(scores) if qids is None else list(qids)
    result = {}
    for key in ALL_METRICS:
        values = [scores[q][key] for q in qids]
        result[key] = {"mean": mean_defined(values), "n": sum(v is not None for v in values)}
    return result


def false_certainty_rate(m):
    return m["false_certainty"]["mean"]


# --------------------------------------------------------------------------------------------- bootstrap
def paired_bootstrap(diffs, family, trials=10000, seed=42):
    """Cluster bootstrap of the mean paired difference. `diffs` {qid: delta} (undefined queries already left out),
    `family` {qid: family id}. Whole FAMILIES are resampled with replacement (a query is its own family when gold has no
    family_id); the statistic is total delta / total queries of the drawn families. 95% percentile interval."""
    groups = {}
    for qid in sorted(diffs):
        groups.setdefault(family.get(qid, qid), []).append(diffs[qid])
    if not groups:
        return None
    sums = [sum(v) for v in groups.values()]
    counts = [len(v) for v in groups.values()]
    n_fam = len(groups)
    rng = random.Random(seed)
    boot = []
    for _ in range(trials):
        pick = rng.choices(range(n_fam), k=n_fam)
        boot.append(sum(sums[i] for i in pick) / sum(counts[i] for i in pick))
    boot.sort()
    cut = int(0.025 * trials)
    return {"mean_delta": sum(sums) / sum(counts), "ci_low": boot[cut], "ci_high": boot[trials - 1 - cut],
            "n_queries": sum(counts), "n_families": n_fam, "draws": trials, "seed": seed}


def deltas(scores_new, scores_base, metric, qids=None):
    out = {}
    for q in (scores_new if qids is None else qids):
        a, b = scores_base[q][metric], scores_new[q][metric]
        if a is not None and b is not None:
            out[q] = b - a
    return out


def outcome(delta):
    if delta is None:
        return "n/a"
    return "win" if delta > EPS else "loss" if delta < -EPS else "tie"


# --------------------------------------------------------------------------------------------- invariant
def check_invariant(runs):
    """Protocol 3: every eligible L0 candidate of the locked baseline must be in B's pre-rerank union
    (set(A_ids) <= set(B_union_ids)). Also B's own l0 list must be inside its union (the reference checked only this).
    Returns the sorted list of violating query ids. Queries without the candidate keys are skipped (counted by the caller)."""
    bad = []
    for qid, b in runs["B"].items():
        union = set(b.get("candidate_chunk_ids_union") or [])
        own = set(b.get("candidate_chunk_ids_l0") or [])
        base = set(runs["A"].get(qid, {}).get("candidate_chunk_ids_l0") or [])
        if not own.issubset(union) or not base.issubset(union):
            bad.append(qid)
    return sorted(bad)


def invariant_coverage(runs):
    return sum(1 for b in runs["B"].values() if b.get("candidate_chunk_ids_union") is not None)


# --------------------------------------------------------------------------------------------- gates
GATE2_PROTOCOL = ("recall5", "hit1", "mrr")
GATE2_HISTORICAL = ("hit5", "hist_recall5", "hist_hit1", "hist_mrr")


def gate2(macro_a, macro_b):
    """B versus locked A on queries with relevant evidence: point estimates only (protocol 8). Checked twice, with the
    protocol definitions and with the historical ones (comparable with cli eval); the overall verdict is PASS only if
    BOTH sets pass. Rows are (metric, A, B, delta, verdict)."""
    rows = []
    for key in GATE2_PROTOCOL + ("false_certainty",) + GATE2_HISTORICAL + ("hist_false_confidence",):
        a, b = macro_a[key]["mean"], macro_b[key]["mean"]
        if a is None or b is None:
            rows.append((key, a, b, None, "INCONCLUSIVE"))
        elif key in ("false_certainty", "hist_false_confidence"):
            rows.append((key, a, b, b - a, "PASS" if b <= a + EPS else "FAIL"))
        else:
            d = b - a
            rows.append((key, a, b, d, "PASS" if d >= -NON_REGRESSION_POINTS - EPS else "FAIL"))
    return rows, _overall([r[4] for r in rows])


def gate2_by_definition(rows):
    """{"protocol": verdict, "historical": verdict} from gate2 rows."""
    protocol = GATE2_PROTOCOL + ("false_certainty",)
    return {"protocol": _overall([r[4] for r in rows if r[0] in protocol]),
            "historical": _overall([r[4] for r in rows if r[0] not in protocol])}


def gate3(boot):
    """B versus A+ on video coverage@10: >= +5 points AND a CI that excludes zero -> PASS; below target with the whole CI under
    the target -> FAIL; anything else (including undefined) -> INCONCLUSIVE."""
    if not boot:
        return "INCONCLUSIVE"
    d, lo, hi = boot["mean_delta"], boot["ci_low"], boot["ci_high"]
    if d >= GATE3_TARGET - EPS:
        return "PASS" if lo > 0 else "INCONCLUSIVE"
    return "FAIL" if hi < GATE3_TARGET else "INCONCLUSIVE"


def _overall(verdicts):
    if "FAIL" in verdicts:
        return "FAIL"
    return "INCONCLUSIVE" if "INCONCLUSIVE" in verdicts else "PASS"


# --------------------------------------------------------------------------------------------- driver
def evaluate_all(gold, runs, trials=10000, seed=42, gate3_categories=GATE3_CATEGORIES):
    """Pure function: gold + {arm: runs} -> (summary dict with numbers, long-format win/loss rows)."""
    ids = sorted(gold)
    for name, rows in runs.items():
        if set(rows) != set(gold):
            raise ValueError(f"{name} IDs differ from gold: missing={len(set(gold) - set(rows))} "
                             f"extra={len(set(rows) - set(gold))}")
    scores = {name: {q: score(gold[q], rows[q]) for q in ids} for name, rows in runs.items()}
    family = {q: str(gold[q].get("family_id") or q) for q in ids}
    category = {q: gold[q].get("category") or "uncategorised" for q in ids}
    warnings = []
    for name, rows in runs.items():
        n_old = sum(1 for r in rows.values() if r.get("passages") is None)
        if n_old:
            warnings.append(f"{name}: {n_old} of {len(rows)} records have no `passages`; historical metrics fell back to "
                            "`evidence` (not comparable with cli eval for diversified arms)")
        n_strict = sum(1 for r in rows.values() if "abstained_strict" not in r)
        if n_strict:
            warnings.append(f"{name}: {n_strict} of {len(rows)} records have no `abstained_strict`; historical abstention "
                            "correctness used `answer_abstained`")
    summary = {"warnings": warnings, "historical_definition_label": HIST_LABEL, "n_queries": len(ids), "n_families": len(set(family.values())),
               "exploratory": len(ids) < EXPLORATORY_BELOW,
               "n_with_expects_abstain": sum(bool(gold[q].get("expects_abstain")) for q in ids),
               "n_gold_without_chunks_or_abstain": sum(
                   1 for q in ids if not gold[q].get("expects_abstain") and not gold[q].get("relevant_chunk_ids")),
               "arms": {}, "per_category": {}, "bootstrap": {}, "invariant": {}, "gates": {}}
    for name in scores:
        summary["arms"][name] = macro(scores[name])
        summary["arms"][name]["l1_shortlist_size_mean"] = mean_defined(
            [len(_shortlist_ids(runs[name][q]) or []) if _shortlist_ids(runs[name][q]) is not None else None for q in ids])
    for cat in sorted(set(category.values())):
        qs = [q for q in ids if category[q] == cat]
        summary["per_category"][cat] = {"n_queries": len(qs),
                                        **{name: macro(scores[name], qs) for name in scores}}

    comparisons = list(COMPARISONS) + ([("B", BUDGET_ARM)] if BUDGET_ARM in scores else [])
    rows = []
    for new, base in comparisons:
        key = f"{new}-{base}"
        summary["bootstrap"][key] = {}
        for metric in BOOT_METRICS:
            d = deltas(scores[new], scores[base], metric)
            summary["bootstrap"][key][metric] = paired_bootstrap(d, family, trials, seed)
            summary["bootstrap"][key][metric + "_wins_losses_ties"] = [
                sum(outcome(x) == "win" for x in d.values()), sum(outcome(x) == "loss" for x in d.values()),
                sum(outcome(x) == "tie" for x in d.values())]
            for q in ids:
                a, b = scores[base][q][metric], scores[new][q][metric]
                dv = None if a is None or b is None else b - a
                rows.append({"query_id": q, "family_id": family[q], "category": category[q], "comparison": key,
                             "metric": metric, "base_value": "" if a is None else a, "new_value": "" if b is None else b,
                             "delta": "" if dv is None else dv, "outcome": outcome(dv)})

    inv_bad = check_invariant(runs)
    summary["invariant"] = {"queries_checked": invariant_coverage(runs), "violations": len(inv_bad),
                            "violating_query_ids": inv_bad}

    # Gate 2: B vs A on the subset with relevant evidence (the macro means already ignore undefined queries).
    g2_rows, g2 = gate2(summary["arms"]["A"], summary["arms"]["B"])
    if inv_bad:
        g2 = "FAIL"
    # Gate 3: B vs A+ on multi-video / temporal queries (fallback: every query with >= 2 relevant videos).
    sub = [q for q in ids if category[q] in gate3_categories]
    basis = "categories"
    if not sub:
        sub = [q for q in ids if len(gold[q].get("relevant_recording_ids") or []) >= 2 and not gold[q].get("expects_abstain")]
        basis = "gold_videos>=2"
    d_sub = deltas(scores["B"], scores["A+"], "video_coverage_at_10", sub)
    boot3 = paired_bootstrap(d_sub, family, trials, seed)
    summary["gates"] = {
        "gate2_non_regression_B_vs_A": {"verdict": g2, "invariant_ok": not inv_bad,
                                        "verdict_by_definition": gate2_by_definition(g2_rows),
                                        "rows": [{"metric": r[0], "A": r[1], "B": r[2], "delta": r[3], "verdict": r[4],
                                                  "definition": "protocol" if r[0] in GATE2_PROTOCOL + ("false_certainty",)
                                                  else HIST_LABEL} for r in g2_rows]},
        "gate3_value_B_vs_Aplus": {"verdict_video_coverage_at_10": gate3(boot3), "subset_basis": basis,
                                   "subset_n_queries": len(d_sub), "bootstrap": boot3,
                                   "answer_completeness": "PENDING_BLINDED_HUMAN_REVIEW"},
    }
    return summary, rows


def _fmt(x, pct=False):
    if x is None:
        return "N/A"
    return f"{x * 100:.1f}" if pct else f"{x:.3f}"


def print_report(summary, out=print):
    n = summary["n_queries"]
    out(f"Queries: {n} in {summary['n_families']} families. Positive-evidence queries have undefined (N/A) chunk metrics "
        "when gold has no chunks; no-evidence queries are scored only by the abstention metrics.")
    if summary["exploratory"]:
        out(f"EXPLORATORY: n={n} < {EXPLORATORY_BELOW}. Treat every number as decision support, not as a result.")
    for w in summary.get("warnings", []):
        out(f"WARNING: {w}")
    names = list(summary["arms"])
    for name in names:
        out(f"\n{name} (N={n})")
        for key in ALL_METRICS:
            if key == HIST_METRICS[0]:
                out(f"  -- {HIST_LABEL} --")
            cell = summary["arms"][name][key]
            out(f"  {key:24s} {_fmt(cell['mean']):>7s}  (n={cell['n']})")
    out("\nPer category (n queries; recall5 / hit1 / mrr / video_coverage_at_10 per arm; denominators in the JSON)")
    for cat, block in summary["per_category"].items():
        out(f"  {cat} (n={block['n_queries']})")
        for name in names:
            m = block[name]
            out(f"    {name:9s} " + "  ".join(f"{k}={_fmt(m[k]['mean'])}(n={m[k]['n']})"
                                                for k in ("recall5", "hit1", "mrr", "video_coverage_at_10")))
    out("\nPaired bootstrap, mean delta (new - base) [95% CI, family-clustered], wins/losses/ties")
    for key, block in summary["bootstrap"].items():
        out(f"  {key}")
        for metric in BOOT_METRICS:
            b = block[metric]
            w = block[metric + "_wins_losses_ties"]
            if b is None:
                out(f"    {metric:22s} N/A")
            else:
                out(f"    {metric:22s} {b['mean_delta']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] "
                    f"n={b['n_queries']} fam={b['n_families']}  W/L/T={w[0]}/{w[1]}/{w[2]}")
    inv = summary["invariant"]
    out(f"\nL0-subset invariant (A's L0 candidates inside B's union): checked={inv['queries_checked']} "
        f"violations={inv['violations']}" + (f" -> {inv['violating_query_ids']}" if inv["violations"] else ""))
    if inv["queries_checked"] < n:
        out(f"  WARNING: {n - inv['queries_checked']} B rows have no candidate_chunk_ids_union; the invariant was not checked for them.")

    g2, g3 = summary["gates"]["gate2_non_regression_B_vs_A"], summary["gates"]["gate3_value_B_vs_Aplus"]
    out("\n=== GATES: decision support, exploratory when n < 60 (thresholds are the protocol's, not tuned) ===")
    out(f"{'Gate':36s}{'A':>8s}{'B':>8s}{'Delta':>8s}  Verdict")
    for r in g2["rows"]:
        tag = "" if r["definition"] == "protocol" else " [hist]"
        out(f"{'G2 ' + r['metric'] + tag:36s}{_fmt(r['A']):>8s}{_fmt(r['B']):>8s}"
            f"{('N/A' if r['delta'] is None else format(r['delta'], '+.3f')):>8s}  {r['verdict']}")
    by = g2["verdict_by_definition"]
    out(f"{'G2 protocol / historical':36s}{'':>24s}  {by['protocol']} / {by['historical']}  (overall PASS needs both)")
    out(f"{'G2 L0-subset invariant':36s}{'':>24s}  {'PASS' if g2['invariant_ok'] else 'FAIL'}")
    out(f"{'G2 overall (B vs A)':36s}{'':>24s}  {g2['verdict']}")
    b3 = g3["bootstrap"]
    detail = "N/A" if not b3 else f"{b3['mean_delta']:+.3f} CI[{b3['ci_low']:+.3f},{b3['ci_high']:+.3f}] n={g3['subset_n_queries']}"
    out(f"{'G3 video_coverage@10 (B vs A+)':36s}{detail:>24s}  {g3['verdict_video_coverage_at_10']}  "
        f"(target +5 pts, CI must exclude 0; subset by {g3['subset_basis']})")
    out(f"{'G3 answer completeness':36s}{'':>24s}  {g3['answer_completeness']}")
    out("Gates 0, 1, 4 and 5 (validity, security, cost/latency, sign-off) are not computed here. "
        "Independently evaluate citations, ACL, answer quality and cost.")


def write_csv(rows, path):
    fields = ["query_id", "family_id", "category", "comparison", "metric", "base_value", "new_value", "delta", "outcome"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paired offline retrieval evaluation (ids only).")
    ap.add_argument("gold")
    ap.add_argument("A")
    ap.add_argument("Aplus")
    ap.add_argument("B")
    ap.add_argument("--aplus-budget", help="optional A+budget sensitivity arm runs (compared with B)")
    ap.add_argument("--out-json", help="machine-readable numbers")
    ap.add_argument("--out-csv", help="per-query win/loss/tie table (long format)")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    try:
        gold = read_jsonl(a.gold)
        runs = {"A": read_jsonl(a.A), "A+": read_jsonl(a.Aplus), "B": read_jsonl(a.B)}
        if a.aplus_budget:
            runs[BUDGET_ARM] = read_jsonl(a.aplus_budget)
        summary, rows = evaluate_all(gold, runs, a.draws, a.seed)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print_report(summary)
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if a.out_csv:
        Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
        write_csv(rows, a.out_csv)
    return 1 if summary["invariant"]["violations"] else 0


if __name__ == "__main__":
    sys.exit(main())
