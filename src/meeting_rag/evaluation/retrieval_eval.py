"""Retrieval evaluation (pilot specification section 6.2): Precision@3, Recall@5, citation validity, abstention.

Labeled queries: JSON list of {"query", "relevant": [chunk_id | {"recording_id", "contains"}], "expect_abstain"}.
A {"recording_id", "contains"} label matches every current chunk of that recording whose body contains the text
(case-insensitive), so labels survive re-chunking. Labels are written by a human reading the text.

Metrics are computed per PASSAGE (one evidence item = one result, as the user sees it) and averaged over queries that
expect evidence; Recall@3, Recall@5 and MRR as in the PDF, p.7:
- precision@3 = relevant passages among the top 3 returned / passages returned in the top 3 (0 if none returned);
- recall@5 = relevant chunks found in the top 5 passages / relevant chunks labeled.
`confident_recall` counts a query only when the status is EVIDENCE_FOUND AND a returned passage is relevant (a
confident wrong answer is not a success). `labels_without_match` counts labels that match no current chunk: a typo
in a label would otherwise lower recall silently.
Citation validity (all queries): fraction of returned evidence whose cited chunks exist and whose excerpt is
contiguous stored text (inside one chunk, or across the cited chunks joined as the merged passage is). Abstention correctness (all queries): status matches expect_abstain.
Optional `recording_k`: adds `recording_hit_at_k` = share of answerable queries whose labeled recording is among the
first k distinct recordings of the returned evidence (the report has no such key otherwise).
The report holds aggregates and per-query numbers only: no query text, excerpts or transcript bodies.
"""
import json
import math
from pathlib import Path

from ..rag import hybrid, keyword as rag


def _label_ids(conn, label) -> set:
    if isinstance(label, str):
        return {label}
    rows = conn.execute("""SELECT c.chunk_id, c.body FROM chunks c JOIN transcripts t USING(transcript_id)
                           WHERE c.recording_id=? AND t.is_current=1""", (label["recording_id"],)).fetchall()
    return {r["chunk_id"] for r in rows if label["contains"].lower() in r["body"].lower()}


def _relevant_ids(conn, labels) -> set:
    ids = set()
    for label in labels:
        ids |= _label_ids(conn, label)
    return ids


def _cited_ids(item) -> list:
    """chunk_ids cited by one evidence item (hybrid passages cite several chunks, keyword evidence one)."""
    return list(item.get("chunk_ids") or ([item["chunk_id"]] if item.get("chunk_id") else []))


def _citation_flags(conn, evidence) -> list:
    """True per evidence item when every cited chunk exists and the excerpt is contiguous stored text: inside one
    cited chunk, or across the cited chunks of one transcript joined in order (merged neighbor passages)."""
    flags = []
    for item in evidence:
        ids = _cited_ids(item)
        rows = [conn.execute("SELECT body, chunk_no, transcript_id FROM chunks WHERE chunk_id=?", (cid,)).fetchone()
                for cid in ids]
        excerpt = " ".join(item["excerpt"].split())
        if not ids or any(r is None for r in rows) or not excerpt:
            flags.append(False)
            continue
        ordered = sorted(rows, key=lambda r: r["chunk_no"])
        joined = ordered[0]["body"]
        for r in ordered[1:]:
            joined = hybrid.join_overlapping(joined, r["body"])      # same join as the merged passage
        flags.append(any(excerpt in " ".join(r["body"].split()) for r in rows) or excerpt in " ".join(joined.split()))
    return flags


def _ratio(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def _passages(result) -> list:
    """One set of cited chunk ids per evidence item, in rank order. A merged passage is ONE result (what the user sees),
    so it is ranked as a unit: counting its chunks one by one, ordered by position, would punish a good passage."""
    return [set(_cited_ids(item)) for item in result["evidence"]]


def _relevant_recordings(conn, relevant_chunk_ids) -> set:
    ids = list(relevant_chunk_ids)
    if not ids:
        return set()
    marks = ",".join("?" * len(ids))
    return {r[0] for r in conn.execute(f"SELECT DISTINCT recording_id FROM chunks WHERE chunk_id IN ({marks})", ids)}


def _ranked_recordings(result) -> list:
    """Recording ids in rank order (first appearance among the evidence items)."""
    return list(dict.fromkeys(item["recording_id"] for item in result["evidence"]))


def evaluate(conn, queries: list, top_k: int = 5, answer_fn=None, recording_k=None, video_k=None) -> dict:
    """answer_fn(question, top_k) -> response dict; default = keyword RAG. Pass a hybrid answer function to compare.
    Metrics follow the Knowledge Base Analysis PDF (p.7): Recall@3, Recall@5 and MRR, plus Precision@3."""
    answer_fn = answer_fn or (lambda question, k: rag.answer(conn, question, k))
    precisions, recalls3, recalls5, rrs, cites, abstain_ok = [], [], [], [], [], []
    confident, false_confident = [], []      # EVIDENCE_FOUND (with a relevant passage) on answerable / on no-answer questions
    hits1, ndcgs = [], []                    # hit@1 and nDCG@5 (binary relevance) on answerable queries
    unmatched = 0
    rec_hits = []                            # only when recording_k is given: labeled recording among the top-k recordings
    vid_hits = []                            # only when video_k is given: labeled recording within the ROUTED top-k videos
    per_query = []
    for i, q in enumerate(queries):
        result = answer_fn(q["query"], top_k)
        passages = _passages(result)
        cites += _citation_flags(conn, result["evidence"])
        abstained = result["status"] == "INSUFFICIENT_EVIDENCE"
        abstain_ok.append(abstained == bool(q.get("expect_abstain", False)))
        if q.get("expect_abstain", False):
            false_confident.append(result["status"] == "EVIDENCE_FOUND")
        entry = {"query_no": i, "status": result["status"], "returned": len(passages),
                 "abstention_correct": abstain_ok[-1]}
        if not q.get("expect_abstain", False):
            labels = q.get("relevant", [])
            unmatched += sum(1 for label in labels if not _label_ids(conn, label))
            relevant = _relevant_ids(conn, labels)
            top3 = passages[:3]
            hit = lambda ps: relevant & set().union(*ps) if ps else set()          # noqa: E731
            entry["precision_at_3"] = sum(bool(ps & relevant) for ps in top3) / len(top3) if top3 else 0.0
            entry["recall_at_3"] = len(hit(top3)) / len(relevant) if relevant else 0.0
            entry["recall_at_5"] = len(hit(passages[:5])) / len(relevant) if relevant else 0.0
            first = next((rank for rank, ps in enumerate(passages, 1) if ps & relevant), None)
            entry["reciprocal_rank"] = 1 / first if first else 0.0
            entry["hit_at_1"] = 1.0 if passages[:1] and passages[0] & relevant else 0.0
            gains = [1.0 if ps & relevant else 0.0 for ps in passages[:5]]         # binary relevance per returned passage
            dcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(gains, 1))
            ideal = sum(1 / math.log2(rank + 1) for rank in range(1, max(1, min(len(relevant), 5)) + 1))
            entry["ndcg_at_5"] = dcg / ideal
            if recording_k:
                found = set(_ranked_recordings(result)[:recording_k]) & _relevant_recordings(conn, relevant)
                entry["recording_hit_at_k"] = 1.0 if found else 0.0
                rec_hits.append(entry["recording_hit_at_k"])
            if video_k:                      # the labeled recording is derived from the labeled chunks (as above)
                routed = (result.get("routing") or {}).get("routed_recordings", [])[:video_k]
                entry["video_hit_at_k"] = 1.0 if set(routed) & _relevant_recordings(conn, relevant) else 0.0
                vid_hits.append(entry["video_hit_at_k"])
            confident.append(result["status"] == "EVIDENCE_FOUND" and first is not None)
            precisions.append(entry["precision_at_3"])
            recalls3.append(entry["recall_at_3"])
            recalls5.append(entry["recall_at_5"])
            rrs.append(entry["reciprocal_rank"])
            hits1.append(entry["hit_at_1"])
            ndcgs.append(entry["ndcg_at_5"])
        per_query.append(entry)
    report = {
        "queries": len(queries),
        "queries_expecting_evidence": len(precisions),
        "precision_at_3": _ratio(sum(precisions), len(precisions)),
        "recall_at_3": _ratio(sum(recalls3), len(recalls3)),
        "recall_at_5": _ratio(sum(recalls5), len(recalls5)),
        "mrr": _ratio(sum(rrs), len(rrs)),
        "hit_at_1": _ratio(sum(hits1), len(hits1)),
        "ndcg_at_5": _ratio(sum(ndcgs), len(ndcgs)),
        "citations_checked": len(cites),
        "citation_validity": _ratio(sum(cites), len(cites)),
        "abstention_correctness": _ratio(sum(abstain_ok), len(abstain_ok)),
        # PARTIAL is flagged as weak, so it is not a claim of certainty: these two read the status EVIDENCE_FOUND only
        "confident_recall": _ratio(sum(confident), len(confident)),
        "false_confidence": _ratio(sum(false_confident), len(false_confident)),
        "labels_without_match": unmatched,
        "per_query": per_query,
    }
    if recording_k:                          # optional recording-level metric; existing keys are untouched
        report["recording_k"] = recording_k
        report["recording_hit_at_k"] = _ratio(sum(rec_hits), len(rec_hits))
    if video_k:                              # optional L1 routing metric: numbers only
        report["video_k"] = video_k
        report["video_hit_at_k"] = _ratio(sum(vid_hits), len(vid_hits))
    return report


def load_queries(path) -> tuple:
    """(queries, skipped). Accepts the plain list format or the labeling-kit object {"recordings": {alias: id},
    "queries": [...]}: aliases in `relevant[].recording_id` are resolved, and queries left empty are skipped."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, 0
    aliases = data.get("recordings", {})
    queries = [q for q in data["queries"] if q.get("query", "").strip()]
    for q in queries:
        for label in q.get("relevant", []):
            if isinstance(label, dict):
                if not q.get("expect_abstain") and not str(label.get("contains", "")).strip():
                    raise ValueError("A filled query has a label with an empty `contains`: it would match every chunk of "
                                     "the recording. Copy 3-6 words from the answering passage.")
                label["recording_id"] = aliases.get(label["recording_id"], label["recording_id"])
    return queries, len(data["queries"]) - len(queries)


def run(conn, queries_path, report_path=None, top_k: int = 5, answer_fn=None, recording_k=None, video_k=None) -> dict:
    queries, skipped = load_queries(queries_path)
    report = evaluate(conn, queries, top_k, answer_fn, recording_k, video_k)
    report["queries_skipped_unfilled"] = skipped
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
