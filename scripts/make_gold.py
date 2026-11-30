#!/usr/bin/env python3
"""Convert labeled questions into the experiment's gold.jsonl (protocol 6.2): IDS ONLY.

  PYTHONPATH=src python scripts/make_gold.py --queries my_queries.json --out gold.jsonl [--db MANIFEST.sqlite]
  PYTHONPATH=src python scripts/make_gold.py --from-template cross_video.txt --labeling my_queries.json --out gold.jsonl

Input 1 (`--queries`): the labeling-kit JSON read by evaluation.retrieval_eval.load_queries: a list, or {"recordings":
{alias: id}, "queries": [...]}; each label is a chunk id or {recording_id, contains}. Input 2 (`--from-template`): the
cross-video dictation template (docs/experiments/cross_video_question_template.md), handled by
scripts/import_cross_video_questions.py.

`contains` labels are resolved to chunk ids through the pilot SQLite manifest opened READ-ONLY (mode=ro). The output has
query_id, category, expects_abstain, relevant_recording_ids, relevant_chunk_ids, family_id, label_reviewed_by: no question
text and no transcript text. The gold file holds real recording ids: keep it in the private data folder. Question text goes
to `<out>.questions.restricted.jsonl` only with --with-text (default off). stdout is counts only.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.core import config  # noqa: E402
from meeting_rag.evaluation import retrieval_eval  # noqa: E402


# ---------------------------------------------------------------------------------------------- read-only database
def open_ro(db_path) -> sqlite3.Connection:
    """The pilot manifest opened read-only. It never migrates and never writes."""
    path = Path(db_path)
    if not path.is_file():
        raise ValueError("manifest database not found")
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def current_chunk_ids(conn, recording_id=None) -> set:
    sql = ("SELECT c.chunk_id FROM chunks c JOIN transcripts t USING(transcript_id) WHERE t.is_current=1"
           + (" AND c.recording_id=?" if recording_id else ""))
    return {r[0] for r in conn.execute(sql, (recording_id,) if recording_id else ())}


def phrase_chunk_ids(conn, recording_id, phrase) -> set:
    """Current chunk ids of one recording that contain the dictated words in order (case and punctuation between
    the words are tolerated: same rule as evaluation.labeling._find_span)."""
    words = re.findall(r"\w+", phrase or "", flags=re.UNICODE)
    if not words:
        return set()
    pattern = re.compile(r"[\W_]*".join(re.escape(w) for w in words), re.IGNORECASE | re.UNICODE)
    rows = conn.execute("SELECT c.chunk_id, c.body FROM chunks c JOIN transcripts t USING(transcript_id) "
                        "WHERE c.recording_id=? AND t.is_current=1", (recording_id,))
    return {r["chunk_id"] for r in rows if pattern.search(r["body"])}


def recordings_of(conn, chunk_ids) -> set:
    ids = sorted(chunk_ids)
    out = set()
    for i in range(0, len(ids), 500):                       # stay below SQLite's variable limit
        part = ids[i:i + 500]
        out |= {r[0] for r in conn.execute(
            f"SELECT DISTINCT recording_id FROM chunks WHERE chunk_id IN ({','.join('?' * len(part))})", part)}
    return out


def recording_exists(conn, recording_id) -> bool:
    return conn.execute("SELECT 1 FROM transcripts WHERE recording_id=? AND is_current=1", (recording_id,)).fetchone() is not None


# ---------------------------------------------------------------------------------------------- gold from labeled JSON
def resolve_label(conn, label) -> set:
    """Chunk ids for one label. A chunk-id label must exist among the current chunks; a {recording_id, contains}
    label uses the evaluation's own matching (retrieval_eval._label_ids), so gold and evaluation agree."""
    if isinstance(label, str):
        return {label} & current_chunk_ids(conn)
    return retrieval_eval._label_ids(conn, label)


def gold_entry(query_id, category, expects_abstain, chunk_ids, recording_ids, family_id, reviewed_by) -> dict:
    return {"query_id": query_id, "category": category, "expects_abstain": bool(expects_abstain),
            "relevant_recording_ids": sorted(recording_ids), "relevant_chunk_ids": sorted(chunk_ids),
            "family_id": family_id, "label_reviewed_by": reviewed_by}


def build_from_queries(conn, queries, reviewed_by="author_only", allow_unmatched=False):
    """(entries, texts, report). `texts` maps query_id -> question text and is only written with --with-text."""
    entries, texts, unmatched, multi = [], {}, 0, 0
    for n, q in enumerate(queries, 1):
        qid = f"Q-{n:03d}"
        abstain = bool(q.get("expect_abstain", False))
        chunk_ids = set()
        if not abstain:
            for label in q.get("relevant", []):
                found = resolve_label(conn, label)
                unmatched += not found
                chunk_ids |= found
        recs = recordings_of(conn, chunk_ids)
        multi += len(recs) > 1
        entries.append(gold_entry(qid, "no_evidence" if abstain else "single_meeting_factual", abstain, chunk_ids, recs,
                                  str(q.get("family_id") or f"F-{qid}"), reviewed_by))
        texts[qid] = q.get("query", "")
    if unmatched and not allow_unmatched:
        raise ValueError(f"{unmatched} label(s) match no current chunk (typo or re-chunked data); "
                         "fix the labels or pass --allow-unmatched")
    answerable = [e for e in entries if not e["expects_abstain"]]
    if any(not e["relevant_chunk_ids"] for e in answerable) and not allow_unmatched:
        raise ValueError("an answerable question resolved to no chunk")
    return entries, texts, {"unmatched_labels": unmatched, "queries_spanning_several_recordings": multi}


# ---------------------------------------------------------------------------------------------- output
def write_gold(entries, path) -> str:
    """Write gold.jsonl (UTF-8, one record per line); returns its sha256 (the WP1 dataset hash)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(e, sort_keys=True) + "\n" for e in entries)
    path.write_text(data, encoding="utf-8")
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def write_texts(texts, out_path) -> Path:
    """Restricted question-text file, never in a synced folder."""
    path = Path(out_path).with_name(Path(out_path).stem + ".questions.restricted.jsonl")
    problem = config.synced_problem(path)
    if problem:
        raise ValueError(f"refusing to write question text: {problem}")
    path.write_text("".join(json.dumps({"query_id": k, "text": v}, ensure_ascii=False) + "\n" for k, v in texts.items()),
                    encoding="utf-8")
    return path


def _load_importer():
    spec = importlib.util.spec_from_file_location(
        "import_cross_video_questions", Path(__file__).resolve().parent / "import_cross_video_questions.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--queries", help="labeled queries JSON (labeling kit or plain list)")
    src.add_argument("--from-template", help="cross-video dictation template (needs --labeling for the aliases)")
    ap.add_argument("--labeling", help="labeling-kit JSON whose `recordings` maps aliases to ids (template mode)")
    ap.add_argument("--out", required=True, help="gold.jsonl to write")
    ap.add_argument("--db", default=str(config.DB_PATH), help="pilot SQLite manifest (opened read-only)")
    ap.add_argument("--reviewed-by", default="author_only")
    ap.add_argument("--with-text", action="store_true", help="also write the restricted question-text file (default off)")
    ap.add_argument("--allow-unmatched", action="store_true", help="keep going when a label matches no chunk")
    a = ap.parse_args(argv)
    try:
        conn = open_ro(a.db)
        try:
            if a.queries:
                queries, skipped = retrieval_eval.load_queries(a.queries)
                entries, texts, report = build_from_queries(conn, queries, a.reviewed_by, a.allow_unmatched)
                report["skipped_unfilled"] = skipped
            else:
                if not a.labeling:
                    raise ValueError("--from-template needs --labeling")
                imp = _load_importer()
                entries, texts, report = imp.build_from_template(conn, Path(a.from_template).read_text(encoding="utf-8"),
                                                                 imp.load_aliases(a.labeling), a.reviewed_by)
                if report["failed"]:
                    print(json.dumps(report, indent=1))
                    return 1
        finally:
            conn.close()
        digest = write_gold(entries, a.out)
        if a.with_text:
            write_texts(texts, a.out)
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f"error: {exc.__class__.__name__}: {exc}" if not isinstance(exc, ValueError) else f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"gold": str(a.out), "queries": len(entries), "dataset_sha256": digest,
                      "with_text_file": bool(a.with_text), **report}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
