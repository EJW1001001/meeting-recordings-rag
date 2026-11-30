#!/usr/bin/env python3
"""Import the cross-video question template (filled by the author OUT OF BAND) into the experiment's gold.jsonl.

  PYTHONPATH=src python scripts/import_cross_video_questions.py TEMPLATE.txt --labeling my_queries.json --out gold.jsonl
                                                                [--db MANIFEST.sqlite] [--dry-run] [--strict] [--with-text]

Template (blocks separated by a blank line; same dictation style as scripts/import_dictation.py, whose "Sin respuesta" /
"No answer" marker is reused; see docs/experiments/cross_video_question_template.md):
  Category: single | multi | time | rare | none | permission      (or the number 1-6)
  Question: <the question>
  File: <alias letter>            (repeat for every meeting that answers; "A, C" also works)
  Words: "<3 to 6 consecutive words copied from that meeting>"   (optional; applies to the File line just above it)
  Family: <label>                 (optional; paraphrases of one question share a family)
or, for a question no meeting answers:
  Category: none
  Question: <the question>
  Sin respuesta

Aliases come from the `recordings` map of the labeling-kit file (the same A, B, ... aliases as the exported .txt files).
Words are resolved to chunk ids through the pilot manifest opened read-only; a File without Words yields a recording-level
label only. Permission/revocation questions are NOT labeled here: the synthetic security suite covers them, so such blocks
are counted and skipped. Output and stdout carry ids and counts only, never question or transcript text.
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_dictation = _load("import_dictation")            # reuse: NO_ANSWER marker (Sin respuesta / No answer)
NO_ANSWER = _dictation.NO_ANSWER

# key -> (gold category, id prefix, development count from protocol 6.1)
CATEGORIES = {
    "single": ("single_meeting_factual", "SINGLE", 4),
    "multi": ("multi_meeting_discovery", "MULTI", 6),
    "time": ("topic_over_time", "TIME", 4),
    "rare": ("rare_topic", "RARE", 4),
    "none": ("no_evidence", "NONE", 2),
    "permission": ("permission_revocation", "PERM", 4),
}
_NUMBERS = {str(i): k for i, k in enumerate(CATEGORIES, 1)}
_BY_GOLD_NAME = {v[0]: k for k, v in CATEGORIES.items()}
TARGETS = {k: v[2] for k, v in CATEGORIES.items()}
REAL_TARGETS = {k: n for k, n in TARGETS.items() if k != "permission"}    # permission = synthetic security suite


def load_aliases(labeling_path) -> dict:
    data = json.loads(Path(labeling_path).read_text(encoding="utf-8"))
    aliases = data.get("recordings") if isinstance(data, dict) else None
    if not aliases:
        raise ValueError("the labeling file has no `recordings` alias map")
    return aliases


def _unquote(value):
    value = value.strip()
    return value[1:-1] if len(value) >= 2 and value[0] in "\"'“" and value[-1] in "\"'”" else value


def _category(value):
    v = value.strip().lower()
    return _NUMBERS.get(v) or (v if v in CATEGORIES else _BY_GOLD_NAME.get(v))


def parse_template(text: str) -> list:
    """[{n, category, query, files: [[alias, words|None]], family, abstain, error?}]; comment lines (#) are ignored."""
    items = []
    for n, block in enumerate(re.split(r"\n\s*\n", text.strip()), 1):
        item = {"n": n, "category": None, "query": None, "files": [], "family": None, "abstain": False}
        lines = [ln.strip() for ln in block.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not lines:
            continue
        for line in lines:
            low = line.lower()
            if low.startswith("category:"):
                item["category"] = _category(line.split(":", 1)[1])
                item.setdefault("bad_category", item["category"] is None)
            elif low.startswith("question:"):
                item["query"] = " ".join(line.split(":", 1)[1].split())
            elif low.startswith("family:"):
                item["family"] = line.split(":", 1)[1].strip() or None
            elif low.startswith("file:") or low.startswith("files:"):
                for alias in re.split(r"[,\s]+", line.split(":", 1)[1].strip()):
                    if alias:
                        item["files"].append([alias.upper(), None])
            elif low.startswith("words:"):
                if not item["files"]:
                    item["error"] = "Words before any File"
                elif item["files"][-1][1] is not None:
                    item["error"] = "two Words lines for one File"
                else:
                    item["files"][-1][1] = _unquote(line.split(":", 1)[1])
            elif NO_ANSWER.match(line):
                item["abstain"] = True
        if "error" in item:
            pass
        elif item.pop("bad_category", False) or item["category"] is None:
            item["error"] = "missing or unknown Category"
        elif not item["query"]:
            item["error"] = "no Question line"
        elif item["abstain"] and item["category"] != "none":
            item["error"] = "'Sin respuesta' only goes with Category: none"
        elif item["category"] == "none":
            if item["files"]:
                item["error"] = "a no-evidence question must not list Files"
            else:
                item["abstain"] = True
        elif item["category"] != "permission" and not item["files"]:
            item["error"] = "needs File (or 'Sin respuesta' with Category: none)"
        items.append(item)
    return items


def build_from_template(conn, text, aliases, reviewed_by="author_only"):
    """(entries, texts, report) from the template text. report holds counts and error kinds only."""
    mg = _load("make_gold")
    items = parse_template(text)
    entries, texts, failures, counts, seen = [], {}, [], dict.fromkeys(CATEGORIES, 0), set()
    for it in items:
        def fail(kind):
            failures.append({"block": it["n"], "category": it.get("category"), "error": kind})

        if "error" in it:
            fail(it["error"])
            continue
        norm = it["query"].lower()
        if norm in seen:
            fail("duplicate question (use Family for paraphrases, but write each question once)")
            continue
        seen.add(norm)
        cat = it["category"]
        counts[cat] += 1
        if cat == "permission":                    # covered by the synthetic security suite, never by real labels
            continue
        chunk_ids, rec_ids, ok = set(), set(), True
        for alias, words in it["files"]:
            rid = aliases.get(alias) or (alias if mg.recording_exists(conn, alias) else None)
            if rid is None or not mg.recording_exists(conn, rid):
                fail(f"unknown alias {alias}")
                ok = False
                continue
            rec_ids.add(rid)
            if words:
                found = mg.phrase_chunk_ids(conn, rid, words)
                if not found:
                    fail(f"words not found in file {alias}")
                    ok = False
                chunk_ids |= found
        if not ok:
            continue
        gold_name, prefix, _ = CATEGORIES[cat]
        qid = f"D-{prefix}-{sum(1 for e in entries if e['category'] == gold_name) + 1:03d}"
        entries.append(mg.gold_entry(qid, gold_name, cat == "none", chunk_ids, rec_ids,
                                     it["family"] or f"F-{qid}", reviewed_by))
        texts[qid] = it["query"]
    gaps = {k: counts[k] - n for k, n in REAL_TARGETS.items() if counts[k] != n}
    report = {"blocks": len(items), "written": len(entries), "failed": len(failures), "failures": failures,
              "counts_by_category": counts, "targets": REAL_TARGETS, "count_gaps_vs_target": gaps,
              "permission_blocks_skipped": counts["permission"],
              "recording_level_only_queries": sum(1 for e in entries if not e["expects_abstain"] and not e["relevant_chunk_ids"])}
    return entries, texts, report


def main(argv=None) -> int:
    mg = _load("make_gold")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("template")
    ap.add_argument("--labeling", required=True, help="labeling-kit JSON with the alias map")
    ap.add_argument("--out", help="gold.jsonl to write (omit with --dry-run)")
    ap.add_argument("--db", default=str(mg.config.DB_PATH))
    ap.add_argument("--reviewed-by", default="author_only")
    ap.add_argument("--dry-run", action="store_true", help="validate only; write nothing")
    ap.add_argument("--strict", action="store_true", help="fail when the counts differ from the protocol's development set")
    ap.add_argument("--with-text", action="store_true", help="also write the restricted question-text file (default off)")
    a = ap.parse_args(argv)
    if not a.dry_run and not a.out:
        print("error: --out is required unless --dry-run", file=sys.stderr)
        return 2
    try:
        conn = mg.open_ro(a.db)
        try:
            entries, texts, report = build_from_template(conn, Path(a.template).read_text(encoding="utf-8"),
                                                         load_aliases(a.labeling), a.reviewed_by)
        finally:
            conn.close()
        if report["failed"] or (a.strict and report["count_gaps_vs_target"]):
            print(json.dumps({**report, "wrote": False}, indent=1))
            return 1
        digest = None
        if not a.dry_run:
            digest = mg.write_gold(entries, a.out)
            if a.with_text:
                mg.write_texts(texts, a.out)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({**report, "wrote": not a.dry_run, "dataset_sha256": digest}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
