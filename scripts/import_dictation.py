"""Import a dictated question list into the labeling file (the human labeling kit), without reading any transcript text.

Dictation format (blocks separated by a blank line):
  Question: <the question>
  File: <alias letter>
  Words: "<3 to 6 consecutive words copied exactly from the answering passage>"
or, for a question with no answer anywhere:
  Question: <the question>
  Sin respuesta            (also accepted: No answer)

  PYTHONPATH=src python scripts/import_dictation.py DICTATION.txt [--labeling FILE] [--dry-run]

Each block goes through `evaluation.labeling.add_query` (the same check as `eval-add`: the alias must exist and the words must be found in a
chunk of that transcript). Output is counts and, for each failure, the block number, the alias and the kind of error: never the question
or the words. A backup of the labeling file is written first (`<name>.before_import_<UTC time>.json`).
"""
import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.core import config  # noqa: E402
from meeting_rag.evaluation import labeling  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

NO_ANSWER = re.compile(r"^(sin respuesta|no answer)\s*\.?$", re.IGNORECASE)


def parse(text: str) -> list:
    """[{'query', 'alias', 'words', 'abstain'}] from the dictation text; malformed blocks get an 'error' key."""
    blocks, out = re.split(r"\n\s*\n", text.strip()), []
    for n, block in enumerate(blocks, 1):
        item = {"n": n, "query": None, "alias": None, "words": None, "abstain": False}
        for raw in block.splitlines():
            line = raw.strip()
            if line.lower().startswith("question:"):
                item["query"] = line.split(":", 1)[1].strip()
            elif line.lower().startswith("file:"):
                item["alias"] = line.split(":", 1)[1].strip().upper()
            elif line.lower().startswith("words:"):
                value = line.split(":", 1)[1].strip()
                item["words"] = value[1:-1] if len(value) >= 2 and value[0] in "\"'“" and value[-1] in "\"'”" else value
            elif NO_ANSWER.match(line):
                item["abstain"] = True
        if not item["query"]:
            item["error"] = "no Question line"
        elif not item["abstain"] and not (item["alias"] and item["words"]):
            item["error"] = "needs File and Words (or 'Sin respuesta')"
        out.append(item)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dictation")
    ap.add_argument("--labeling", default=str(Path(config.DATA_DIR) / "silver" / "labeling" / "my_queries.json"))
    ap.add_argument("--dry-run", action="store_true", help="validate every block on a temporary copy; the real file is not touched")
    a = ap.parse_args()
    target = Path(a.labeling)
    if not target.exists():
        print("labeling file not found", file=sys.stderr)
        return 2
    items = parse(Path(a.dictation).read_text(encoding="utf-8"))
    work = target
    if a.dry_run:
        work = target.with_name(target.stem + ".dryrun.json")
        shutil.copy2(target, work)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(target, target.with_name(f"{target.stem}.before_import_{stamp}.json"))
    m = Manifest()
    added_answer = added_abstain = 0
    failures = []
    for it in items:
        if "error" in it:
            failures.append({"block": it["n"], "alias": it["alias"], "error": it["error"]})
            continue
        try:
            labeling.add_query(m, work, it["query"], [] if it["abstain"] else [(it["alias"], it["words"])], it["abstain"])
            added_abstain += it["abstain"]
            added_answer += not it["abstain"]
        except ValueError as exc:
            msg = str(exc)
            kind = ("unknown alias" if "Unknown transcript alias" in msg else "words not found in that file" if "not found" in msg
                    else "words match several places" if "several" in msg.lower() or "ambiguous" in msg.lower() else "rejected")
            failures.append({"block": it["n"], "alias": it["alias"], "error": kind})
    if a.dry_run:
        work.unlink(missing_ok=True)
    print(json.dumps({"dry_run": a.dry_run, "blocks": len(items), "added_with_answer": added_answer, "added_no_answer": added_abstain,
                      "failed": len(failures), "failures": failures}, indent=1))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
