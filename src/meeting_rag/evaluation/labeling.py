"""Human labeling kit for the retrieval evaluation (pilot specification section 6.2: "manually label 5-10 queries").

export_transcripts() writes the current transcripts as plain .txt files so a person can read them; write_template()
writes the queries file the person fills in. Both write REAL meeting content: callers must refuse synced folders.
Recordings get short aliases (A, B, ...) so labels do not need 64-character ids. The agent/CLI never prints text.
"""
import json
import re
from pathlib import Path

from ..storage.manifest import Manifest

QUERY_TYPES = [
    ("exact_term", "Ask with a distinctive word or phrase that really appears in a transcript."),
    ("paraphrase", "Ask about something a transcript says, but with DIFFERENT words than the transcript uses."),
    ("topic", "Ask 'which recording mentions ...?' about a topic that appears in only one transcript."),
    ("decision_or_action", "Ask what was decided, agreed or assigned about a specific thing."),
]


def _alias(i: int) -> str:
    """A..Z, then AA, AB, ... (never a punctuation character: chr(ord("A")+i) became a path separator at 27)."""
    i, name = i + 1, ""
    while i:
        i, r = divmod(i - 1, 26)
        name = chr(65 + r) + name
    return name


def current_transcripts(manifest: Manifest):
    return manifest.conn.execute(
        """SELECT t.transcript_id, t.recording_id, t.origin, t.normalized_text, r.media_status, r.video_path,
                  r.metadata_json, r.verified_size_bytes
           FROM transcripts t JOIN recordings r USING(recording_id)
           WHERE t.is_current = 1 ORDER BY r.selection_index, t.recording_id""").fetchall()


EXPORT_MANIFEST = ".exported_by_meeting_rag.json"


def _write_atomic(path, text: str) -> None:
    """Write beside the target and rename over it: a crash never leaves a half-written file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)                 # the temp file holds meeting text: never leave it behind
        raise


def export_transcripts(manifest: Manifest, out_dir) -> list:
    """One <alias>_<last 8 chars of id>.txt per current transcript (UTF-8, the stored normalized text). Returns a list of
    {alias, recording_id, file, origin, chars, media_status, video_path} (no text)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    listed = out / EXPORT_MANIFEST
    if listed.exists():                              # aliases are positional: drop only the files an earlier run wrote
        try:
            previous = json.loads(listed.read_text(encoding="utf-8"))
        except ValueError:
            previous = []
        for name in previous if isinstance(previous, list) else []:
            if isinstance(name, str) and name.endswith(".txt") and name == Path(name).name and (out / name).is_file():
                (out / name).unlink()
    listing = []
    for i, row in enumerate(current_transcripts(manifest)):
        alias = _alias(i)
        path = out / f"{alias}_{row['recording_id'][-8:]}.txt"
        if path.resolve().parent != out.resolve():
            raise ValueError("Export file would fall outside the export folder")
        _write_atomic(path, row["normalized_text"] + "\n")
        listing.append({"alias": alias, "recording_id": row["recording_id"], "file": str(path),
                        "origin": row["origin"], "chars": len(row["normalized_text"]),
                        "media_status": row["media_status"], "video_path": row["video_path"],
                        "duration_min": round((json.loads(row["metadata_json"]).get("duration") or 0) / 60000, 1)})
    _write_atomic(listed, json.dumps([Path(x["file"]).name for x in listing]))
    return listing


def write_template(manifest: Manifest, path) -> dict:
    """The file the person fills in. `recordings` maps aliases to full ids; each query has empty `query` and
    `relevant` for the person to complete. Unfilled queries are skipped by the evaluation."""
    recs = {_alias(i): row["recording_id"] for i, row in enumerate(current_transcripts(manifest))}
    queries = [{"type": t, "hint": hint, "query": "",
                "relevant": [{"recording_id": "A", "contains": ""}], "expect_abstain": False}
               for t, hint in QUERY_TYPES]
    queries.append({"type": "abstention", "hint": "Ask about something NO transcript discusses. The system must answer "
                    "INSUFFICIENT_EVIDENCE.", "query": "", "relevant": [], "expect_abstain": True})
    data = {
        "_instructions": [
            "Read the .txt transcripts first (one per alias in `recordings`).",
            "For each query: write a question in `query`. In `relevant`, give the alias of the transcript that answers it "
            "(`recording_id`: \"A\" or \"B\") and, in `contains`, copy 3-6 consecutive words from the answering passage "
            "exactly as written in the transcript (case does not matter). Add more entries to `relevant` if several "
            "passages answer it.",
            "Leave a query's text empty to skip it. The abstention query needs no `relevant`.",
            "Write the questions in English. Use at least 5 filled queries for a meaningful result.",
            "Run: python -m meeting_rag.cli eval --queries <this file> --report <report.json>",
        ],
        "recordings": recs,
        "queries": queries,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return {"file": str(path), "recordings": len(recs), "query_slots": len(queries)}


def _find_span(manifest: Manifest, recording_id: str, phrase: str):
    """(original text span, number of current chunks containing it). Words must match in order; punctuation and
    case between them are tolerated, and the returned span is the stored text exactly as written."""
    words = re.findall(r"\w+", phrase, flags=re.UNICODE)
    if not words:
        return None, 0
    pattern = re.compile(r"[\W_]*".join(re.escape(w) for w in words), re.IGNORECASE | re.UNICODE)
    span, hits = None, 0
    for row in manifest.conn.execute("SELECT c.body FROM chunks c JOIN transcripts t USING(transcript_id) "
                                     "WHERE c.recording_id=? AND t.is_current=1", (recording_id,)):
        match = pattern.search(row["body"])
        if match:
            span, hits = span or match.group(0), hits + 1
    return span, hits


def add_query(manifest: Manifest, path, query: str, relevant=(), abstain=False) -> dict:
    """Append ONE human-dictated question to the labeling file. `relevant` = [(alias, words)] copied by the person from
    the transcript; each phrase is verified against the stored chunks (a phrase that is not there is rejected, never
    guessed or repaired). Nothing is invented: the question text is written exactly as given. Returns counts only."""
    query = " ".join(query.split())
    if not query:
        raise ValueError("The question is empty")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    aliases = data.get("recordings", {})
    labels, matches = [], []
    if not abstain:
        if not relevant:
            raise ValueError("A question that has an answer needs at least one (alias, words) pair")
        for alias, phrase in relevant:
            if alias not in aliases:
                raise ValueError(f"Unknown transcript alias {alias!r}; available: {sorted(aliases)}")
            span, hits = _find_span(manifest, aliases[alias], phrase)
            if not hits:
                raise ValueError(f"The words were not found in any chunk of transcript {alias}. Copy 3-6 consecutive "
                                 "words exactly as they appear (they must not cross a paragraph break).")
            labels.append({"recording_id": alias, "contains": span})
            matches.append(hits)
    data["queries"].append({"type": "abstention" if abstain else "human", "query": query, "relevant": labels,
                            "expect_abstain": bool(abstain)})
    _write_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    filled = sum(1 for q in data["queries"] if q.get("query", "").strip())
    return {"added": True, "abstention": bool(abstain), "labels": len(labels), "matching_chunks": matches,
            "filled_queries": filled}
