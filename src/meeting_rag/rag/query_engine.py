"""Query engine: date-filtered, cross-video ranked search (owner requirement: "RAG first FILTERS videos in the date
range, then LOOPS the videos, finds the closest similarity, ranks all results and shows the TOP matches, each with a
LINK to the video and to the visual interface").

Order of work (the filter always comes BEFORE retrieval, so nothing outside the population is ever scored):
  1. population = every recording in the manifest;
  2. date filter (`since` / `until` / `last_days`) on the stored gateway start time;
  3. `latest N` = the N newest of those that have BOTH a size (verified_size_bytes > 0) AND usable content (a
     current transcript);
  4. for EACH remaining recording, `corpus.search_corpus` (the existing retrieval + evidence gate, unchanged) finds
     its closest passages;
  5. all passages of all videos are ranked together and the top K are returned.

Cross-video ranking: RRF scores are rank-based inside one retrieval, so they are not comparable between videos. The
engine therefore ranks by the gate's own signals: strength (strong before weak), then the dense cosine of the passage
(none = 0), then the keyword coverage. No score or threshold of the existing gate is changed.

Time rules. The gateway gives `startTimeinMs` (epoch milliseconds); the manifest keeps it as `start_time` in
`recordings.metadata_json`. A missing or non-numeric value means "no start time": such a recording is excluded from
date-filtered and `latest` runs and counted. Naive dates/datetimes are treated as UTC. `since` is inclusive. `until`
given as a date (YYYY-MM-DD) covers that whole day; given as a datetime it is inclusive of that exact moment.
`last_days N` = [now - N days, now], both ends inclusive. Output times are UTC.

Citations: when a recording is short enough that most of its chunks are candidates, adjacent candidates merge into one
long passage. The per-video pool is therefore the standard 20 (not the wide 50 of the corpus search), and a match cites
only the chunks that support its excerpt: the best chunk (most query terms, then most excerpt words) plus its immediate
neighbours inside the passage, at most MAX_CITED_CHUNKS. Gate verdicts and scores are not changed by the citation step.

Text exposure equals `search`: the same short excerpt per passage, never more. Links are only GENERATED here: the
gateway route needs the bearer token (never embedded), `local_video` exists only for a downloaded file that is there.
"""
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

from . import corpus, keyword as rag
from ..core import statuses

DEFAULT_TOP = 10
MAX_TOP = 50
MAX_PER_VIDEO = corpus.PASSAGES_PER_RECORDING
MAX_LATEST = 1000
MAX_LAST_DAYS = 3650
MAX_CITED_CHUNKS = 3            # a match cites its best chunk and at most one overlap neighbour on each side
PER_VIDEO_CANDIDATES = 20       # candidate pool when ONE recording is searched = the standard `search` pool (evidence default)
DEFAULT_LAB_URL = "http://127.0.0.1:8030"
NO_RECORDINGS = "NO_RECORDINGS_IN_RANGE"
TIME_RULE = ("naive values are UTC; since is inclusive; until as a date covers the whole day, as a datetime it is "
             "inclusive; last_days = [now - N days, now]")


class QueryError(corpus.CorpusError):
    """Bad query parameters (dates, counts); the message is safe to show."""


# ---- time ---------------------------------------------------------------------------------------
def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000) if dt.tzinfo else int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)


def parse_when(text, name: str, end_of_day: bool = False) -> int:
    """Epoch ms (UTC) of an ISO date or datetime. A date-only `until` (end_of_day) means the last millisecond of that
    day. Anything else fails closed with QueryError."""
    value = (text or "").strip() if isinstance(text, str) else ""
    if not value:
        raise QueryError(f"{name} is empty; use an ISO date (2026-10-28) or datetime (2026-10-28T09:30:00Z)")
    try:
        if len(value) == 10:
            day = datetime.combine(date.fromisoformat(value), datetime.min.time(), tzinfo=timezone.utc)
            return _ms(day + timedelta(days=1)) - 1 if end_of_day else _ms(day)
        return _ms(datetime.fromisoformat(value))
    except ValueError:
        raise QueryError(f"{name} is not a valid ISO date or datetime") from None


def start_ms_of(metadata_json) -> int | None:
    """Recording start (epoch ms) from the stored metadata, or None when absent / not a positive number."""
    try:
        raw = json.loads(metadata_json or "{}").get("start_time")
    except (ValueError, AttributeError):
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, str) and raw.strip().isdigit():
        raw = int(raw.strip())
    if isinstance(raw, float) and raw.is_integer():
        raw = int(raw)
    return raw if isinstance(raw, int) and raw > 0 else None


def iso_utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_range(since=None, until=None, last_days=None, now=None):
    """(since_ms, until_ms) inclusive bounds, either may be None; fails closed on bad or contradictory values."""
    if last_days is not None and (since is not None or until is not None):
        raise QueryError("use last_days OR since/until, not both")
    if last_days is not None:
        if isinstance(last_days, bool) or not isinstance(last_days, int) or not 1 <= last_days <= MAX_LAST_DAYS:
            raise QueryError(f"last_days must be a whole number between 1 and {MAX_LAST_DAYS}")
        moment = now or datetime.now(timezone.utc)
        return _ms(moment - timedelta(days=last_days)), _ms(moment)
    lo = parse_when(since, "since") if since is not None else None
    hi = parse_when(until, "until", end_of_day=True) if until is not None else None
    if lo is not None and hi is not None and lo > hi:
        raise QueryError("since is after until")
    return lo, hi


# ---- population ---------------------------------------------------------------------------------
def _rows(conn) -> list:
    return conn.execute(
        "SELECT r.recording_id AS rid, r.meeting_key AS meeting_key, r.metadata_json AS meta, "
        "r.verified_size_bytes AS size, r.video_path AS video_path, r.media_status AS media_status, "
        "EXISTS (SELECT 1 FROM transcripts t WHERE t.recording_id = r.recording_id AND t.is_current = 1) AS has_text "
        "FROM recordings r ORDER BY r.recording_id").fetchall()


def select_population(conn, since=None, until=None, last_days=None, latest=None, now=None):
    """(selected rows as dicts, counts). Rows are newest first when a date filter or `latest` is used."""
    if latest is not None and (isinstance(latest, bool) or not isinstance(latest, int) or not 1 <= latest <= MAX_LATEST):
        raise QueryError(f"latest must be a whole number between 1 and {MAX_LATEST}")
    lo, hi = resolve_range(since, until, last_days, now)
    dated = lo is not None or hi is not None
    rows = [{**dict(r), "start_ms": start_ms_of(r["meta"])} for r in _rows(conn)]
    counts = {"population": len(rows), "with_start_time": sum(r["start_ms"] is not None for r in rows),
              "without_start_time": sum(r["start_ms"] is None for r in rows)}
    ranged = rows
    if dated:
        ranged = [r for r in rows if r["start_ms"] is not None and (lo is None or r["start_ms"] >= lo)
                  and (hi is None or r["start_ms"] <= hi)]
    elif latest is not None:
        ranged = [r for r in rows if r["start_ms"] is not None]
    counts["excluded_no_start_time"] = counts["without_start_time"] if (dated or latest is not None) else 0
    counts["in_range"] = len(ranged)
    content = [r for r in ranged if r["has_text"]]
    counts["with_content"] = len(content)
    chosen = content
    if latest is not None:
        sized = [r for r in content if (r["size"] or 0) > 0]
        counts["with_size_and_content"] = len(sized)
        chosen = sorted(sized, key=lambda r: (-r["start_ms"], r["rid"]))[:latest]
    elif dated:
        chosen = sorted(content, key=lambda r: (-r["start_ms"], r["rid"]))
    counts["searched"] = len(chosen)
    return chosen, counts


# ---- links --------------------------------------------------------------------------------------
def links_for(row, chunk_nos=None, question=None) -> dict:
    """video: authorized gateway route (needs the bearer token, never embedded); local_video: only for a downloaded
    file that exists; lab: the visual lab link (generated only): ?recording=<id>[&chunks=30,31][&q=<question>], which the
    Visual Lab opens as its Pilot recording view with the cited chunks highlighted."""
    rid = row["rid"]
    base = (os.getenv("MEETING_GATEWAY_URL") or "").strip().rstrip("/")
    lab = (os.getenv("MEETING_LAB_URL") or DEFAULT_LAB_URL).strip().rstrip("/")
    local = None
    path = row.get("video_path")
    if path and row.get("media_status") == statuses.MEDIA_DOWNLOADED:
        try:
            if Path(path).is_file():
                local = Path(path).resolve().as_uri()
        except (OSError, ValueError):
            local = None
    lab_url = f"{lab}/?recording={quote(str(rid), safe='')}"
    if chunk_nos:
        lab_url += "&chunks=" + ",".join(str(int(n)) for n in chunk_nos)
    if question and question.strip():
        lab_url += "&q=" + quote(question.strip()[:500], safe="")
    return {"video": f"{base}/v1/recordings/{rid}/video" if base else None,
            "video_requires": "Authorization: Bearer <OAuth token> (not included)",
            "local_video": local, "lab": lab_url}


# ---- ranking ------------------------------------------------------------------------------------
def _key(p):
    s = p.get("scores") or {}
    dense = s.get("dense")
    cov = s.get("coverage", p["score"] if p["score_kind"] == "coverage" else 0.0)
    return (0 if p["strength"] == "strong" else 1, -(dense or 0.0), -(cov or 0.0))


def cite_chunks(conn, p, question) -> list:
    """chunk_nos that support the excerpt: the best chunk of the passage plus its immediate neighbours (<= 3)."""
    ids, nos = p["chunk_ids"], p["chunk_nos"]
    if len(ids) <= MAX_CITED_CHUNKS:
        return nos
    terms = set(rag.query_terms(question))
    words = set((p["excerpt"] or "").lower().split())
    marks = ",".join("?" * len(ids))
    bodies = {r[0]: (r[1] or "").lower().split() for r in conn.execute(
        f"SELECT chunk_id, body FROM chunks WHERE chunk_id IN ({marks})", ids)}
    def fit(i):
        toks = set(bodies.get(ids[i], ()))
        return (len(terms & toks), len(words & toks), -i)
    best = max(range(len(ids)), key=fit)
    lo = max(0, best - 1)
    return nos[lo:min(len(ids), best + 2)]


def _match(p, row, question=None) -> dict:
    s = p.get("scores")
    if s is not None and s.get("dense") is not None:
        score, kind = s["dense"], "dense_cosine"
    elif s is not None:
        score, kind = s["coverage"], "coverage"
    else:
        score, kind = p["score"], p["score_kind"]
    try:
        meta = json.loads(row["meta"] or "{}")
    except ValueError:
        meta = {}
    rid = row["rid"]
    when = iso_utc(row["start_ms"]) if row["start_ms"] else None
    out = {"score": score, "score_kind": kind, "evidence_status": "EVIDENCE_FOUND" if p["strength"] == "strong" else "PARTIAL",
           "short_id": corpus.short_id(rid), "recording_id": rid, "start_time_utc": when, "day": when[:10] if when else None, "duration": meta.get("duration"), "meeting_key": row["meeting_key"],
           "transcript_origin": p["transcript_origin"], "chunk_nos": p["cited_nos"]}
    if p["start_ms"] is not None:
        out["cited_start_ms"], out["cited_end_ms"] = p["start_ms"], p["end_ms"]
    if s is not None:
        out["scores"] = s
    out["excerpt"] = p["excerpt"]
    out["links"] = links_for(row, p["cited_nos"], question)
    return out


def run_query(conn, index, embedder, question, mode="hybrid", top=DEFAULT_TOP, per_video=1, since=None, until=None,
              last_days=None, latest=None, now=None, cfg=None) -> dict:
    """The query engine. Raises QueryError (a CorpusError) for bad parameters and ValueError for a bad mode."""
    if mode not in ("hybrid", "keyword"):
        raise ValueError("mode must be 'hybrid' or 'keyword'")
    if not isinstance(question, str) or not question.strip():
        raise QueryError("question is empty")
    if isinstance(top, bool) or not isinstance(top, int) or not 1 <= top <= MAX_TOP:
        raise QueryError(f"top must be a whole number between 1 and {MAX_TOP}")
    if isinstance(per_video, bool) or not isinstance(per_video, int) or not 1 <= per_video <= MAX_PER_VIDEO:
        raise QueryError(f"per_video must be a whole number between 1 and {MAX_PER_VIDEO}")
    chosen, counts = select_population(conn, since, until, last_days, latest, now)
    filters = {"since": since, "until": until, "last_days": last_days, "latest": latest, "mode": mode,
               "top": top, "per_video": per_video, "time_rule": TIME_RULE}
    found, index_check = [], None
    for row in chosen:                                            # the filter is already applied: loop the videos
        res = corpus.search_corpus(conn, index, embedder, question, mode, 1,
                                   corpus.CorpusFilters(recording_ids=(row["rid"],)), cfg,
                                   candidates=PER_VIDEO_CANDIDATES)
        index_check = res["checks"].get("index", index_check)
        for g in res["recordings"]:
            found += [(_key(p), row, {**p, "cited_nos": cite_chunks(conn, p, question)})
                      for p in g["passages"][:per_video]]
    found.sort(key=lambda t: (t[0], -(t[1]["start_ms"] or 0), t[1]["rid"]))
    matches = []
    for rank, (_, row, p) in enumerate(found[:top], start=1):
        matches.append({"rank": rank, **_match(p, row, question)})
    if counts["in_range"] == 0:
        status = NO_RECORDINGS
    elif matches:
        status = "EVIDENCE_FOUND" if any(m["evidence_status"] == "EVIDENCE_FOUND" for m in matches) else "PARTIAL"
    else:
        status = "INSUFFICIENT_EVIDENCE"
    counts["matches_returned"] = len(matches)
    out = {"question": question, "status": status, "answer_type": "RANKED_MATCHES_BY_RECORDING",
           "filters": filters, "counts": counts, "matches": matches}
    if index_check is not None:
        out["index"] = index_check
    return out


def header(result: dict) -> dict:
    """The result without the matches (no transcript text): safe to print when the matches go to a file."""
    return {k: v for k, v in result.items() if k != "matches"}


def format_table(result: dict) -> str:
    """Compact human table; no transcript text (open the video or lab link, or use --out for the excerpts)."""
    c = result["counts"]
    lines = [f"Question: {result['question']}   status: {result['status']}",
             f"Recordings: population {c['population']}, in range {c['in_range']}, with content {c['with_content']}, "
             f"searched {c['searched']}, without start time {c['excluded_no_start_time']}; matches {c['matches_returned']}",
             f"{'#':>2}  {'score':>6}  {'kind':<12} {'status':<14} {'day':<10} {'id':<9} {'chunk':<6} lab link"]
    for m in result["matches"]:
        lines.append(f"{m['rank']:>2}  {m['score']:>6.3f}  {m['score_kind']:<12} {m['evidence_status']:<14} {m['day'] or '-':<10} "
                     f"{m['short_id']:<9} {','.join(str(n) for n in m['chunk_nos']):<6} {m['links']['lab']}")
    return "\n".join(lines)
