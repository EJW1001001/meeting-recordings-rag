"""Records inventory: list EVERY recording, optionally filtered by date (gateway-owner request: "list the inventory of
all the records, with a timestamp parameter: one date, a date range, from here onwards, or up to here").

Sources
  manifest (default, no network): every recording stored in the local SQLite, whatever its snapshot (frozen cohort,
            extra/daily groups).
  gateway : ONE read-only GET of the recordings list through the existing connector (distinct ids only, same
            mapping and sanitizing as the inventory step); each row also says `in_manifest`. Nothing is downloaded.

Time semantics (all values UTC; the parsing helpers are the query engine's, `rag/query_engine.py`)
  * a naive date/datetime is UTC; a value with an offset is converted to UTC;
  * `date D`   = the whole UTC day D: 00:00:00.000 inclusive up to the next 00:00 exclusive; cannot be combined with
                 since / until / last_days;
  * `since D`  alone = from that moment on ("from here onwards"), inclusive;
  * `until D`  alone = up to that moment ("up to here"): a date-only value covers that whole day, a datetime is inclusive;
  * both       = a range; since after until fails closed;
  * `last_days N` = [now - N days, now], both inclusive, `now` injectable; cannot be combined with since / until;
  * bad dates and contradictory options raise RecordsError (CLI exit 2, API 422).
A recording without a start time is excluded from every date-filtered result and counted in `without_start_time`; an
unfiltered listing includes it with a null date. Output is sorted newest first, ties by id.

Cap: `limit` (default 10, 1..1000) is the maximum number of records returned; `all` returns every match. The header
states `limit`/`all`, `matched`, `returned` and `truncated`.

Transcript filter: `has` keeps recordings with a transcript, `no` keeps those without one. Manifest source: a current
transcript is stored. Gateway source: the gateway flag; an unknown flag (null) matches neither filter.

No transcript text, URL or secret is ever part of a record: ids, times, sizes and statuses only.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from . import inventory
from ..core import statuses
from ..rag import corpus, query_engine as qe

DAY_MS = 86_400_000
MAX_LIMIT = 1000
DEFAULT_LIMIT = 10              # gateway owner: the max-records parameter defaults to 10; `all_records` removes the cap
SOURCES = ("manifest", "gateway")
NO_RECORDS = "NO_RECORDS_IN_RANGE"
TIME_RULE = ("UTC; naive = UTC; date = whole UTC day; since inclusive (from here onwards); until as a date covers the "
             "whole day, as a datetime it is inclusive; last_days = [now - N days, now]")
_ORIGIN = {v: k for k, v in corpus.ORIGINS.items()}


class RecordsError(qe.QueryError):
    """Bad parameters or an unusable source; the message is safe to show (no transcript text, no secret)."""


def _iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{ms % 1000:03d}Z"


# ---- time bounds --------------------------------------------------------------------------------
def resolve_bounds(date=None, since=None, until=None, last_days=None, now=None):
    """(lo_ms, hi_ms) inclusive bounds, either may be None. Reuses the query engine's parsing."""
    if date is not None:
        if since is not None or until is not None or last_days is not None:
            raise RecordsError("date cannot be combined with since, until or last_days")
        lo = qe.parse_when(date, "date")
        lo -= lo % DAY_MS                                       # the UTC day that contains the moment
        return lo, lo + DAY_MS - 1
    return qe.resolve_range(since, until, last_days, now)


# ---- sources ------------------------------------------------------------------------------------
def _minutes(raw):
    return round(raw / 60000, 1) if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw >= 0 else None


def _local_video(path, media_status) -> bool:
    if not path or media_status != statuses.MEDIA_DOWNLOADED:
        return False
    try:
        return Path(path).is_file()
    except (OSError, ValueError):
        return False


def _record(rid, start_ms, meta, meeting_key, size, has_transcript, source, status, origin, media, local, label):
    when = qe.iso_utc(start_ms) if start_ms else None
    return {"short_id": corpus.short_id(rid), "recording_id": rid, "start_time_utc": when,
            "day": when[:10] if when else None, "duration_min": _minutes(meta.get("duration")),
            "meeting_key": meeting_key, "size_bytes": size, "has_transcript": has_transcript,
            "transcript_source": source, "transcript_status": status, "transcript_origin": origin,
            "media_status": media, "local_video": local, "snapshot_label": label, "_start_ms": start_ms}


def manifest_records(conn) -> list:
    rows = conn.execute(
        "SELECT r.recording_id AS rid, r.meeting_key AS mk, r.metadata_json AS meta, r.verified_size_bytes AS size, "
        "r.video_path AS vp, r.media_status AS media, r.transcript_status AS tstatus, s.label AS label, "
        "t.origin AS origin FROM recordings r LEFT JOIN snapshots s ON s.snapshot_id = r.snapshot_id "
        "LEFT JOIN transcripts t ON t.recording_id = r.recording_id AND t.is_current = 1 "
        "ORDER BY r.recording_id").fetchall()
    out = []
    for r in rows:
        try:
            meta = json.loads(r["meta"] or "{}")
        except ValueError:
            meta = {}
        out.append(_record(r["rid"], qe.start_ms_of(r["meta"]), meta, r["mk"], r["size"], r["origin"] is not None,
                           "manifest", r["tstatus"], _ORIGIN.get(r["origin"]), r["media"],
                           _local_video(r["vp"], r["media"]), r["label"]))
    return out


def gateway_records(conn, client, pilot) -> list:
    """ONE client.get_inventory() call; distinct ids, same mapping/sanitizing as the inventory step."""
    inventory.require_mapping(pilot)
    mapping = pilot.gateway_mapping
    try:
        payload = client.get_inventory()
        listed = inventory.listed_recordings(payload, mapping)
    except (KeyError, TypeError, ValueError):
        raise RecordsError("the gateway list does not match the verified mapping (recordings wrapper or ids)") from None
    known = {r["rid"]: r for r in conn.execute(
        "SELECT r.recording_id AS rid, r.verified_size_bytes AS size, r.video_path AS vp, r.media_status AS media, "
        "r.transcript_status AS tstatus, s.label AS label FROM recordings r "
        "LEFT JOIN snapshots s ON s.snapshot_id = r.snapshot_id").fetchall()}
    out = []
    for rid in sorted(listed):
        meta = inventory.sanitize(listed[rid]["metadata"], mapping)
        flag = meta.get("transcript_flag")
        mine = known.get(rid)
        rec = _record(rid, qe.start_ms_of(json.dumps({"start_time": meta.get("start_time")})), meta,
                      meta.get("meeting_key"), mine["size"] if mine else None,
                      None if flag is None else bool(flag), "gateway_flag", mine["tstatus"] if mine else None, None,
                      mine["media"] if mine else None, _local_video(mine["vp"], mine["media"]) if mine else False,
                      mine["label"] if mine else None)
        rec["in_manifest"] = mine is not None
        out.append(rec)
    return out


# ---- listing ------------------------------------------------------------------------------------
def list_records(conn, source="manifest", date=None, since=None, until=None, last_days=None, transcript=None,
                 limit=None, client=None, pilot=None, now=None, all_records=False) -> dict:
    """The inventory. `transcript` is None (all), True (only with) or False (only without). `limit` = max records
    returned (default 10, 1..1000); all_records=True returns every match and cannot be combined with `limit`.
    The result states `truncated` so a capped list is never mistaken for the full one. Raises RecordsError."""
    if all_records and limit is not None:
        raise RecordsError("limit and all cannot be combined")
    if source not in SOURCES:
        raise RecordsError("source must be 'manifest' or 'gateway'")
    if limit is None and not all_records:
        limit = DEFAULT_LIMIT
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT):
        raise RecordsError(f"limit must be a whole number between 1 and {MAX_LIMIT}")
    try:
        lo, hi = resolve_bounds(date, since, until, last_days, now)
    except qe.QueryError as exc:
        raise RecordsError(str(exc)) from None
    if source == "gateway":
        if client is None or pilot is None:
            raise RecordsError("the gateway source is not configured")
        rows = gateway_records(conn, client, pilot)
    else:
        rows = manifest_records(conn)
    dated = lo is not None or hi is not None
    in_range = rows
    if dated:
        in_range = [r for r in rows if r["_start_ms"] is not None and (lo is None or r["_start_ms"] >= lo)
                    and (hi is None or r["_start_ms"] <= hi)]
    matched = in_range if transcript is None else [r for r in in_range if r["has_transcript"] is transcript]
    matched = sorted(matched, key=lambda r: (r["_start_ms"] is None, -(r["_start_ms"] or 0), r["recording_id"]))
    returned = matched[:limit] if limit is not None else matched
    counts = {"total": len(rows), "in_range": len(in_range), "matched": len(matched), "returned": len(returned),
              "without_start_time": sum(r["_start_ms"] is None for r in rows)}
    for r in returned:                                          # after counting: the helper key is not part of the output
        r.pop("_start_ms", None)
    if dated and not in_range:
        status = NO_RECORDS
    elif not rows:
        status = "NO_RECORDS"
    elif not matched:
        status = "NO_MATCHING_RECORDS"
    else:
        status = "OK"
    filters = {"date": date, "since": since, "until": until, "last_days": last_days,
               "since_utc": _iso_ms(lo) if lo is not None else None, "until_utc": _iso_ms(hi) if hi is not None else None,
               "transcript": {None: "any", True: "has", False: "no"}[transcript], "limit": limit, "all": bool(all_records),
               "time_rule": TIME_RULE}
    return {"source": source, "status": status, "filters": filters, "counts": counts, "truncated": len(returned) < len(matched),
            "records": returned}


def header(result: dict) -> dict:
    """The result without the records: counts and filters only."""
    return {k: v for k, v in result.items() if k != "records"}


def format_table(result: dict) -> str:
    """Compact table (no transcript text)."""
    c, f = result["counts"], result["filters"]
    lines = [f"source: {result['source']}   status: {result['status']}   range: {f['since_utc'] or '-'} .. {f['until_utc'] or '-'}",
             f"total {c['total']}, in range {c['in_range']}, matched {c['matched']}, returned {c['returned']}, "
             f"without start time {c['without_start_time']}",
             f"{'id':<9} {'start UTC':<20} {'min':>6} {'MB':>8} {'transcript':<10} {'media':<22} local"]
    for r in result["records"]:
        mb = f"{r['size_bytes'] / 1048576:.1f}" if r["size_bytes"] else "-"
        t = {True: "yes", False: "no", None: "?"}[r["has_transcript"]]
        mins = f"{r['duration_min']:.1f}" if r["duration_min"] is not None else "-"
        lines.append(f"{r['short_id']:<9} {r['start_time_utc'] or '-':<20} {mins:>6} {mb:>8} {t:<10} "
                     f"{(r['media_status'] or '-'):<22} {'yes' if r['local_video'] else 'no'}")
    if result["truncated"]:
        lines.append(f"showing {c['returned']} of {c['matched']}; use --all or --limit N")
    return "\n".join(lines)
