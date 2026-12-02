"""Freeze the first N distinct recordings of ONE gateway response (pilot specification sections 3-5).

Field names come from config/pilot.yaml `gateway_mapping`, verified against live responses; while any is UNKNOWN
this refuses to run. Only mapped, allowlisted fields are stored (never URLs or participant data). Sizes stay NULL
until a Range probe returns `Content-Range`; flags are not proof that a transcript or media can be resolved.
"""
import hashlib
import io
import json
import time
from datetime import datetime, timezone

from ..core import config, fingerprint, statuses
from ..core.errors import GatewayError

SELECTION_RULE = "first_distinct_gateway_response_order"


def choose_first_n(response, list_field, id_field, n=15):
    """Fail closed unless the fields match the actual deployed JSON contract."""
    if not isinstance(response, dict) or list_field not in response:
        raise ValueError("Verify the recordings list wrapper from live Gateway JSON")
    items = response[list_field]
    if not isinstance(items, list):
        raise ValueError("Recording list field must contain an array")
    chosen, seen = [], set()
    for row in items:
        if not isinstance(row, dict):
            raise ValueError("Non-object recording entry")
        rid = row.get(id_field)
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError("Recording ID missing; confirm mapped field")
        if rid in seen:
            continue
        seen.add(rid)
        chosen.append({"selection_index": len(chosen), "recording_id": rid, "metadata": row})
        if len(chosen) == n:
            break
    if len(chosen) != n:
        raise ValueError(f"SOURCE_COVERAGE_FAILURE: expected {n} distinct entries, found {len(chosen)}")
    return chosen


def sanitize(row: dict, mapping: dict) -> dict:
    """Keep only mapped, allowlisted fields. NONE = verified absent from the item -> null."""
    keep = ("meeting_key", "title", "start_time", "duration", "transcript_flag", "transcription_enabled",
            "summary_flag", "size_label")
    return {name: None if mapping.get(f"{name}_field") in (None, "NONE") else row.get(mapping[f"{name}_field"])
            for name in keep}


def _flag(value):
    return None if value is None else int(bool(value))


def meeting_titles(client, key: str = "meetingId") -> dict:
    """meeting key -> topic, ONLY for keys that appear exactly once in the meetings list. A recurring meeting key can
    cover many occurrences, so ambiguous keys are left without a title. `key` is the mapped `meeting_key_field`."""
    try:
        meetings = client.get_meetings().get("meetings", [])
    except (GatewayError, AttributeError, ValueError):
        return {}
    counts = {}
    for m in meetings:
        counts[m.get(key)] = counts.get(m.get(key), 0) + 1
    return {m[key]: m.get("topic") for m in meetings
            if isinstance(m, dict) and counts.get(m.get(key)) == 1 and m.get("topic")}


def run(client, manifest, pilot, org_id, limit=None, label=None, with_titles=True):
    """Live inventory: ONE GET /v1/recordings (+ one GET /v1/meetings for titles). Metadata only: no media and no
    transcript call. Returns (snapshot_id, rows, summary)."""
    require_mapping(pilot)
    m = pilot.gateway_mapping
    n = limit or pilot.inventory_limit
    payload = client.get_inventory()
    rows = choose_first_n(payload, m["recordings_list_field"], m["recording_id_field"], n)
    ids = [r["recording_id"] for r in rows]
    observed = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    snapshot_id = fingerprint.snapshot_id(observed, ids)
    manifest.upsert_snapshot(snapshot_id, len(rows), hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                             SELECTION_RULE, label, observed)
    titles = meeting_titles(client, m.get("meeting_key_field") or "meetingId") if with_titles else {}
    out = []
    for r in rows:
        meta = sanitize(r["metadata"], m)
        title = titles.get(meta.get("meeting_key"))
        manifest.upsert_recording(
            r["recording_id"], org_id, snapshot_id, r["selection_index"], {**meta, "title": title},
            meeting_key=meta.get("meeting_key"), title=title,
            flag_transcript_generated=_flag(meta.get("transcript_flag")),
            flag_transcription_enabled=_flag(meta.get("transcription_enabled")),
            flag_summary_generated=_flag(meta.get("summary_flag")), media_status=statuses.DISCOVERED)
        out.append({"recording_id": r["recording_id"], "selection_index": r["selection_index"], **meta})
    flags = [o["transcript_flag"] for o in out]
    summary = {"snapshot_id": snapshot_id, "label": label, "selected": len(out),
               "transcript_flag_true": sum(f is True for f in flags), "transcript_flag_false": sum(f is False for f in flags),
               "transcript_flag_unknown": sum(f is None for f in flags),
               "titles_resolved": sum(1 for r in out if titles.get(r.get("meeting_key"))),
               "source_bytes": "UNKNOWN until probe_media"}
    return snapshot_id, out, summary


FIRST_INDEX = 100          # after every recording of the frozen cohort, so positional aliases (A, B, ...) of old ones do not move


def listed_recordings(payload, mapping) -> dict:
    """recording_id -> {selection_index, recording_id, metadata} for EVERY distinct id of one list response (fails closed on a bad wrapper)."""
    distinct = len({r.get(mapping["recording_id_field"]) for r in payload[mapping["recordings_list_field"]]})
    return {r["recording_id"]: r for r in choose_first_n(
        payload, mapping["recordings_list_field"], mapping["recording_id_field"], distinct)}


def add_ids(manifest, pilot, listed, ids, label, org_id, observed=None) -> dict:
    """Add ONLY the not-yet-known `ids` (present in `listed`) as a NEW snapshot labelled `label`. Known rows keep their
    snapshot, state and selection index (the frozen cohort never moves); new rows get selection_index >= FIRST_INDEX.
    Returns {snapshot_id, new, known, missing}; no request is made here."""
    mapping = pilot.gateway_mapping
    missing = [i for i in ids if i not in listed]
    new = [i for i in ids if i in listed and manifest.recording(i) is None]
    known = [i for i in ids if i in listed and manifest.recording(i) is not None]
    snapshot_id = None
    if new:
        observed = observed or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        snapshot_id = fingerprint.snapshot_id(observed, new)
        manifest.upsert_snapshot(snapshot_id, len(new), hashlib.sha256(json.dumps(new).encode()).hexdigest(),
                                 "explicit_ids", label, observed)
        used = [r["selection_index"] for r in manifest.conn.execute("SELECT selection_index FROM recordings")]
        start = max([FIRST_INDEX - 1, *used]) + 1
        for offset, rid in enumerate(new):
            meta = sanitize(listed[rid]["metadata"], mapping)
            manifest.upsert_recording(
                rid, org_id, snapshot_id, start + offset, meta, meeting_key=meta.get("meeting_key"),
                flag_transcript_generated=_flag(meta.get("transcript_flag")),
                flag_transcription_enabled=_flag(meta.get("transcription_enabled")),
                flag_summary_generated=_flag(meta.get("summary_flag")), media_status=statuses.DISCOVERED)
    return {"snapshot_id": snapshot_id, "new": new, "known": known, "missing": missing}


def probe_media(client, manifest, recording_ids, pilot, sleep=time.sleep, pause_s=0.5) -> dict:
    """Size probe (manual v2 UC-03/UC-05): Range 0..size_probe_bytes-1 reveals the total via Content-Range without
    downloading the file. Rate-capped; a failure on one recording never stops the batch. Returns status counts."""
    counts = {}
    for i, rid in enumerate(recording_ids):
        current = manifest.recording(rid)
        if current is not None and current["media_status"] == statuses.MEDIA_DOWNLOADED:
            counts[statuses.MEDIA_DOWNLOADED] = counts.get(statuses.MEDIA_DOWNLOADED, 0) + 1   # never downgrade
            continue
        if i:
            sleep(pause_s)
        try:
            total = client.video_range(rid, 0, pilot.size_probe_bytes - 1, io.BytesIO())
            manifest.set_recording_status(rid, verified_size_bytes=total, media_status=statuses.MEDIA_RESOLVED)
            status = statuses.MEDIA_RESOLVED
        except GatewayError as exc:
            status = statuses.media_status(exc)
            manifest.set_recording_status(rid, media_status=status)
            manifest.log_event(rid, "MEDIA_PROBE_FAILED", {"code": exc.code, "http": exc.http_status})
        counts[status] = counts.get(status, 0) + 1
    return counts


SOURCE_CHANGED = "SOURCE_CHANGED_AFTER_DOWNLOAD"


def recheck_sources(client, manifest, pilot, sleep=time.sleep, pause_s=0.5) -> dict:
    """UC-08 after the download: ask the gateway for the total size of every DOWNLOADED video (one small ranged request each, no
    video is downloaded) and compare it with the size we verified. A different total marks `source_consistency` as
    SOURCE_CHANGED_AFTER_DOWNLOAD and logs an event; the stored file and the index are NOT touched or deleted. A failed request is
    counted as unreachable and changes nothing. Returns counts only. Not part of `ingest`: a normal rerun stays at 0 requests."""
    rows = manifest.conn.execute("SELECT recording_id, verified_size_bytes FROM recordings WHERE media_status=? "
                                 "AND verified_size_bytes IS NOT NULL ORDER BY recording_id", (statuses.MEDIA_DOWNLOADED,)).fetchall()
    counts = {"checked": 0, "unchanged": 0, "changed": 0, "unreachable": 0}
    for i, row in enumerate(rows):
        if i:
            sleep(pause_s)
        rid = row["recording_id"]
        try:
            total = client.video_range(rid, 0, pilot.size_probe_bytes - 1, io.BytesIO())
        except GatewayError as exc:
            counts["unreachable"] += 1
            manifest.log_event(rid, "SOURCE_RECHECK_FAILED", {"code": exc.code, "http": exc.http_status})
            continue
        counts["checked"] += 1
        if total == row["verified_size_bytes"]:
            counts["unchanged"] += 1
        else:
            counts["changed"] += 1
            manifest.set_recording_status(rid, source_consistency=SOURCE_CHANGED)
            manifest.log_event(rid, "SOURCE_CHANGED_AFTER_DOWNLOAD", {"stored_bytes": row["verified_size_bytes"], "gateway_bytes": total})
    return counts


def require_mapping(pilot):
    unknown = pilot.unknown_mappings()
    if unknown:
        raise config.ConfigError("gateway_mapping still UNKNOWN (inspect a sanitized live response first): "
                                 + ", ".join(unknown))
