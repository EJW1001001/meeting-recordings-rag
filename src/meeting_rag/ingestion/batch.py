"""Batch orchestration over a frozen cohort (pilot specification sections 5 and 8): ingest, transcribe, report.

Failure isolation: one recording failing, timing out or being unavailable never stops the others. Budgets
(max_videos, max_total_download_mib, max_single_video_mib, free disk) are never raised silently.
"""
import csv
import json
import time
from pathlib import Path

from ..core import config, statuses
from . import downloader, inventory, transcript
from ..storage.manifest import Manifest, utc_now

INGEST_EVENT = "INGEST_RUN"
ASR_PENDING = (statuses.NATIVE_UNAVAILABLE, statuses.WAITING_FOR_VIDEO, statuses.ASR_FAILED)
TERMINAL_MEDIA = (statuses.MEDIA_UNAVAILABLE, statuses.ACCESS_DENIED)   # source/permission problems: no blind retries
BLOCKING_MEDIA = TERMINAL_MEDIA + (statuses.SOURCE_INTEGRITY_ERROR,)    # retried only with retry_failed
CSV_COLUMNS = ["selection_index", "snapshot_id", "recording_id", "meeting_key", "recording_start_ms", "duration",
               "native_flag", "summary_flag", "size_source", "measured_bytes", "video_status", "transcript_status",
               "transcript_origin", "video_sha256", "error_code"]


def _cohort(manifest: Manifest, snapshot):
    sid = manifest.resolve_snapshot(snapshot)
    if sid is None:
        raise ValueError("Unknown snapshot; run inventory first")
    return sid, manifest.snapshot_recordings(sid)


def is_in_progress(rec) -> bool:
    """True when the listing reported a negative duration (-1 = recording still in progress). Nothing is requested for it; the next
    inventory refresh carries the real duration and the recording is then processed normally."""
    try:
        duration = json.loads(rec["metadata_json"] or "{}").get("duration")
    except (ValueError, TypeError):
        return False
    return isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration < 0


def ingest(client, manifest: Manifest, pilot, snapshot, max_videos=0, dry_run=False, root=None, sleep=time.sleep,
           asr=None, retry_failed=False, smallest_first=False,
           needs_asr_only=False, patience=None, only_ids=None, video_only=False, chunk_kib=None,
           pacing_seconds=0) -> dict:
    """Per recording: size probe -> native transcript -> bounded video download (up to max_videos and the volume
    budget). dry_run = size probes only (no transcript text stored, no video download).
    Re-running skips completed stages, so a second identical run creates nothing new.
    patience: patience.Patience for 502/timeouts. only_ids / video_only: restrict to given recordings and skip the
    transcript and ASR steps (used by the watch loop). chunk_kib / pacing_seconds: see downloader.download."""
    pilot = pilot or config.load_pilot()
    if chunk_kib is not None or pacing_seconds:      # strict validation before any request
        config.validate_transfer(4096 if chunk_kib is None else chunk_kib, pacing_seconds)
    sid, cohort = _cohort(manifest, snapshot)
    if only_ids is not None:
        cohort = [r for r in cohort if r["recording_id"] in set(only_ids)]
    if needs_asr_only:       # only recordings whose native transcript is verified missing and still need local ASR
        cohort = [r for r in cohort if r["transcript_status"] in ASR_PENDING]
    if smallest_first:       # known sizes ascending, unknown last: the first download is the cheapest one
        cohort = sorted(cohort, key=lambda r: (r["verified_size_bytes"] is None, r["verified_size_bytes"] or 0))
    started = time.monotonic()
    out = {"snapshot_id": sid, "selected": len(cohort), "dry_run": dry_run, "videos_downloaded": 0,
           "bytes_downloaded": 0, "skipped_known_unavailable": 0, "per_recording": {}}
    budget = pilot.max_total_download_mib * config.MIB
    requests_before = getattr(client, "requests", 0)
    if dry_run:
        probe = inventory.probe_media(client, manifest, [r["recording_id"] for r in cohort], pilot, sleep)
        out["probe"] = probe
        sized = [manifest.recording(r["recording_id"]) for r in cohort]
        out["planned_download_bytes"] = sum(r["verified_size_bytes"] or 0 for r in sized)
        out["over_total_budget"] = out["planned_download_bytes"] > budget
        out["requests"] = getattr(client, "requests", 0) - requests_before
        return out
    for rec in cohort:
        rid = rec["recording_id"]
        steps = {}
        if is_in_progress(rec):          # the recipe inventory shows duration = -1 while Platform is still recording or processing
            out["per_recording"][rid] = {"recording": "SKIPPED_IN_PROGRESS"}
            out["skipped_in_progress"] = out.get("skipped_in_progress", 0) + 1
            continue
        try:
            first = manifest.recording(rid)           # media first: "verified missing" needs resolvable media
            if first["verified_size_bytes"] is None and (first["media_status"] not in BLOCKING_MEDIA or retry_failed):
                inventory.probe_media(client, manifest, [rid], pilot, sleep, pause_s=0)
            refetch = ["NOT_CHECKED", statuses.TRANSCRIPT_UNRESOLVED, statuses.RETRYABLE_ERROR, statuses.AUTH_FAILED]
            if retry_failed:
                refetch.append(statuses.ACCESS_DENIED)
            now = manifest.recording(rid)
            known_dead = (now["transcript_status"] == statuses.TRANSCRIPT_UNRESOLVED and now["media_status"] in TERMINAL_MEDIA
                          and not retry_failed)       # source detail is empty: asking again only repeats the same 404
            if video_only:
                pass
            elif rec["transcript_status"] in refetch and known_dead:
                steps["transcript"] = "SKIPPED_KNOWN_UNAVAILABLE"      # visible, so a quiet rerun is not mistaken for "all fine"
                out["skipped_known_unavailable"] += 1
            elif rec["transcript_status"] in refetch:
                steps["transcript"] = transcript.fetch_native(client, manifest, rid, pilot)["status"]
            current = manifest.recording(rid)
            if out["videos_downloaded"] < max_videos and current["media_status"] != statuses.MEDIA_DOWNLOADED:
                if current["media_status"] in BLOCKING_MEDIA and not retry_failed:   # known problem: not re-requested
                    steps["video"] = "SKIPPED_" + current["media_status"]
                else:
                    if current["verified_size_bytes"] is None:        # size first, so budgets can be enforced
                        inventory.probe_media(client, manifest, [rid], pilot, sleep, pause_s=0)
                        current = manifest.recording(rid)
                        if current["media_status"] != statuses.MEDIA_RESOLVED:
                            steps["video"] = current["media_status"]
                            current = None
                    if current is not None:
                        if out["bytes_downloaded"] + (current["verified_size_bytes"] or 0) > budget:
                            steps["video"] = "SKIPPED_TOTAL_BUDGET"
                        else:       # RETRYABLE_ERROR / AUTH_FAILED with a checkpoint resume from the stored offset
                            res = downloader.download(client, manifest, rid, pilot, root, sleep, patience=patience,
                                                    chunk_kib=chunk_kib, pacing_seconds=pacing_seconds)
                            steps["video"] = res["status"]
                            if res["status"] == "DOWNLOADED":
                                out["videos_downloaded"] += 1
                                out["bytes_downloaded"] += res["source_bytes"]
            if asr is not None and not video_only:
                after = manifest.recording(rid)
                if after["transcript_status"] in ASR_PENDING:
                    steps["asr"] = transcript.run_asr(manifest, rid, asr, pilot)["status"]
        except Exception as exc:   # noqa: BLE001 - isolate the recording; record only the type
            steps["error"] = type(exc).__name__
        out["per_recording"][rid] = steps
    out["requests"] = getattr(client, "requests", 0) - requests_before
    out["seconds"] = round(time.monotonic() - started, 1)
    manifest.log_event(None, INGEST_EVENT, {"counts": _stable_counts(manifest), "requests": out["requests"],
                                            "videos_downloaded": out["videos_downloaded"],
                                            "bytes_downloaded": out["bytes_downloaded"]})
    return out


def transcribe(manifest: Manifest, pilot, snapshot, asr) -> dict:
    """Local ASR ONLY for verified-missing native transcripts whose video is stored locally."""
    sid, cohort = _cohort(manifest, snapshot)
    counts = {}
    for rec in cohort:
        res = transcript.run_asr(manifest, rec["recording_id"], asr, pilot)
        counts[res["status"]] = counts.get(res["status"], 0) + 1
    return {"snapshot_id": sid, "results": counts}


def reindex(manifest: Manifest, pilot, snapshot) -> dict:
    """Rebuild chunks + FTS from stored current transcripts with the configured window (deterministic)."""
    from ..rag import chunking
    sid, cohort = _cohort(manifest, snapshot)
    manifest.drop_obsolete_chunks()
    written = indexed = 0
    for rec in cohort:
        row = manifest.conn.execute("SELECT transcript_id, normalized_text FROM transcripts WHERE recording_id=? "
                                    "AND is_current=1", (rec["recording_id"],)).fetchone()
        if not row:
            continue
        segs = [{"start_ms": s["start_ms"], "end_ms": s["end_ms"], "text": s["body"]} for s in manifest.conn.execute(
            "SELECT * FROM segments WHERE transcript_id=? ORDER BY segment_no", (row["transcript_id"],))]
        chunks = chunking.build_chunks(row["transcript_id"], rec["recording_id"],
                                       text=None if segs else row["normalized_text"], segments=segs or None,
                                       words_per=pilot.chunk_words, overlap=pilot.overlap_words)
        written += manifest.replace_chunks(row["transcript_id"], chunks)
        indexed += 1
    return {"snapshot_id": sid, "transcripts_indexed": indexed, "chunks_written": written}


def _stable_counts(manifest: Manifest) -> dict:
    """Row counts that must NOT change when the same batch runs again (events/attempt counters excluded)."""
    c = manifest.counts()
    return {k: v for k, v in c.items() if k not in ("ingest_events", "snapshots")}


def verify_idempotency(manifest: Manifest) -> dict:
    """Compare the last two INGEST_RUN events: same row counts and zero downloads/bytes in the second run."""
    rows = manifest.conn.execute("SELECT safe_details_json FROM ingest_events WHERE event_type=? ORDER BY event_id "
                                 "DESC LIMIT 2", (INGEST_EVENT,)).fetchall()
    if len(rows) < 2:
        return {"verified": False, "reason": "needs two ingest runs"}
    last, prev = (json.loads(r[0]) for r in rows)
    same = last["counts"] == prev["counts"]
    quiet = last["videos_downloaded"] == 0 and last["bytes_downloaded"] == 0
    return {"verified": same and quiet, "row_counts_equal": same, "second_run_downloaded_nothing": quiet,
            "second_run_requests": last["requests"]}


def report(manifest: Manifest, pilot, snapshot, out_dir: Path | None = None, with_idempotency=False) -> dict:
    """Redacted aggregate report + pilot_inventory.csv (opaque ids only; no transcript text, no secrets)."""
    sid, cohort = _cohort(manifest, snapshot)
    out_dir = Path(out_dir or config.REPORTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in cohort:
        t = manifest.conn.execute("SELECT origin FROM transcripts WHERE recording_id=? AND is_current=1",
                                  (r["recording_id"],)).fetchone()
        meta = json.loads(r["metadata_json"])
        job = manifest.get_job(r["recording_id"], downloader.STAGE)
        rows.append({
            "selection_index": r["selection_index"], "snapshot_id": sid, "recording_id": r["recording_id"],
            "meeting_key": r["meeting_key"], "recording_start_ms": meta.get("start_time"),
            "duration": meta.get("duration"), "native_flag": r["flag_transcript_generated"],
            "summary_flag": r["flag_summary_generated"],
            "size_source": "CONTENT_RANGE" if r["verified_size_bytes"] is not None else "UNKNOWN",
            "measured_bytes": r["verified_size_bytes"], "video_status": r["media_status"],
            "transcript_status": r["transcript_status"], "transcript_origin": t["origin"] if t else None,
            "video_sha256": r["video_sha256"], "error_code": job["last_error_code"] if job else None})
    with (out_dir / "pilot_inventory.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tally = lambda key: {k: sum(1 for r in rows if r[key] == k) for k in sorted({r[key] for r in rows}, key=str)}  # noqa: E731
    summary = {
        "generated_at_utc": utc_now(), "snapshot_id": sid, "selected": len(rows),
        "probed_with_size": sum(r["measured_bytes"] is not None for r in rows),
        "source_resolvable": sum(r["video_status"] in (statuses.MEDIA_RESOLVED, statuses.MEDIA_DOWNLOADED) for r in rows),
        "downloaded_videos": sum(r["video_status"] == statuses.MEDIA_DOWNLOADED for r in rows),
        "downloaded_bytes": sum(r["measured_bytes"] or 0 for r in rows if r["video_status"] == statuses.MEDIA_DOWNLOADED),
        "planned_bytes_all_sized": sum(r["measured_bytes"] or 0 for r in rows),
        "media_status": tally("video_status"), "transcript_status": tally("transcript_status"),
        "native_transcripts": sum(r["transcript_origin"] == "PLATFORM_NATIVE" for r in rows),
        "asr_transcripts": sum(r["transcript_origin"] == "LOCAL_ASR" for r in rows),
        "chunks": manifest.counts()["chunks"], "integrity_problems": manifest.integrity_problems(),
        "unknown_sizes": sum(r["measured_bytes"] is None for r in rows),
        "live_media_coverage": "VERIFIED" if any(r["video_status"] == statuses.MEDIA_DOWNLOADED for r in rows)
        else "LIVE_MEDIA_COVERAGE_UNVERIFIED",
        "source_consistency": "BEST_EFFORT_UNVERSIONED"}
    if with_idempotency:
        summary["idempotency"] = verify_idempotency(manifest)
    (out_dir / "pilot_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def ingest_watch(client, manifest: Manifest, pilot, snapshot, minutes, interval_s=180.0, patience=None, root=None,
                 sleep=time.sleep, clock=time.monotonic, retry_failed=False, chunk_kib=None,
                 pacing_seconds=0) -> dict:
    """Retry the still-pending videos (RETRYABLE_ERROR / MEDIA_RESOLVED / DISCOVERED) every `interval_s` until none is
    left or `minutes` pass. Counts and statuses only. Budgets of `ingest` still apply on every pass."""
    from . import patience as patience_mod
    sid, cohort = _cohort(manifest, snapshot)
    count = lambda: len(patience_mod.pending_ids(manifest, cohort))      # noqa: E731

    def one_pass():
        ids = patience_mod.pending_ids(manifest, cohort)
        res = ingest(client, manifest, pilot, snapshot, max_videos=len(ids), root=root, sleep=sleep,
                     retry_failed=retry_failed, patience=patience, only_ids=ids, video_only=True,
                     chunk_kib=chunk_kib, pacing_seconds=pacing_seconds)
        return {"tried": len(ids), "downloaded": res["videos_downloaded"],
                "statuses": sorted(s.get("video", s.get("error", "-")) for s in res["per_recording"].values())}

    return patience_mod.watch(one_pass, count, minutes, interval_s, sleep, clock)
