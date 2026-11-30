"""Daily ingestion job: inventory delta -> ingest the new recordings -> optional ASR -> incremental embed -> report.

Every step is idempotent and failure-isolated: a failed step is recorded and later steps that are safe still run.
Hygiene: a lock file (no overlapping runs, stale locks recovered by age) and one JSON run record per run under
<data dir>/runs/ (statuses, counts, request count, duration; never ids, text or secrets).
Exit codes: 0 all good, 1 partial, 2 configuration problem, 3 another run in progress. The frozen first15 cohort is
never touched: new recordings get selection_index >= 100 in a snapshot labelled daily-YYYYMMDD.
"""
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from ..core import config, statuses
from ..rag.query_engine import start_ms_of
from ..storage.manifest import Manifest
from . import batch, inventory, transcript

EXIT_OK, EXIT_PARTIAL, EXIT_CONFIG, EXIT_BUSY = 0, 1, 2, 3
LOCK_NAME = "job.lock"
STALE_LOCK_S = 6 * 3600
REFETCH = ("NOT_CHECKED", statuses.TRANSCRIPT_UNRESOLVED, statuses.RETRYABLE_ERROR, statuses.AUTH_FAILED)
OK, FAILED, SKIPPED = "OK", "FAILED", "SKIPPED"
LATEST_MIN, LATEST_MAX = 1, 100
DEFAULT_LATEST = 10            # gateway owner: the max-records parameter defaults to 10; `all_records` is the explicit opt-out


def validate_latest(latest):
    """None (no limit) or a whole number 1..100 (bool is not a number here); anything else is a configuration problem."""
    if latest is None:
        return None
    if isinstance(latest, bool) or not isinstance(latest, int) or not LATEST_MIN <= latest <= LATEST_MAX:
        raise ValueError(f"latest must be a whole number between {LATEST_MIN} and {LATEST_MAX}")
    return latest


def select_latest(listed, mapping, latest):
    """Pick the `latest` most recent recordings of `listed` (id -> row) by start time, newest first. The start time is the
    stored (sanitized) one, read like rag/query_engine does; ties keep list order; recordings without a usable start
    time sort last (never dropped silently). Returns (ids, counts)."""
    ordered = []
    for pos, (rid, row) in enumerate(listed.items()):
        ms = start_ms_of(json.dumps({"start_time": row["metadata"].get(mapping["start_time_field"])}))
        ordered.append((ms is None, -(ms or 0), pos, rid))
    ordered.sort()
    chosen = ordered[:latest]
    return [t[3] for t in chosen], {"listed": len(ordered), "listed_without_start_time": sum(t[0] for t in ordered),
                                    "considered": len(chosen), "considered_without_start_time": sum(t[0] for t in chosen),
                                    "skipped_older": len(ordered) - len(chosen)}


class _ConfigProblem(Exception):
    pass


def _now():
    return datetime.now(timezone.utc)


def _stamp(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


class JobLock:
    """O_EXCL lock file holding only a UTC timestamp. A lock older than `stale_after_s` is taken over."""

    def __init__(self, path, clock=_now, stale_after_s=STALE_LOCK_S):
        self.path, self.clock, self.stale_after_s = Path(path), clock, stale_after_s
        self.recovered_stale = False

    def _age_s(self):
        try:
            written = datetime.strptime(self.path.read_text(encoding="utf-8").strip(), "%Y-%m-%dT%H:%M:%SZ")
            return (self.clock() - written.replace(tzinfo=timezone.utc)).total_seconds()
        except (OSError, ValueError):
            return float("inf")            # unreadable/garbled lock: treat as stale

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if self._age_s() <= self.stale_after_s:
                    return False
                self.path.unlink(missing_ok=True)
                self.recovered_stale = True
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(_stamp(self.clock()))
            return True
        return False

    def release(self):
        self.path.unlink(missing_ok=True)


def _known_ids(db_path) -> set:
    """Read-only look at the manifest (dry run must not create or change anything)."""
    if not Path(db_path).exists():
        return set()
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        return {r[0] for r in conn.execute("SELECT recording_id FROM recordings")}
    except sqlite3.Error:
        return set()
    finally:
        conn.close()


def _pending(manifest):
    """Recordings added after the frozen cohort whose native transcript is still to be fetched, grouped by snapshot."""
    marks = ",".join("?" * len(REFETCH))
    rows = manifest.conn.execute(f"SELECT recording_id, snapshot_id FROM recordings WHERE selection_index>=? "
                                 f"AND transcript_status IN ({marks}) ORDER BY selection_index",
                                 (inventory.FIRST_INDEX, *REFETCH)).fetchall()
    grouped = {}
    for r in rows:
        grouped.setdefault(r["snapshot_id"], []).append(r["recording_id"])
    return grouped


def _step(record, name, fn):
    """Run one step; any exception is recorded by type only and never stops the later steps."""
    started = time.monotonic()
    try:
        res = fn()
        res.setdefault("status", OK)
    except Exception as exc:    # noqa: BLE001 - failure isolation; no message (could hold a URL or text)
        res = {"status": FAILED, "error": type(exc).__name__}
    res["seconds"] = round(time.monotonic() - started, 2)
    record["steps"][name] = res
    return res


def run_job(client, data_dir, pilot, org_id, *, mode="live", dry_run=False, max_videos=0, latest=None, all_records=False, asr=None, embed=True,
            embedder_factory=None, index_name="minilm", patience=None, retry_failed=False, sleep=time.sleep, clock=_now,
            stale_lock_s=STALE_LOCK_S) -> dict:
    """Run the whole job. Returns the run record (also written to <data_dir>/runs/ unless dry_run) with `exit_code`.
    latest: max number of recordings extracted = the N most recent listed (by start time); None means the default (10).
    all_records=True removes the cap (deliberate backfill) and cannot be combined with `latest`.
    asr: callable(recording_row) -> dict, or None (step skipped). embedder_factory: () -> embedder (None = no embed); its vectors go to index/<index_name>.sqlite."""
    data_dir = Path(data_dir)
    validate_latest(latest)
    if all_records and latest is not None:
        raise ValueError("latest and all_records are mutually exclusive")
    if not all_records and latest is None:
        latest = DEFAULT_LATEST
    db_path = data_dir / "state" / "meeting_rag.sqlite"
    started_dt, t0 = clock(), time.monotonic()
    label = "daily-" + started_dt.strftime("%Y%m%d")
    record = {"schema": 1, "mode": mode, "dry_run": dry_run, "label": label, "latest": latest, "all": bool(all_records), "started_utc": _stamp(started_dt),
              "steps": {}, "exit_code": EXIT_OK}
    lock = JobLock(data_dir / LOCK_NAME, clock, stale_lock_s)
    if not dry_run:
        if not lock.acquire():
            record.update(exit_code=EXIT_BUSY, note="another run is in progress")
            return record
        record["stale_lock_recovered"] = lock.recovered_stale
    manifest = None
    requests_before = getattr(client, "requests", 0)
    try:
        try:
            inventory.require_mapping(pilot)
        except config.ConfigError:
            raise _ConfigProblem from None
        manifest = None if dry_run else Manifest(db_path)
        ctx = {"new_ids": [], "snapshot_id": None}

        def inventory_delta():
            listed = inventory.listed_recordings(client.get_inventory(), pilot.gateway_mapping)
            known = _known_ids(db_path) if dry_run else None
            ids, extra = list(listed), {}
            if latest is not None:
                ids, extra = select_latest(listed, pilot.gateway_mapping, latest)
                record["latest_counts"] = extra
            if dry_run:
                return {"listed": len(listed), "would_add": len([i for i in ids if i not in known]), **extra}
            added = inventory.add_ids(manifest, pilot, listed, ids, label, org_id, observed=_stamp(clock()))
            ctx.update(new_ids=added["new"], snapshot_id=added["snapshot_id"])
            return {"listed": len(listed), "added": len(added["new"]), "already_known": len(added["known"]), **extra}

        def ingest_new():
            if dry_run:
                return {"status": SKIPPED, "note": "dry run: nothing fetched"}
            pending = _pending(manifest)
            counts, errors, processed = {}, 0, []
            for sid, ids in pending.items():
                out = batch.ingest(client, manifest, pilot, sid, max_videos=max_videos, only_ids=ids, sleep=sleep,
                                   patience=patience, retry_failed=retry_failed)
                processed += ids
                errors += sum("error" in s for s in out["per_recording"].values())
            for rid in processed:
                st = manifest.recording(rid)["transcript_status"]
                counts[st] = counts.get(st, 0) + 1
            unavailable = sum(n for st, n in counts.items() if st != statuses.NATIVE_AVAILABLE)
            res = {"processed": len(processed), "transcript_status": counts, "unavailable": unavailable,
                   "recording_errors": errors}
            res["status"] = FAILED if errors else OK
            return res

        def asr_step():
            if asr is None:
                return {"status": SKIPPED, "note": "ASR not requested or no engine available"}
            if dry_run:
                return {"status": SKIPPED, "note": "dry run"}
            ids = [r["recording_id"] for r in manifest.conn.execute(
                "SELECT recording_id FROM recordings WHERE selection_index>=? AND transcript_status IN (?,?,?)",
                (inventory.FIRST_INDEX, *batch.ASR_PENDING))]
            counts = {}
            for rid in ids:
                st = transcript.run_asr(manifest, rid, asr, pilot)["status"]
                counts[st] = counts.get(st, 0) + 1
            return {"candidates": len(ids), "results": counts}

        def embed_step():
            if not embed or embedder_factory is None:
                return {"status": SKIPPED, "note": "embedding disabled"}
            if dry_run:
                return {"status": SKIPPED, "note": "dry run"}
            from ..rag import indexing
            from ..rag.vector_index import LocalVectorIndex
            probe = embedder_factory()
            path = data_dir / "index" / f"{index_name}.sqlite"      # same file as `cli embed --model minilm`
            path.parent.mkdir(parents=True, exist_ok=True)
            index = LocalVectorIndex(path)
            try:
                health = indexing.index_health(manifest, index)
                if health["ok"]:
                    return {"status": OK, "embedded": 0, "up_to_date": True, "vectors": health["vectors"]}
                out = indexing.build_index(manifest, probe, index)
                return {"embedded": out["embedded"], "deleted": out["deleted"], "vectors": out["index_count"],
                        "config_changed": out["config_changed"]}
            finally:
                index.close()

        def report_step():
            if dry_run:
                return {"status": SKIPPED}
            c = manifest.counts()
            return {"recordings": c["recordings"], "transcripts": c["transcripts"], "chunks": c["chunks"],
                    "integrity_problems": len(manifest.integrity_problems())}

        _step(record, "inventory_delta", inventory_delta)
        # a failed inventory still lets ingest retry recordings that were pending from earlier days
        _step(record, "ingest", ingest_new)
        _step(record, "asr", asr_step)
        _step(record, "embed", embed_step)
        _step(record, "report", report_step)
        steps = record["steps"].values()
        partial = any(s["status"] == FAILED for s in steps) or record["steps"]["ingest"].get("unavailable", 0) > 0
        record["exit_code"] = EXIT_PARTIAL if partial else EXIT_OK
    except _ConfigProblem:
        record.update(exit_code=EXIT_CONFIG, note="gateway_mapping has UNKNOWN fields")
    except Exception as exc:       # noqa: BLE001 - e.g. the manifest could not be opened
        record.update(exit_code=EXIT_PARTIAL, error=type(exc).__name__)
    finally:
        if manifest is not None:
            manifest.close()
        if not dry_run:
            lock.release()
        record["requests"] = getattr(client, "requests", 0) - requests_before
        record["duration_s"] = round(time.monotonic() - t0, 2)
        record["finished_utc"] = _stamp(clock())
    if not dry_run and record["exit_code"] != EXIT_BUSY:
        runs = data_dir / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        path = runs / f"job-{started_dt.strftime('%Y%m%dT%H%M%SZ')}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    return record
