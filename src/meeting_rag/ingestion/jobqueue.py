"""Durable local job queue (guide T6, sections 9.3 and 11.2): enqueue returns a job_id at once, a worker processes jobs later.

One `jobs` table in the same SQLite file (created here, `CREATE TABLE IF NOT EXISTS`). Concurrency is 1 by design; the claim is still
atomic (BEGIN IMMEDIATE) and leased, so two workers can never hold the same job and a worker that dies mid-job is recoverable: its lease
expires and the job is claimed again.

Statuses: QUEUED, RUNNING, RETRY_PENDING, SUCCEEDED, SKIPPED_UNCHANGED, WAITING_TRANSCRIPT, FAILED_PERMANENT.
Retryable (429, 5xx, timeouts, RETRYABLE_ERROR): RETRY_PENDING with exponential backoff + jitter, FAILED_PERMANENT after `max_attempts`.
401/403 and integrity errors: FAILED_PERMANENT with the code (operator action; no bypass). A missing native transcript is
WAITING_TRANSCRIPT: this queue NEVER triggers ASR. Rows hold ids, codes and counters only: no transcript text, no secrets.
"""
import hashlib
import random
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from ..core import statuses
from ..core.errors import GatewayError

QUEUED, RUNNING, RETRY_PENDING = "QUEUED", "RUNNING", "RETRY_PENDING"
SUCCEEDED, SKIPPED_UNCHANGED = "SUCCEEDED", "SKIPPED_UNCHANGED"
WAITING_TRANSCRIPT, FAILED_PERMANENT = "WAITING_TRANSCRIPT", "FAILED_PERMANENT"
JOB_TYPES = ("transcript", "video")
MAX_ATTEMPTS = 3
BACKOFF_BASE_S, BACKOFF_CAP_S = 30.0, 1800.0
LEASE_S = 1800

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY,
  recording_id TEXT NOT NULL,
  job_type TEXT NOT NULL CHECK(job_type IN ('transcript','video')),
  processing_version TEXT NOT NULL,
  status TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  next_attempt_utc TEXT,
  claimed_until_utc TEXT,
  last_error_code TEXT,
  created_utc TEXT NOT NULL,
  finished_utc TEXT
);
CREATE INDEX IF NOT EXISTS ix_jobs_status ON jobs(status);
"""


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@contextmanager
def _tx(conn):
    if conn.in_transaction:
        conn.commit()
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def ensure_schema(conn) -> None:
    conn.executescript(SCHEMA)


def job_key(recording_id: str, job_type: str, processing_version: str = "v1") -> str:
    return hashlib.sha256("|".join((recording_id, job_type, processing_version)).encode("utf-8")).hexdigest()


def enqueue(conn, recording_id: str, job_type: str, processing_version: str = "v1", now: datetime | None = None) -> str:
    """Idempotent: the same (recording, type, version) always returns the same job_id and never creates a second row."""
    if job_type not in JOB_TYPES:
        raise ValueError("job_type must be 'transcript' or 'video'")
    job_id = job_key(recording_id, job_type, processing_version)
    with _tx(conn):
        conn.execute("INSERT OR IGNORE INTO jobs (job_id, recording_id, job_type, processing_version, status, created_utc) "
                     "VALUES (?,?,?,?,?,?)", (job_id, recording_id, job_type, processing_version, QUEUED, _iso(now or _utcnow())))
    return job_id


def claim(conn, now: datetime | None = None, lease_s: int = LEASE_S, max_attempts: int = MAX_ATTEMPTS):
    """Atomically take the next due job (QUEUED, RETRY_PENDING whose time came, or RUNNING whose lease expired) or return None.
    A job whose lease expired after `max_attempts` claims is closed as FAILED_PERMANENT/LEASE_EXPIRED instead of looping forever."""
    now = now or _utcnow()
    stamp = _iso(now)
    with _tx(conn):
        conn.execute("UPDATE jobs SET status=?, last_error_code='LEASE_EXPIRED', finished_utc=? "
                     "WHERE status=? AND claimed_until_utc<=? AND attempts>=?", (FAILED_PERMANENT, stamp, RUNNING, stamp, max_attempts))
        row = conn.execute("SELECT job_id FROM jobs WHERE status=? OR (status=? AND next_attempt_utc<=?) OR (status=? AND claimed_until_utc<=?) "
                           "ORDER BY created_utc, job_id LIMIT 1", (QUEUED, RETRY_PENDING, stamp, RUNNING, stamp)).fetchone()
        if row is None:
            return None
        conn.execute("UPDATE jobs SET status=?, attempts=attempts+1, claimed_until_utc=?, next_attempt_utc=NULL WHERE job_id=?",
                     (RUNNING, _iso(now + timedelta(seconds=lease_s)), row[0]))
        cur = conn.execute("SELECT * FROM jobs WHERE job_id=?", (row[0],))
        return dict(zip([d[0] for d in cur.description], cur.fetchone()))


def finish(conn, job_id: str, status: str, code: str | None = None, now: datetime | None = None) -> None:
    with _tx(conn):
        conn.execute("UPDATE jobs SET status=?, last_error_code=?, claimed_until_utc=NULL, finished_utc=? WHERE job_id=?",
                     (status, code, _iso(now or _utcnow()), job_id))


def fail(conn, job_id: str, code: str, retryable: bool, now: datetime | None = None, max_attempts: int = MAX_ATTEMPTS,
         rng=random.random) -> str:
    """Record a failure. Retryable -> RETRY_PENDING with backoff base*2^(attempts-1) (capped) plus up to 25 % jitter, until `max_attempts`."""
    now = now or _utcnow()
    attempts = conn.execute("SELECT attempts FROM jobs WHERE job_id=?", (job_id,)).fetchone()[0]
    if not retryable or attempts >= max_attempts:
        finish(conn, job_id, FAILED_PERMANENT, code, now)
        return FAILED_PERMANENT
    delay = min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2 ** (attempts - 1))
    delay += delay * 0.25 * rng()
    with _tx(conn):
        conn.execute("UPDATE jobs SET status=?, last_error_code=?, claimed_until_utc=NULL, next_attempt_utc=? WHERE job_id=?",
                     (RETRY_PENDING, code, _iso(now + timedelta(seconds=delay)), job_id))
    return RETRY_PENDING


def status_counts(conn) -> dict:
    """Counts per status and per type: nothing else leaves the database."""
    out = {"by_status": {}, "by_type": {}}
    for status, n in conn.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status"):
        out["by_status"][status] = n
    for job_type, n in conn.execute("SELECT job_type, COUNT(*) FROM jobs GROUP BY job_type"):
        out["by_type"][job_type] = n
    out["total"] = sum(out["by_status"].values())
    return out


def classify(result: dict) -> tuple:
    """(job status, code, retryable) from a handler result using the status vocabulary of core/statuses.py and the downloader."""
    status = result.get("status")
    if result.get("skipped") or status == "ALREADY_DOWNLOADED":
        return SKIPPED_UNCHANGED, None, False
    if status in (statuses.NATIVE_AVAILABLE, statuses.ASR_AVAILABLE, "DOWNLOADED"):
        return SUCCEEDED, None, False
    if status == statuses.RETRYABLE_ERROR:
        return RETRY_PENDING, status, True
    if status in (statuses.AUTH_FAILED, statuses.ACCESS_DENIED):
        return FAILED_PERMANENT, status, False
    if status in (statuses.NATIVE_UNAVAILABLE, statuses.TRANSCRIPT_UNRESOLVED, statuses.ASR_NOT_ELIGIBLE, statuses.WAITING_FOR_VIDEO):
        return WAITING_TRANSCRIPT, status, False
    return FAILED_PERMANENT, str(status or "UNKNOWN_RESULT"), False


def _error_class(exc: BaseException) -> tuple:
    if isinstance(exc, GatewayError):
        return exc.code, exc.retryable
    return type(exc).__name__, True              # unexpected errors: class name only (never the message), retried a bounded number of times


def run_worker(conn, handlers: dict, max_jobs: int = 10, clock=_utcnow, sleep=time.sleep, lease_s: int = LEASE_S,
               max_attempts: int = MAX_ATTEMPTS, rng=random.random, wait: bool = False, max_wait_s: float = 3600.0) -> dict:
    """Process up to `max_jobs` claims, one at a time. handlers: {job_type: callable(recording_id) -> {"status": ...}}.
    wait=True sleeps until the next RETRY_PENDING job is due (at most `max_wait_s` in total); wait=False returns when nothing is due."""
    counts = {"claimed": 0}
    waited = 0.0
    while counts["claimed"] < max_jobs:
        job = claim(conn, clock(), lease_s, max_attempts)
        if job is None:
            due = conn.execute("SELECT MIN(next_attempt_utc) FROM jobs WHERE status=?", (RETRY_PENDING,)).fetchone()[0]
            if not wait or due is None:
                break
            delay = max(1.0, (datetime.strptime(due, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) - clock()).total_seconds())
            if waited + delay > max_wait_s:
                break
            sleep(delay)
            waited += delay
            continue
        counts["claimed"] += 1
        handler = handlers.get(job["job_type"])
        try:
            if handler is None:
                raise ValueError("no handler")
            status, code, retryable = classify(handler(job["recording_id"]))
        except Exception as exc:  # noqa: BLE001 - one job never stops the worker
            code, retryable = _error_class(exc)
            status = RETRY_PENDING if retryable else FAILED_PERMANENT
        if status in (RETRY_PENDING, FAILED_PERMANENT):
            final = fail(conn, job["job_id"], code, status == RETRY_PENDING, clock(), max_attempts, rng)
        else:
            finish(conn, job["job_id"], status, code, clock())
            final = status
        counts[final] = counts.get(final, 0) + 1
    return counts


def default_handlers(client, manifest, pilot, root=None, sleep=time.sleep) -> dict:
    """Handlers over the existing code: native transcript fetch (never ASR) and the bounded, resumable video download.
    Both skip work that is already done, so a re-run reports SKIPPED_UNCHANGED."""
    from . import downloader, transcript

    def do_transcript(recording_id):
        return transcript.fetch_native(client, manifest, recording_id, pilot)

    def do_video(recording_id):
        row = manifest.recording(recording_id)
        if row is not None and row["media_status"] == statuses.MEDIA_DOWNLOADED:
            return {"status": "ALREADY_DOWNLOADED"}
        return downloader.download(client, manifest, recording_id, pilot, root, sleep)

    return {"transcript": do_transcript, "video": do_video}
