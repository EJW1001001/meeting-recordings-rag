"""Durable local job queue: idempotent enqueue, atomic leased claim, backoff, permanent failures, crash recovery. Offline, fake clock."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.core.errors import GatewayError  # noqa: E402
from meeting_rag.ingestion import jobqueue as q  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

T0 = datetime(2026, 11, 3, 12, 0, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)


def db(tmp_path):
    m = Manifest(tmp_path / "q.sqlite")
    q.ensure_schema(m.conn)
    return m


def row(conn, job_id):
    cur = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,))
    return dict(zip([d[0] for d in cur.description], cur.fetchone()))


def test_enqueue_is_idempotent_and_returns_the_same_job_id(tmp_path):
    m = db(tmp_path)
    a = q.enqueue(m.conn, "REC-1", "transcript", now=T0)
    assert q.enqueue(m.conn, "REC-1", "transcript", now=T0) == a
    assert q.enqueue(m.conn, "REC-1", "video", now=T0) != a
    assert q.enqueue(m.conn, "REC-1", "transcript", "v2", now=T0) != a
    assert q.status_counts(m.conn)["total"] == 3
    m.close()


def test_enqueue_rejects_unknown_type(tmp_path):
    m = db(tmp_path)
    try:
        q.enqueue(m.conn, "REC-1", "asr")
    except ValueError:
        pass
    else:
        raise AssertionError("asr jobs must not exist")
    m.close()


def test_two_workers_never_claim_the_same_job(tmp_path):
    m1 = db(tmp_path)
    m2 = Manifest(tmp_path / "q.sqlite")
    q.enqueue(m1.conn, "REC-1", "transcript", now=T0)
    first = q.claim(m1.conn, T0, 600)
    assert first is not None and first["status"] == q.RUNNING and first["attempts"] == 1
    assert q.claim(m2.conn, T0 + timedelta(seconds=1), 600) is None          # leased: not available to the other worker
    m1.close()
    m2.close()


def test_expired_lease_makes_a_running_job_reclaimable(tmp_path):
    m = db(tmp_path)
    jid = q.enqueue(m.conn, "REC-1", "video", now=T0)
    assert q.claim(m.conn, T0, 600)["job_id"] == jid                             # worker "crashes" here: never completed
    assert q.claim(m.conn, T0 + timedelta(seconds=599), 600) is None
    again = q.claim(m.conn, T0 + timedelta(seconds=601), 600)
    assert again["job_id"] == jid and again["attempts"] == 2
    m.close()


def test_crashed_job_over_the_attempt_limit_is_closed_not_looped(tmp_path):
    m = db(tmp_path)
    jid = q.enqueue(m.conn, "REC-1", "video", now=T0)
    now = T0
    for _ in range(q.MAX_ATTEMPTS):
        assert q.claim(m.conn, now, 10) is not None
        now += timedelta(seconds=11)
    assert q.claim(m.conn, now, 10) is None
    r = row(m.conn, jid)
    assert r["status"] == q.FAILED_PERMANENT and r["last_error_code"] == "LEASE_EXPIRED"
    m.close()


def test_retryable_failure_backs_off_then_succeeds(tmp_path):
    m = db(tmp_path)
    clock = Clock()
    jid = q.enqueue(m.conn, "REC-1", "transcript", now=T0)
    calls = []

    def flaky(rid):
        calls.append(clock())
        if len(calls) < 3:
            raise GatewayError("UPSTREAM_ERROR", "x", 502)
        return {"status": "NATIVE_AVAILABLE"}
    out = q.run_worker(m.conn, {"transcript": flaky}, 10, clock=clock, sleep=clock.sleep, rng=lambda: 0.0, wait=True)
    assert out == {"claimed": 3, q.RETRY_PENDING: 2, q.SUCCEEDED: 1}
    assert (calls[1] - calls[0]).total_seconds() == q.BACKOFF_BASE_S                     # 30 s
    assert (calls[2] - calls[1]).total_seconds() == q.BACKOFF_BASE_S * 2                 # 60 s: exponential
    r = row(m.conn, jid)
    assert r["status"] == q.SUCCEEDED and r["attempts"] == 3 and r["last_error_code"] is None
    m.close()


def test_without_wait_a_job_in_backoff_is_left_for_the_next_run(tmp_path):
    m = db(tmp_path)
    clock = Clock()
    jid = q.enqueue(m.conn, "REC-1", "transcript", now=T0)

    def boom(rid):
        raise GatewayError("RATE_LIMITED", "x", 429)
    assert q.run_worker(m.conn, {"transcript": boom}, 10, clock=clock, rng=lambda: 0.0) == {"claimed": 1, q.RETRY_PENDING: 1}
    assert row(m.conn, jid)["status"] == q.RETRY_PENDING
    m.close()


def test_retries_are_bounded(tmp_path):
    m = db(tmp_path)
    clock = Clock()
    jid = q.enqueue(m.conn, "REC-1", "video", now=T0)

    def boom(rid):
        raise GatewayError("UPSTREAM_ERROR", "x", 503)
    out = q.run_worker(m.conn, {"video": boom}, 20, clock=clock, sleep=clock.sleep, rng=lambda: 0.0, wait=True)
    r = row(m.conn, jid)
    assert r["status"] == q.FAILED_PERMANENT and r["attempts"] == q.MAX_ATTEMPTS and r["last_error_code"] == "UPSTREAM_ERROR"
    assert out["claimed"] == q.MAX_ATTEMPTS
    m.close()


def test_auth_and_forbidden_are_permanent_with_their_code(tmp_path):
    m = db(tmp_path)
    clock = Clock()
    a = q.enqueue(m.conn, "REC-1", "transcript", now=T0)
    b = q.enqueue(m.conn, "REC-2", "transcript", now=T0)
    errors = {"REC-1": GatewayError("FORBIDDEN", "x", 403), "REC-2": GatewayError("UNAUTHORIZED", "x", 401)}

    def deny(rid):
        raise errors[rid]
    out = q.run_worker(m.conn, {"transcript": deny}, 5, clock=clock)
    assert out == {"claimed": 2, q.FAILED_PERMANENT: 2}
    assert (row(m.conn, a)["last_error_code"], row(m.conn, b)["last_error_code"]) == ("FORBIDDEN", "UNAUTHORIZED")
    assert row(m.conn, a)["attempts"] == 1                                               # no retry, no bypass
    m.close()


def test_missing_transcript_waits_and_never_triggers_asr(tmp_path):
    m = db(tmp_path)
    seen = []
    q.enqueue(m.conn, "REC-1", "transcript", now=T0)

    def missing(rid):
        seen.append(rid)
        return {"status": "NATIVE_UNAVAILABLE"}
    out = q.run_worker(m.conn, {"transcript": missing, "asr": lambda r: seen.append("ASR")}, 5, clock=Clock())
    assert out == {"claimed": 1, q.WAITING_TRANSCRIPT: 1} and seen == ["REC-1"]
    m.close()


def test_already_done_work_is_skipped_unchanged(tmp_path):
    m = db(tmp_path)
    q.enqueue(m.conn, "REC-1", "transcript", now=T0)
    q.enqueue(m.conn, "REC-1", "video", now=T0)
    handlers = {"transcript": lambda r: {"status": "NATIVE_AVAILABLE", "skipped": True},
                "video": lambda r: {"status": "ALREADY_DOWNLOADED"}}
    assert q.run_worker(m.conn, handlers, 5, clock=Clock()) == {"claimed": 2, q.SKIPPED_UNCHANGED: 2}
    assert q.run_worker(m.conn, handlers, 5, clock=Clock()) == {"claimed": 0}            # finished jobs are not claimed again
    m.close()


def test_unexpected_handler_error_is_isolated_and_only_its_class_is_stored(tmp_path):
    m = db(tmp_path)
    clock = Clock()
    bad = q.enqueue(m.conn, "REC-1", "video", now=T0)
    q.enqueue(m.conn, "REC-2", "video", now=T0 + timedelta(seconds=1))

    def handler(rid):
        if rid == "REC-1":
            raise KeyError("secret transcript words")
        return {"status": "DOWNLOADED"}
    out = q.run_worker(m.conn, {"video": handler}, 5, clock=clock, rng=lambda: 0.0)
    assert out[q.SUCCEEDED] == 1 and out[q.RETRY_PENDING] == 1                            # the second job still ran
    assert row(m.conn, bad)["last_error_code"] == "KeyError"
    m.close()


def test_status_counts_are_counts_only(tmp_path):
    m = db(tmp_path)
    q.enqueue(m.conn, "REC-1", "transcript", now=T0)
    q.enqueue(m.conn, "REC-2", "video", now=T0)
    q.run_worker(m.conn, {"transcript": lambda r: {"status": "NATIVE_AVAILABLE"}}, 1, clock=Clock())
    counts = q.status_counts(m.conn)
    assert counts == {"by_status": {q.QUEUED: 1, q.SUCCEEDED: 1}, "by_type": {"transcript": 1, "video": 1}, "total": 2}
    m.close()
