"""Offline tests: patient retry (502/503/504/timeouts), resumable download, bounded watch loop. Fake gateway, injected
sleep/clock/random: nothing sleeps and nothing touches the network."""
import dataclasses
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.core import config, statuses  # noqa: E402
from meeting_rag.core.errors import GatewayError  # noqa: E402
from meeting_rag.ingestion import batch, downloader, patience as pat  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

C = 4 * 1024 * 1024
RID, ORG = "REC-1", "ORG"


def make_blob(size):
    head = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    return head + bytes((i * 7) % 251 for i in range(size - len(head)))


class Gateway:
    """video_range that fails with `error` for every range starting at or after `fail_from`, `failures` times
    (None = forever). Counts requests; `total_delta` simulates a source whose size changed."""

    def __init__(self, blob, fail_from=C, failures=None, error=None, total_delta=0):
        self.blob, self.fail_from, self.failures = blob, fail_from, failures
        self.error = error or GatewayError("UPSTREAM_ERROR", "bad gateway", 502)
        self.total_delta, self.calls, self.requests = total_delta, 0, 0

    def video_range(self, rid, lo, hi, sink):
        self.requests += 1
        if lo >= self.fail_from and (self.failures is None or self.calls < self.failures):
            self.calls += 1
            raise self.error
        sink.write(self.blob[lo:hi + 1])
        return len(self.blob) + self.total_delta


@pytest.fixture(autouse=True)
def fast_container_check(monkeypatch):
    monkeypatch.setattr(downloader, "container_check", lambda path: "FTYP_ONLY")


@pytest.fixture
def env(tmp_path):
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "test", "first15")
    m.upsert_recording(RID, ORG, "s", 0, {})
    yield m, tmp_path
    m.close()


def pilot(**kw):
    return dataclasses.replace(config.load_pilot(), **kw)


def policy(**kw):
    kw.setdefault("rng", random.Random(1))
    return pat.Patience(**kw)


def part_of(root):
    return root / "bronze" / "partial" / ORG / f"{RID}.mp4.part"


# ---- backoff policy -------------------------------------------------------------------------------
def test_backoff_is_exponential_capped_and_jittered():
    p = policy(base_s=2, cap_s=30, jitter=0.25)
    for attempt, nominal in [(0, 2), (1, 4), (2, 8), (3, 16), (4, 30), (9, 30)]:
        d = p.delay(attempt)
        assert nominal * 0.75 <= d <= nominal * 1.25 and d != nominal
    assert p.delay(0, retry_after="7") == 7 and p.delay(0, retry_after="999") == 30


def test_wait_budget_stops_when_total_wait_would_be_exceeded():
    b = pat.WaitBudget(policy(base_s=10, cap_s=10, jitter=0, max_total_wait_s=25))
    assert [b.next_delay(), b.next_delay(), b.next_delay()] == [10, 10, None]


# ---- download: 502 then success, 502 forever, 404, size change ---------------------------------------
def test_502_then_success_resumes_without_losing_bytes(env):
    m, root = env
    blob = make_blob(3 * C + 7)
    gw = Gateway(blob, fail_from=2 * C, failures=3)
    sleeps = []
    res = downloader.download(gw, m, RID, pilot(retry_limit=0), root, sleep=sleeps.append,
                              patience=policy(max_total_wait_s=600))
    assert res["status"] == "DOWNLOADED" and len(sleeps) == 3
    assert (root / "bronze" / "videos" / ORG / f"{RID}.mp4").read_bytes() == blob
    assert len(m.chunk_ranges(RID)) == 4


def test_502_forever_stops_at_the_wait_limit_and_keeps_the_partial(env):
    m, root = env
    gw = Gateway(make_blob(3 * C), fail_from=2 * C)
    sleeps = []
    res = downloader.download(gw, m, RID, pilot(), root, sleep=sleeps.append,
                              patience=policy(base_s=10, cap_s=10, jitter=0, max_total_wait_s=35))
    assert res["status"] == statuses.RETRYABLE_ERROR and res["next_offset"] == 2 * C
    assert sleeps == [10, 10, 10]                                  # 4th wait (40 > 35) is refused
    assert part_of(root).stat().st_size == 2 * C and len(m.chunk_ranges(RID)) == 2
    assert m.get_job(RID, "VIDEO_DOWNLOAD")["next_offset"] == 2 * C
    assert m.recording(RID)["media_status"] == statuses.RETRYABLE_ERROR
    gw.failures = 0                                                # gateway recovers: next call resumes at the checkpoint
    gw.calls = 1
    before = gw.requests
    assert downloader.download(gw, m, RID, pilot(), root, sleep=sleeps.append, patience=policy())["status"] == "DOWNLOADED"
    assert gw.requests - before == 2                               # 1 overlap probe + the one missing range


def test_network_timeout_error_is_retried_like_502(env):
    m, root = env
    gw = Gateway(make_blob(2 * C), error=GatewayError("UPSTREAM_ERROR", "network error (ReadTimeout)"), failures=2)
    res = downloader.download(gw, m, RID, pilot(), root, sleep=lambda s: None, patience=policy())
    assert res["status"] == "DOWNLOADED"


def test_404_is_not_retried_and_keeps_the_partial(env):
    m, root = env
    gw = Gateway(make_blob(3 * C), fail_from=C, error=GatewayError("NOT_FOUND", "gone", 404))
    sleeps = []
    res = downloader.download(gw, m, RID, pilot(), root, sleep=sleeps.append, patience=policy())
    assert res["status"] == statuses.MEDIA_UNAVAILABLE and sleeps == []
    assert part_of(root).stat().st_size == C


def test_resume_revalidates_and_quarantines_when_the_total_changed(env):
    m, root = env
    blob = make_blob(3 * C)
    downloader.download(Gateway(blob, fail_from=C), m, RID, pilot(retry_limit=0), root, sleep=lambda s: None)
    assert part_of(root).stat().st_size == C
    changed = Gateway(blob, fail_from=10 ** 12, total_delta=1)
    res = downloader.download(changed, m, RID, pilot(), root, sleep=lambda s: None, patience=policy())
    assert res["status"] == statuses.SOURCE_INTEGRITY_ERROR and res["error_code"] == "SOURCE_CHANGED_SUSPECTED"
    assert not part_of(root).exists() and (root / "quarantine" / ORG / f"{RID}.mp4.part").exists()


def test_resume_starts_after_the_last_checkpointed_byte(env):
    m, root = env
    blob = make_blob(3 * C + 1)
    downloader.download(Gateway(blob, fail_from=2 * C), m, RID, pilot(retry_limit=0), root, sleep=lambda s: None)
    ok = Gateway(blob, fail_from=10 ** 12)
    downloader.download(ok, m, RID, pilot(), root, sleep=lambda s: None, patience=policy())
    assert part_of(root).exists() is False
    assert ok.requests == 3                                        # overlap + ranges at 2C and 3C only


# ---- watch loop ------------------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


def test_watch_retries_until_done_and_reports_counts_only(env):
    m, root = env
    blob = make_blob(2 * C)
    gw = Gateway(blob, fail_from=0, failures=4)
    clk = Clock()
    out = batch.ingest_watch(gw, m, pilot(retry_limit=0), "first15", minutes=60, interval_s=180,
                             patience=policy(max_total_wait_s=0), root=root, sleep=clk.sleep, clock=clk)
    assert out["stopped"] == "ALL_DONE" and out["pending_end"] == 0 and out["passes"] >= 2
    assert m.recording(RID)["media_status"] == statuses.MEDIA_DOWNLOADED
    assert all(s == 180 for s in clk.sleeps) and set(out) == {"passes", "pending_start", "pending_end", "stopped",
                                                             "pass_results"}


def test_watch_never_loops_forever(env):
    m, root = env
    gw = Gateway(make_blob(2 * C), fail_from=0)                    # 502 forever
    clk = Clock()
    out = batch.ingest_watch(gw, m, pilot(retry_limit=0), "first15", minutes=10, interval_s=180,
                             patience=policy(max_total_wait_s=0), root=root, sleep=clk.sleep, clock=clk)
    assert out["stopped"] == "DEADLINE" and out["pending_end"] == 1 and 1 <= out["passes"] <= 4
    assert clk.now <= 10 * 60


def test_watch_stops_cleanly_on_ctrl_c(env):
    clk = Clock()

    def interrupt(_):
        raise KeyboardInterrupt

    out = pat.watch(lambda: {}, lambda: 1, minutes=30, interval_s=60, sleep=interrupt, clock=clk)
    assert out["stopped"] == "INTERRUPTED" and out["passes"] == 1
