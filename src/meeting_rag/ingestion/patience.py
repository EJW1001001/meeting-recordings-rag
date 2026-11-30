"""Patient retry policy for transient gateway failures (502/503/504, timeouts, 429) and the bounded `watch` loop.

- Backoff: exponential with a cap and jitter; the total waiting per download call is bounded (`max_total_wait_s`).
  When it runs out the error is raised and the downloader records RETRYABLE_ERROR and keeps the .part + checkpoint.
- Only `GatewayError.retryable` errors are retried; a 404 / 401 / 403 / RANGE_INVALID is never retried here.
- `watch` re-runs a pass until nothing is pending or the deadline passes; it never loops forever and Ctrl+C stops it.
Clock, sleep and random are injected so tests are deterministic. Nothing here logs URLs, tokens or content.
"""
import random
import time
from dataclasses import dataclass, field

from ..core import statuses


@dataclass
class Patience:
    base_s: float = 2.0
    cap_s: float = 60.0
    jitter: float = 0.25                   # +/- fraction of the delay
    max_total_wait_s: float = 600.0        # per download() call
    rng: random.Random = field(default_factory=random.Random)

    def delay(self, attempt: int, retry_after=None) -> float:
        """Seconds to wait before retry number `attempt` (0-based). Retry-After wins but is capped."""
        if retry_after:
            try:
                return min(float(retry_after), self.cap_s)
            except (TypeError, ValueError):
                pass
        d = min(self.base_s * 2 ** attempt, self.cap_s)
        return max(0.0, d * (1 + self.jitter * (2 * self.rng.random() - 1)))


class WaitBudget:
    """Tracks the time one download call has spent waiting (sum of the injected sleeps, so tests need no clock)."""

    def __init__(self, patience: Patience):
        self.patience, self.waited, self.attempt = patience, 0.0, 0

    def next_delay(self, retry_after=None):
        """Delay for the next retry, or None when the total wait budget would be exceeded."""
        d = self.patience.delay(self.attempt, retry_after)
        if self.waited + d > self.patience.max_total_wait_s:
            return None
        self.attempt += 1
        self.waited += d
        return d

    def reset_attempts(self):
        """A range succeeded: the next failure starts the backoff from the short delay again (total stays bounded)."""
        self.attempt = 0


PENDING_MEDIA = (statuses.RETRYABLE_ERROR, statuses.MEDIA_RESOLVED, statuses.DISCOVERED, "NOT_CHECKED")


def pending_ids(manifest, cohort):
    """Recordings of the cohort whose video is still to be fetched (never checked, retryable or resolved; not downloaded)."""
    out = []
    for r in cohort:
        row = manifest.recording(r["recording_id"])
        if row["media_status"] in PENDING_MEDIA:
            out.append(r["recording_id"])
    return out


def watch(run_pass, count_pending, minutes, interval_s=180.0, sleep=time.sleep, clock=time.monotonic) -> dict:
    """Run `run_pass()` now and again every `interval_s` until `count_pending()` is 0 or `minutes` have passed.
    Returns counts only. KeyboardInterrupt stops cleanly (state is already checkpointed per range)."""
    deadline = clock() + minutes * 60
    summary = {"passes": 0, "pending_start": count_pending(), "pending_end": None, "stopped": "DEADLINE",
               "pass_results": []}
    try:
        while True:
            pending = count_pending()
            if pending == 0:
                summary["stopped"] = "ALL_DONE"
                break
            result = run_pass()
            summary["passes"] += 1
            summary["pass_results"].append(result)
            if count_pending() == 0:
                summary["stopped"] = "ALL_DONE"
                break
            if clock() + interval_s >= deadline:
                break                      # the next pass would start after the deadline
            sleep(interval_s)
    except KeyboardInterrupt:
        summary["stopped"] = "INTERRUPTED"
    summary["pending_end"] = count_pending()
    return summary
