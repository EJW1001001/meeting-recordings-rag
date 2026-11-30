"""Bounded, resumable MP4 download through <=4 MiB checked 206 ranges (pilot specification, sections 4.3, 5, 7).

- Each range is staged in its own temp file, fully validated, appended to `<id>.mp4.part` + fsync, and ONLY THEN
  checkpointed (download_chunks row + stage_jobs.next_offset in one transaction). The checkpoint is the truth.
- Restart: a .part longer than the checkpoint (crash between append and commit) is truncated to it; a shorter one is
  quarantined. The last committed range is re-hashed against the file and a small overlap is re-fetched from the
  source; any mismatch (bytes or total) quarantines the .part (SOURCE_INTEGRITY_ERROR). Nothing is concatenated blindly.
- Final consistency is always BEST_EFFORT_UNVERSIONED: the local hash validates our bytes, not that all ranges
  came from one upstream revision. The container is parsed with ffmpeg when available (else the ftyp box only).
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from ..core import config, fingerprint, statuses
from ..core.errors import GatewayError
from ..storage.manifest import Manifest, utc_now
from .patience import WaitBudget

STAGE = "VIDEO_DOWNLOAD"
OVERLAP_BYTES = 1024
HASH_BUFFER = 1024 * 1024
DISK_HEADROOM = 1.1


class DownloadResult(dict):
    """status: DOWNLOADED | ALREADY_DOWNLOADED | SKIPPED_TOO_LARGE | SKIPPED_INSUFFICIENT_DISK | RETRYABLE_ERROR |
    SOURCE_INTEGRITY_ERROR | FAILED | any media status of statuses.py (ACCESS_DENIED, AUTH_FAILED,
    MEDIA_UNAVAILABLE_SOURCE_DETAIL). Plain dict: safe to log (no URLs, no secrets)."""


def _safe(name: str) -> str:
    return fingerprint.key(name)[:16] if any(c in name for c in "/\\:") else name


def paths(root: Path, org_id: str, recording_id: str):
    safe = _safe(recording_id)
    return {"part": root / "bronze" / "partial" / org_id / f"{safe}.mp4.part",
            "final": root / "bronze" / "videos" / org_id / f"{safe}.mp4",
            "manifest": root / "bronze" / "manifests" / org_id / f"{safe}.json",
            "quarantine": root / "quarantine" / org_id / f"{safe}.mp4.part"}


def _sha256_file(path: Path, start=0, length=None) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(start)
        remaining = length
        while remaining is None or remaining > 0:
            block = f.read(HASH_BUFFER if remaining is None else min(HASH_BUFFER, remaining))
            if not block:
                break
            h.update(block)
            if remaining is not None:
                remaining -= len(block)
    return h.hexdigest()


def container_check(path: Path) -> str:
    """OK_FFMPEG: ffmpeg parsed the container and decoded a short window. FTYP_ONLY: ffmpeg unavailable, only the
    ftyp box was checked (decodability NOT verified). BAD: not a readable MP4."""
    with path.open("rb") as f:
        if f.read(12)[4:8] != b"ftyp":
            return "BAD"
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
    if not exe:
        return "FTYP_ONLY"
    try:
        r = subprocess.run([exe, "-nostdin", "-v", "error", "-i", str(path), "-t", "2", "-f", "null", "-"],
                           capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return "FTYP_ONLY"
    return "OK_FFMPEG" if r.returncode == 0 else "BAD"


def _fetch(client, recording_id, lo, hi, tmp: Path) -> int:
    with tmp.open("wb") as sink:
        total = client.video_range(recording_id, lo, hi, sink)
    if tmp.stat().st_size != hi - lo + 1:
        raise GatewayError("RANGE_INVALID", "staged range has the wrong length")
    if lo == 0:                     # first bytes of the file: must be an MP4 (bytes 4..8 == "ftyp")
        with tmp.open("rb") as f:
            if f.read(8)[4:8] != b"ftyp":
                raise GatewayError("MEDIA_MP4_SIGNATURE_MISSING", "first range is not an MP4 (no ftyp box)")
    return total


def _version(client) -> tuple:
    """(ETag, Last-Modified) of the last accepted range; (None, None) when the gateway sends neither."""
    meta = getattr(client, "last_range_meta", None) or {}
    return meta.get("etag"), meta.get("last_modified")


def _content_type_present(client):
    meta = getattr(client, "last_range_meta", None) or {}
    return meta.get("content_type_present")


def _fetch_retry(client, recording_id, lo, hi, tmp, retries, sleep, budget=None):
    """One range with retries. Default: `retries` short retries. With a WaitBudget (patient mode): exponential
    backoff with jitter until the total wait budget is spent. Only retryable errors; a 404 raises at once."""
    attempt = 0
    while True:
        try:
            result = _fetch(client, recording_id, lo, hi, tmp)
            if budget is not None:
                budget.reset_attempts()
            return result
        except GatewayError as exc:
            tmp.unlink(missing_ok=True)
            if not exc.retryable:
                raise
            if budget is not None:
                delay = budget.next_delay(exc.retry_after)
                if delay is None:
                    raise
            else:
                if attempt >= retries:
                    raise
                delay = min(float(exc.retry_after), 60.0) if exc.retry_after else min(2 ** attempt, 30) + 0.1 * attempt
            sleep(delay)
            attempt += 1


def download(client, manifest: Manifest, recording_id: str, pilot=None, root: Path | None = None,
             sleep=time.sleep, disk_free=None, patience=None, chunk_kib=None, pacing_seconds=0) -> DownloadResult:
    """patience: optional patience.Patience; retries 502/503/504/timeouts with capped, jittered backoff for up to
    its max_total_wait_s, then returns RETRYABLE_ERROR and keeps the .part + checkpoint (resume next call).
    chunk_kib (1..4096, default = pilot request size) and pacing_seconds (0..15, sleep before each range request after
    the probe) tune the transfer; the 4 MiB hard cap stays. Version headers (ETag / Last-Modified) of the first range
    are pinned in the manifest; a later difference, also after a resume, quarantines as SOURCE_CHANGED_SUSPECTED."""
    budget = WaitBudget(patience) if patience else None
    pilot = pilot or config.load_pilot()
    root = Path(root or config.DATA_DIR)
    rec = manifest.recording(recording_id)
    if rec is None:
        raise ValueError("Recording is not in the manifest; run inventory first")
    p = paths(root, rec["org_id"], recording_id)
    for key_ in ("part", "final", "manifest", "quarantine"):
        p[key_].parent.mkdir(parents=True, exist_ok=True)
    job = manifest.get_job(recording_id, STAGE)
    if rec["media_status"] == statuses.MEDIA_DOWNLOADED and p["final"].exists():
        return DownloadResult(status="ALREADY_DOWNLOADED", recording_id=recording_id)
    if p["final"].exists() and not p["part"].exists() and job and job["expected_total"] and \
            p["final"].stat().st_size == job["expected_total"] == job["next_offset"]:
        sha = _sha256_file(p["final"])      # crash after the rename or a status downgrade: finish the bookkeeping
        manifest.set_recording_status(recording_id, media_status=statuses.MEDIA_DOWNLOADED, video_path=str(p["final"]),
                                      video_sha256=sha, source_consistency="BEST_EFFORT_UNVERSIONED",
                                      verified_size_bytes=job["expected_total"])
        manifest.put_job(recording_id, STAGE, "SUCCEEDED", job["expected_total"], job["expected_total"])
        return DownloadResult(status="ALREADY_DOWNLOADED", recording_id=recording_id)

    if chunk_kib is None:
        chunk_kib = pilot.download_request_bytes // 1024
    chunk_kib, pacing_seconds = config.validate_transfer(chunk_kib, pacing_seconds)
    chunk = chunk_kib * 1024
    flags = {"chunk_kib": chunk_kib}
    pin = None
    tmp = p["part"].with_suffix(".chunk")
    committed = 0
    total = job["expected_total"] if job else None
    try:
        if p["part"].exists() and job and job["expected_total"] and job["next_offset"] > 0:
            committed = job["next_offset"]
            size = p["part"].stat().st_size
            if size < committed:
                return _quarantine(manifest, recording_id, p, total, "PART_SHORTER_THAN_CHECKPOINT")
            if size > committed:                      # crash between append and checkpoint: drop the torn tail
                with p["part"].open("r+b") as f:
                    f.truncate(committed)
            with p["part"].open("rb") as f:
                flags["signature_ok"] = f.read(8)[4:8] == b"ftyp"
            last = manifest.chunk_ranges(recording_id)[-1]
            if _sha256_file(p["part"], last["start_byte"], last["end_byte"] - last["start_byte"] + 1) != last["chunk_sha256"]:
                return _quarantine(manifest, recording_id, p, total, "LAST_CHUNK_HASH_MISMATCH")
            lo = max(0, committed - OVERLAP_BYTES)    # overlap against fresh source bytes
            fresh_total = _fetch_retry(client, recording_id, lo, committed - 1, tmp, pilot.retry_limit, sleep, budget)
            with p["part"].open("rb") as f:           # bounded: only the overlap window is read
                f.seek(lo)
                same = f.read(committed - lo) == tmp.read_bytes()
            tmp.unlink(missing_ok=True)
            if not same or fresh_total != total:
                return _quarantine(manifest, recording_id, p, total, "SOURCE_CHANGED_SUSPECTED")
            pin = manifest.source_version(recording_id)
            if pin is None:                           # transfer started before pinning existed: pin from this fetch
                pin = _version(client)
                manifest.put_source_version(recording_id, *pin)
            elif _version(client) != pin:
                return _quarantine(manifest, recording_id, p, total, "SOURCE_CHANGED_SUSPECTED")
            flags["content_type_ok"] = True
        else:
            p["part"].unlink(missing_ok=True)
            manifest.clear_chunks(recording_id)
            total = _fetch_retry(client, recording_id, 0, min(pilot.size_probe_bytes, chunk) - 1, tmp,
                                 pilot.retry_limit, sleep, budget)
            tmp.unlink(missing_ok=True)
            pin = _version(client)
            manifest.put_source_version(recording_id, *pin)
            flags.update(content_type_ok=True, signature_ok=True)    # a failed check raised before this point
            if _content_type_present(client) is not None:
                flags["content_type_present"] = _content_type_present(client)
            manifest.set_recording_status(recording_id, verified_size_bytes=total, media_status=statuses.MEDIA_RESOLVED)
            if total > pilot.max_single_video_mib * config.MIB:
                manifest.put_job(recording_id, STAGE, "SKIPPED_TOO_LARGE", 0, total)
                manifest.set_recording_status(recording_id, media_status=statuses.SKIPPED_BUDGET)
                return DownloadResult(status="SKIPPED_TOO_LARGE", recording_id=recording_id, source_bytes=total)
            free = (disk_free or (lambda d: shutil.disk_usage(d).free))(p["part"].parent)
            if free < total * DISK_HEADROOM:
                manifest.set_recording_status(recording_id, media_status=statuses.SKIPPED_BUDGET)
                return DownloadResult(status="SKIPPED_INSUFFICIENT_DISK", recording_id=recording_id, source_bytes=total)
            manifest.log_event(recording_id, "DOWNLOAD_STARTED", {"source_bytes": total, **_safe_flags(flags, pin)})

        while committed < total:
            hi = min(committed + chunk, total) - 1
            if pacing_seconds > 0:
                sleep(pacing_seconds)
            fresh_total = _fetch_retry(client, recording_id, committed, hi, tmp, pilot.retry_limit, sleep, budget)
            if fresh_total != total:
                tmp.unlink(missing_ok=True)
                return _quarantine(manifest, recording_id, p, total, "SOURCE_TOTAL_CHANGED")
            if _version(client) != pin:
                tmp.unlink(missing_ok=True)
                return _quarantine(manifest, recording_id, p, total, "SOURCE_CHANGED_SUSPECTED")
            sha = _sha256_file(tmp)
            with p["part"].open("ab") as out, tmp.open("rb") as src:
                shutil.copyfileobj(src, out, 64 * 1024)
                out.flush()
                os.fsync(out.fileno())
            tmp.unlink(missing_ok=True)
            manifest.commit_chunk(recording_id, committed, hi, total, sha, STAGE)
            committed = hi + 1
    except GatewayError as exc:
        tmp.unlink(missing_ok=True)
        return _failed(manifest, recording_id, exc, committed, total)
    return _finalize(manifest, recording_id, rec["org_id"], p, total, chunk, _safe_flags(flags, pin))


def _safe_flags(flags: dict, pin) -> dict:
    """Booleans and the chunk size only: never header values."""
    return {**flags, "version_headers_present": bool(pin and any(pin)), "source_version_headers_present": bool(pin and any(pin))}


def _failed(manifest, recording_id, exc: GatewayError, offset, total):
    status = statuses.media_status(exc)
    manifest.set_recording_status(recording_id, media_status=status)
    manifest.put_job(recording_id, STAGE, status, offset, total, exc.code, bump_attempt=True)
    manifest.log_event(recording_id, "DOWNLOAD_FAILED", {"code": exc.code, "http": exc.http_status})
    return DownloadResult(status=status, recording_id=recording_id, error_code=exc.code, next_offset=offset)


def _quarantine(manifest, recording_id, p, total, reason):
    if p["part"].exists():
        p["quarantine"].unlink(missing_ok=True)
        p["part"].replace(p["quarantine"])
    manifest.clear_chunks(recording_id)
    manifest.clear_source_version(recording_id)
    manifest.put_job(recording_id, STAGE, statuses.SOURCE_INTEGRITY_ERROR, 0, total, reason)
    manifest.set_recording_status(recording_id, media_status=statuses.SOURCE_INTEGRITY_ERROR)
    manifest.log_event(recording_id, "DOWNLOAD_FAILED", {"code": reason})
    return DownloadResult(status=statuses.SOURCE_INTEGRITY_ERROR, recording_id=recording_id, error_code=reason)


def _finalize(manifest, recording_id, org_id, p, total, chunk, flags=None):
    if p["part"].stat().st_size != total:
        return _quarantine(manifest, recording_id, p, total, "LENGTH_MISMATCH")
    check = container_check(p["part"])
    if check == "BAD":
        return _quarantine(manifest, recording_id, p, total, "NOT_A_READABLE_MP4")
    sha = _sha256_file(p["part"])
    p["part"].replace(p["final"])
    record = {"schema_version": "1.0", "org_id": org_id, "recording_id": recording_id, "source_bytes": total,
              "chunk_bytes": chunk, "completed_chunks": len(manifest.chunk_ranges(recording_id)), "local_sha256": sha,
              "container_check": check, "source_version_status": "BEST_EFFORT_UNVERSIONED", "storage_zone": "bronze",
              "completed_at_utc": utc_now()}
    p["manifest"].write_text(json.dumps(record, indent=2), encoding="utf-8")
    manifest.set_recording_status(recording_id, media_status=statuses.MEDIA_DOWNLOADED, video_path=str(p["final"]),
                                  video_sha256=sha, source_consistency="BEST_EFFORT_UNVERSIONED",
                                  verified_size_bytes=total)
    manifest.put_job(recording_id, STAGE, "SUCCEEDED", total, total)
    manifest.log_event(recording_id, "DOWNLOAD_COMPLETED", {"source_bytes": total, "sha256": sha, "container": check,
                                                                  **(flags or {})})
    return DownloadResult(status="DOWNLOADED", recording_id=recording_id, source_bytes=total, sha256=sha,
                          container_check=check)
