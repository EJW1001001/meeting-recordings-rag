"""Transcript routing (pilot specification sections 4.2, 5 Day 2, 7 UC-09..UC-11): native first; local ASR only when the
native transcript is VERIFIED unavailable AND a downloaded video has audio.

401/403/404-with-media-failure/429/5xx/timeouts never trigger ASR. The HTTP status that means "no native
transcript" is not known yet (pilot.yaml transcript_missing_http=UNKNOWN): until it is observed live, a failed fetch
is TRANSCRIPT_UNRESOLVED, never "missing". Verified missing = configured status + plain not-found + source flag 0 +
resolvable media (see statuses.transcript_status).
"""
from ..core import config, statuses
from ..core.errors import GatewayError
from ..storage.manifest import Manifest
from .pipeline import index_transcript


class NoAudio(Exception):
    """The media has no readable audio track."""


class NoSpeech(Exception):
    """ASR found no usable speech."""


def fetch_native(client, manifest: Manifest, recording_id: str, pilot=None) -> dict:
    """Fetch and store the native transcript. Returns {status, origin?}. Never runs ASR."""
    pilot = pilot or config.load_pilot()
    rec = manifest.recording(recording_id)
    if rec is None:
        raise ValueError("Recording is not in the manifest")
    if rec["transcript_status"] in (statuses.NATIVE_AVAILABLE, statuses.ASR_AVAILABLE, statuses.ASR_NOT_ELIGIBLE):
        return {"status": rec["transcript_status"], "skipped": True}
    try:
        text = client.get_transcript(recording_id)
    except GatewayError as exc:
        status = statuses.transcript_status(exc, pilot.transcript_missing_http, rec["flag_transcript_generated"],
                                            rec["media_status"])
        manifest.set_recording_status(recording_id, transcript_status=status)
        manifest.log_event(recording_id, "TRANSCRIPT_FAILED", {"code": exc.code, "http": exc.http_status})
        return {"status": status}
    if not text.strip():      # an empty 200 body is not a verified "unavailable" signal
        manifest.set_recording_status(recording_id, transcript_status=statuses.TRANSCRIPT_UNRESOLVED)
        return {"status": statuses.TRANSCRIPT_UNRESOLVED}
    index_transcript(manifest, recording_id, "PLATFORM_NATIVE", text, words_per=pilot.chunk_words,
                     overlap=pilot.overlap_words)
    return {"status": statuses.NATIVE_AVAILABLE, "origin": "PLATFORM_NATIVE"}


def run_asr(manifest: Manifest, recording_id: str, asr, pilot=None) -> dict:
    """Local ASR fallback. Only for NATIVE_UNAVAILABLE (or an ASR retry) with a stored local video.
    asr: callable(recording_row) -> {text, segments[{start_ms,end_ms,text}], language, model_name}."""
    pilot = pilot or config.load_pilot()
    rec = manifest.recording(recording_id)
    if rec is None:
        raise ValueError("Recording is not in the manifest")
    if rec["transcript_status"] not in (statuses.NATIVE_UNAVAILABLE, statuses.ASR_FAILED, statuses.WAITING_FOR_VIDEO):
        return {"status": "ASR_SKIPPED", "reason": rec["transcript_status"]}
    if not pilot.asr_if_native_unavailable:
        return {"status": "ASR_SKIPPED", "reason": "disabled"}
    if rec["media_status"] != statuses.MEDIA_DOWNLOADED or not rec["video_path"]:
        manifest.set_recording_status(recording_id, transcript_status=statuses.WAITING_FOR_VIDEO)
        return {"status": statuses.WAITING_FOR_VIDEO}
    try:
        out = asr(rec)
    except (NoAudio, NoSpeech):
        manifest.set_recording_status(recording_id, transcript_status=statuses.ASR_NOT_ELIGIBLE)
        return {"status": statuses.ASR_NOT_ELIGIBLE}
    except Exception:   # noqa: BLE001 - leave the video complete, mark the stage retryable
        manifest.set_recording_status(recording_id, transcript_status=statuses.ASR_FAILED)
        return {"status": statuses.ASR_FAILED}
    index_transcript(manifest, recording_id, "LOCAL_ASR", out["text"], segments=out.get("segments"),
                     language=out.get("language"), asr_model=out.get("model_name"),
                     words_per=pilot.chunk_words, overlap=pilot.overlap_words)
    return {"status": statuses.ASR_AVAILABLE, "origin": "LOCAL_ASR"}


def process_transcript(client, manifest: Manifest, recording_id: str, pilot=None, asr=None) -> dict:
    """Native first, then (only if verified unavailable and a video exists) local ASR."""
    result = fetch_native(client, manifest, recording_id, pilot)
    if result["status"] == statuses.NATIVE_UNAVAILABLE and asr is not None:
        return run_asr(manifest, recording_id, asr, pilot)
    return result
