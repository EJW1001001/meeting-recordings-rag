"""Status vocabulary and error classification (pilot specification section 4.2).

A failed request is classified, never interpreted: only an explicit, verified signal means "no native transcript",
and authorization or transient failures never make a recording eligible for ASR.
"""
from .errors import GatewayError

DISCOVERED = "DISCOVERED"
MEDIA_RESOLVED = "MEDIA_RESOLVED"
MEDIA_DOWNLOADED = "MEDIA_DOWNLOADED"
MEDIA_UNAVAILABLE = "MEDIA_UNAVAILABLE_SOURCE_DETAIL"
SKIPPED_BUDGET = "SKIPPED_BUDGET"
NATIVE_AVAILABLE = "NATIVE_AVAILABLE"
NATIVE_UNAVAILABLE = "NATIVE_UNAVAILABLE"
TRANSCRIPT_UNRESOLVED = "TRANSCRIPT_UNRESOLVED"
ASR_AVAILABLE = "ASR_AVAILABLE"
ASR_NOT_ELIGIBLE = "ASR_NOT_ELIGIBLE"
ASR_FAILED = "ASR_FAILED"
WAITING_FOR_VIDEO = "WAITING_FOR_VIDEO"
AUTH_FAILED = "AUTH_FAILED"
ACCESS_DENIED = "ACCESS_DENIED"
RETRYABLE_ERROR = "RETRYABLE_ERROR"
SOURCE_INTEGRITY_ERROR = "SOURCE_INTEGRITY_ERROR"

_COMMON = {"UNAUTHORIZED": AUTH_FAILED, "AUTH_TOKEN_FAILED": AUTH_FAILED, "FORBIDDEN": ACCESS_DENIED,
           "RATE_LIMITED": RETRYABLE_ERROR, "UPSTREAM_ERROR": RETRYABLE_ERROR,
           "RANGE_INVALID": SOURCE_INTEGRITY_ERROR, "BAD_RESPONSE": SOURCE_INTEGRITY_ERROR,
           "MEDIA_ENCODING_REJECTED": SOURCE_INTEGRITY_ERROR, "MEDIA_TYPE_REJECTED": SOURCE_INTEGRITY_ERROR,
           "MEDIA_MP4_SIGNATURE_MISSING": SOURCE_INTEGRITY_ERROR}


def media_status(exc: GatewayError) -> str:
    """Status for a failed media (video range) request. Any 404 is a source-detail problem, not a key problem."""
    if exc.code in ("NOT_FOUND", "MEDIA_UNAVAILABLE"):
        return MEDIA_UNAVAILABLE
    return _COMMON.get(exc.code, RETRYABLE_ERROR)


def transcript_status(exc: GatewayError, missing_http=None, flag=None, media_status=None) -> str:
    """Status for a failed native-transcript request.

    NATIVE_UNAVAILABLE ("verified missing") needs ALL of: the HTTP status configured in pilot.yaml
    (transcript_missing_http), a plain not-found answer (not the MEDIA_RECORDING_UNAVAILABLE source failure), the
    source flag isTranscriptGenerated == 0, and media that resolves. Observed live 2026-10-28: 3 of 3 recordings with
    flag 0 and resolvable media answered 404 NOT_FOUND; the 10 unresolvable ones answered MEDIA_UNAVAILABLE.
    Anything else stays TRANSCRIPT_UNRESOLVED, so ASR never runs on an ambiguous signal."""
    if exc.code == "MEDIA_UNAVAILABLE":
        return TRANSCRIPT_UNRESOLVED
    if exc.code in _COMMON:
        return _COMMON[exc.code]
    if (isinstance(missing_http, int) and exc.http_status == missing_http and exc.code == "NOT_FOUND"
            and flag == 0 and media_status in (MEDIA_RESOLVED, MEDIA_DOWNLOADED)):
        return NATIVE_UNAVAILABLE
    return TRANSCRIPT_UNRESOLVED
