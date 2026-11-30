"""SHA-256 fingerprints and idempotency keys (pilot specification section 6).

Canonical text = Unicode NFC, LF line endings, trailing spaces removed per line, outer blank lines removed.
Words and timestamps are never dropped, so any real content change changes the hash.
"""
import hashlib
import unicodedata


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")


def key(*parts) -> str:
    """SHA-256 of the parts joined with '|' (None becomes an empty string)."""
    return sha256_text("|".join("" if p is None else str(p) for p in parts))


def snapshot_id(observed_at_utc: str, recording_ids) -> str:
    """Manual v2 section 6: SHA256(observed_at_utc | sanitized_recording_ids_in_order)."""
    return key(observed_at_utc, *recording_ids)


def transcript_id(org_id: str, recording_id: str, origin: str, normalized_sha256: str) -> str:
    """SHA256(org_id | recording_id | origin | normalized_sha256)."""
    return key(org_id, recording_id, origin, normalized_sha256)


def chunk_id(transcript_id_: str, chunk_no: int, content_sha256: str) -> str:
    """SHA256(transcript_id | chunk_no | content_sha256)."""
    return key(transcript_id_, chunk_no, content_sha256)
