"""Add one transcript sent as text (POST /transcripts): save it, then chunk and embed with the same indexer the CLI uses.

The recording id is derived from the text, so sending the same text twice adds nothing."""
from ..core import fingerprint
from ..rag import indexing
from ..storage.manifest import Manifest

SNAPSHOT_ID = "api-upload"
ORG_ID = "api-upload"
MAX_RECORDINGS = 200                 # the whole index is re-chunked per upload and held in memory: keep it small


class UploadRefused(ValueError):
    pass


def add_transcript(manifest: Manifest, embedder, index, title: str, text: str, origin: str, asr_model=None) -> dict:
    normalized = fingerprint.canonical_text(text)
    if not normalized:
        raise UploadRefused("empty text")
    rid = "UP-" + fingerprint.sha256_text(normalized)[:12]
    if manifest.recording(rid) is None:
        count = manifest.conn.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]
        if count >= MAX_RECORDINGS:
            raise UploadRefused("the demo store is full")
        manifest.upsert_snapshot(SNAPSHOT_ID, 0, fingerprint.key(SNAPSHOT_ID), selection_rule="upload", label="upload")
        manifest.upsert_recording(rid, ORG_ID, SNAPSHOT_ID, count, {"title": title}, title=title,
                                  flag_transcript_generated=1)
    _, created = manifest.save_transcript(rid, origin, text, language="en", asr_model=asr_model)
    manifest.set_recording_status(rid, transcript_status="NATIVE_AVAILABLE" if origin == "PLATFORM_NATIVE"
                                  else "ASR_AVAILABLE")
    report = indexing.build_index(manifest, embedder, index)
    return {"recording_id": rid, "created": created, "chunks": report["chunks"], "vectors": report["index_count"]}
