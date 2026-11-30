"""Idempotent ingest: transcript source -> canonical text -> fingerprint -> chunks -> SQLite + FTS5.
Same content again -> SKIPPED_UNCHANGED, zero new rows (pilot specification sections 5-6)."""
from ..rag import chunking
from ..core import fingerprint
from ..connectors.fixture import SNAPSHOT_ID
from ..storage.manifest import Manifest

FIXTURE_ORG = "fixture-org"


def index_transcript(manifest: Manifest, recording_id, origin, text, segments=None, language=None,
                     asr_model=None, words_per=350, overlap=60):
    """Save the transcript as current and (re)build its chunks. Retired transcripts lose their searchable chunks.
    Returns (transcript_id, created, chunks_written)."""
    tid, created = manifest.save_transcript(recording_id, origin, text, segments=segments, language=language,
                                            asr_model=asr_model)
    manifest.drop_obsolete_chunks()
    chunks = chunking.build_chunks(tid, recording_id, text=None if segments else fingerprint.canonical_text(text),
                                   segments=segments, words_per=words_per, overlap=overlap)
    written = manifest.replace_chunks(tid, chunks)
    manifest.set_recording_status(recording_id, transcript_status="NATIVE_AVAILABLE" if origin == "PLATFORM_NATIVE"
                                  else "ASR_AVAILABLE")
    if created or written:
        manifest.log_event(recording_id, "INDEXED", {"transcript_id": tid, "chunks": len(chunks), "origin": origin})
    return tid, created, written


def ingest(manifest: Manifest, source, words_per=350, overlap=60, snapshot_id=SNAPSHOT_ID, org_id=FIXTURE_ORG) -> dict:
    """Offline ingest of a fixture/source that yields transcripts (no gateway)."""
    stats = {"INDEXED": 0, "SKIPPED_UNCHANGED": 0, "WAITING_TRANSCRIPT": 0, "chunks_written": 0}
    items = list(source.transcripts())
    manifest.upsert_snapshot(snapshot_id, len(items), fingerprint.key(*[i["recording_id"] for i in items]),
                             selection_rule="fixture_order", label="fixture")
    for idx, item in enumerate(items):
        rid = item["recording_id"]
        segments = item.get("segments")
        text = item.get("text") or "\n".join(s["text"] for s in segments or [])
        manifest.upsert_recording(rid, org_id, snapshot_id, idx, {"title": item.get("title")}, title=item.get("title"),
                                  flag_transcript_generated=int(bool(text.strip())))
        if not text.strip():
            manifest.set_recording_status(rid, transcript_status="NATIVE_UNAVAILABLE")
            stats["WAITING_TRANSCRIPT"] += 1
            continue
        _, created, written = index_transcript(manifest, rid, item.get("origin", "PLATFORM_NATIVE"), text, segments,
                                               item.get("language"), words_per=words_per, overlap=overlap)
        stats["chunks_written"] += written
        if created or written:
            stats["INDEXED"] += 1
        else:
            stats["SKIPPED_UNCHANGED"] += 1
    return stats
