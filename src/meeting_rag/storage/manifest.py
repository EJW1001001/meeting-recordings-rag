"""SQLite control plane (pilot specification, section 6): snapshots, recordings, stage_jobs, download_chunks,
transcripts, segments, chunks + FTS5, ingest_events.

Contracts:
- one current transcript per recording; a replacement retires the old one in the same transaction;
- a chunk and its chunk_fts row are written in one transaction; no orphan FTS rows;
- a download range is checkpointed ONLY after its bytes are validated and durably appended;
- every write is idempotent (same content -> no new rows).
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from ..core import config, fingerprint


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


RECORDING_FIELDS = {"meeting_key", "title", "source_size_label", "verified_size_bytes", "flag_transcript_generated",
                    "flag_transcription_enabled", "flag_summary_generated", "media_status", "transcript_status"}
STATUS_FIELDS = {"media_status", "transcript_status", "verified_size_bytes", "video_path", "video_sha256",
                 "source_consistency"}


class Manifest:
    def __init__(self, db_path=None):
        self.db_path = Path(db_path or config.DB_PATH)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.migrate()

    def migrate(self):
        for sql_file in sorted(config.SQL_DIR.glob("*.sql")):
            self.conn.executescript(sql_file.read_text(encoding="utf-8"))
        self.conn.execute("PRAGMA foreign_keys = ON")

    @contextmanager
    def tx(self):
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            yield self.conn
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise

    def close(self):
        self.conn.close()

    # ---- inventory -------------------------------------------------------------------------------
    def upsert_snapshot(self, snapshot_id, selected_count, snapshot_sha256, selection_rule="fixture", label=None,
                        observed_at=None):
        with self.tx() as c:
            c.execute("""INSERT INTO snapshots (snapshot_id, observed_at_utc, selected_count, snapshot_sha256,
                         selection_rule, label) VALUES (?,?,?,?,?,?) ON CONFLICT(snapshot_id) DO NOTHING""",
                      (snapshot_id, observed_at or utc_now(), selected_count, snapshot_sha256, selection_rule, label))

    def resolve_snapshot(self, label_or_id):
        """CLI --snapshot value: an exact snapshot_id, or the NEWEST snapshot carrying that label."""
        row = self.conn.execute("SELECT snapshot_id FROM snapshots WHERE snapshot_id=?", (label_or_id,)).fetchone() \
            or self.conn.execute("SELECT snapshot_id FROM snapshots WHERE label=? ORDER BY observed_at_utc DESC, "
                                 "rowid DESC LIMIT 1", (label_or_id,)).fetchone()
        return row["snapshot_id"] if row else None

    def upsert_recording(self, recording_id, org_id, snapshot_id, selection_index, metadata: dict, **fields_):
        """metadata must already be sanitized (allowlisted fields only). A re-inventory moves the canonical row
        to the newest snapshot but never resets media/transcript state."""
        bad = set(fields_) - RECORDING_FIELDS
        if bad:
            raise ValueError(f"Unexpected recording fields: {sorted(bad)}")
        cols = ["recording_id", "org_id", "snapshot_id", "selection_index", "metadata_json", "last_checked_utc",
                *fields_]
        vals = [recording_id, org_id, snapshot_id, selection_index, json.dumps(metadata, sort_keys=True), utc_now(),
                *fields_.values()]
        refresh = [k for k in cols[1:] if k not in ("media_status", "transcript_status")]   # state set on insert only
        updates = ", ".join(f"{k}=excluded.{k}" for k in refresh)
        with self.tx() as c:
            c.execute(f"INSERT INTO recordings ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
                      f"ON CONFLICT(recording_id) DO UPDATE SET {updates}", vals)

    def set_recording_status(self, recording_id, **statuses):
        bad = set(statuses) - STATUS_FIELDS
        if bad:
            raise ValueError(f"Unexpected status fields: {sorted(bad)}")
        sets = ", ".join(f"{k}=?" for k in statuses) + ", last_checked_utc=?"
        with self.tx() as c:
            c.execute(f"UPDATE recordings SET {sets} WHERE recording_id=?",
                      [*statuses.values(), utc_now(), recording_id])

    def recording(self, recording_id):
        return self.conn.execute("SELECT * FROM recordings WHERE recording_id=?", (recording_id,)).fetchone()

    def snapshot_recordings(self, snapshot_id):
        """Recordings currently attached to a snapshot, in API response order. A repeated inventory creates a new
        snapshot and re-points the canonical rows to it (no duplicate rows, state preserved)."""
        return self.conn.execute("SELECT * FROM recordings WHERE snapshot_id=? ORDER BY selection_index",
                                 (snapshot_id,)).fetchall()

    # ---- stage jobs and download checkpoints ----------------------------------------------------
    def get_job(self, recording_id, stage):
        return self.conn.execute("SELECT * FROM stage_jobs WHERE recording_id=? AND stage=?",
                                 (recording_id, stage)).fetchone()

    def put_job(self, recording_id, stage, status, next_offset=0, expected_total=None, error_code=None,
                bump_attempt=False):
        with self.tx() as c:
            c.execute("""INSERT INTO stage_jobs (recording_id, stage, status, attempts, next_offset, expected_total,
                         last_error_code, updated_at_utc) VALUES (?,?,?,?,?,?,?,?)
                         ON CONFLICT(recording_id, stage) DO UPDATE SET status=excluded.status,
                           next_offset=excluded.next_offset, expected_total=excluded.expected_total,
                           last_error_code=excluded.last_error_code, updated_at_utc=excluded.updated_at_utc,
                           attempts=stage_jobs.attempts + ?""",
                      (recording_id, stage, status, 1 if bump_attempt else 0, next_offset, expected_total,
                       error_code, utc_now(), 1 if bump_attempt else 0))

    def commit_chunk(self, recording_id, start_byte, end_byte, expected_total, chunk_sha256, stage="VIDEO_DOWNLOAD"):
        """Checkpoint one validated, durably appended range together with the job offset (one transaction)."""
        with self.tx() as c:
            c.execute("""INSERT INTO download_chunks VALUES (?,?,?,?,?,?)
                         ON CONFLICT(recording_id, start_byte) DO NOTHING""",
                      (recording_id, start_byte, end_byte, expected_total, chunk_sha256, utc_now()))
            c.execute("""INSERT INTO stage_jobs (recording_id, stage, status, attempts, next_offset, expected_total,
                         updated_at_utc) VALUES (?,?,'RUNNING',0,?,?,?)
                         ON CONFLICT(recording_id, stage) DO UPDATE SET status='RUNNING', next_offset=excluded.next_offset,
                           expected_total=excluded.expected_total, updated_at_utc=excluded.updated_at_utc""",
                      (recording_id, stage, end_byte + 1, expected_total, utc_now()))

    def chunk_ranges(self, recording_id):
        return self.conn.execute("SELECT start_byte, end_byte, chunk_sha256 FROM download_chunks WHERE recording_id=? "
                                 "ORDER BY start_byte", (recording_id,)).fetchall()

    def clear_chunks(self, recording_id):
        with self.tx() as c:
            c.execute("DELETE FROM download_chunks WHERE recording_id=?", (recording_id,))

    def source_version(self, recording_id):
        """(etag, last_modified) pinned at the start of the transfer, or None when nothing is pinned."""
        row = self.conn.execute("SELECT etag, last_modified FROM download_source_version WHERE recording_id=?",
                                (recording_id,)).fetchone()
        return (row["etag"], row["last_modified"]) if row else None

    def put_source_version(self, recording_id, etag, last_modified):
        with self.tx() as c:
            c.execute("""INSERT INTO download_source_version VALUES (?,?,?,?)
                         ON CONFLICT(recording_id) DO UPDATE SET etag=excluded.etag,
                           last_modified=excluded.last_modified, recorded_at_utc=excluded.recorded_at_utc""",
                      (recording_id, etag, last_modified, utc_now()))

    def clear_source_version(self, recording_id):
        with self.tx() as c:
            c.execute("DELETE FROM download_source_version WHERE recording_id=?", (recording_id,))

    # ---- transcripts and chunks ------------------------------------------------------------------
    def save_transcript(self, recording_id, origin, raw_text, segments=None, language=None, asr_model=None):
        """Store a transcript as the current one. Returns (transcript_id, created). Same recording + origin +
        normalized content -> nothing new is written. Both raw and canonical text are kept with their hashes."""
        rec = self.recording(recording_id)
        if rec is None:
            raise ValueError("Recording is not in the manifest")
        normalized = fingerprint.canonical_text(raw_text)
        if not normalized:
            raise ValueError("Empty transcript text")
        norm_sha = fingerprint.sha256_text(normalized)
        tid = fingerprint.transcript_id(rec["org_id"], recording_id, origin, norm_sha)
        with self.tx() as c:
            row = c.execute("SELECT is_current FROM transcripts WHERE transcript_id=?", (tid,)).fetchone()
            if row and row["is_current"]:
                return tid, False
            c.execute("UPDATE transcripts SET is_current=0 WHERE recording_id=? AND is_current=1", (recording_id,))
            if row:
                c.execute("UPDATE transcripts SET is_current=1 WHERE transcript_id=?", (tid,))
                return tid, False
            c.execute("""INSERT INTO transcripts (transcript_id, recording_id, origin, raw_text, normalized_text,
                         source_sha256, normalized_sha256, language, asr_model, created_at_utc, is_current)
                         VALUES (?,?,?,?,?,?,?,?,?,?,1)""",
                      (tid, recording_id, origin, raw_text, normalized, fingerprint.sha256_text(raw_text), norm_sha,
                       language, asr_model, utc_now()))
            for i, seg in enumerate(segments or []):
                c.execute("INSERT INTO segments VALUES (?,?,?,?,?)",
                          (tid, i, seg.get("start_ms"), seg.get("end_ms"), seg["text"]))
            self._event(c, recording_id, "TRANSCRIPT_SAVED", {"transcript_id": tid, "origin": origin,
                                                               "normalized_sha256": norm_sha})
        return tid, True

    def get_summary(self, transcript_id, model, prompt_version):
        return self.conn.execute("SELECT * FROM summaries WHERE transcript_id=? AND model=? AND prompt_version=?",
                                 (transcript_id, model, prompt_version)).fetchone()

    def save_summary(self, recording_id, transcript_id, model, prompt_version, text, claims_checked, unsupported_count):
        """Store (or replace) the summary of one transcript version. The event holds counts only, never text."""
        with self.tx() as c:
            c.execute("""INSERT OR REPLACE INTO summaries (transcript_id, recording_id, model, prompt_version, summary_text,
                         claims_checked, unsupported_count, created_at_utc) VALUES (?,?,?,?,?,?,?,?)""",
                      (transcript_id, recording_id, model, prompt_version, text, claims_checked, unsupported_count, utc_now()))
            self._event(c, recording_id, "SUMMARY_SAVED", {"model": model, "claims_checked": claims_checked,
                                                            "unsupported_count": unsupported_count})

    def replace_chunks(self, transcript_id, chunks):
        """Make `chunks` the full chunk set of the transcript (chunks + FTS in one transaction).
        Returns the number of chunk rows written (0 when nothing changed)."""
        with self.tx() as c:
            existing = {r["chunk_id"] for r in c.execute("SELECT chunk_id FROM chunks WHERE transcript_id=?",
                                                          (transcript_id,))}
            if existing == {ch["chunk_id"] for ch in chunks}:
                return 0
            for cid in existing:
                c.execute("DELETE FROM chunk_fts WHERE chunk_id=?", (cid,))
            c.execute("DELETE FROM chunks WHERE transcript_id=?", (transcript_id,))
            for ch in chunks:
                c.execute("""INSERT INTO chunks (chunk_id, transcript_id, recording_id, chunk_no, body, content_sha256,
                             start_ms, end_ms) VALUES (?,?,?,?,?,?,?,?)""",
                          (ch["chunk_id"], ch["transcript_id"], ch["recording_id"], ch["chunk_no"], ch["body"],
                           ch["content_sha256"], ch["start_ms"], ch["end_ms"]))
                c.execute("INSERT INTO chunk_fts (chunk_id, body) VALUES (?,?)", (ch["chunk_id"], ch["body"]))
        return len(chunks)

    def drop_obsolete_chunks(self):
        """Remove chunks (and their FTS rows) of retired transcripts so stale text is never searchable."""
        with self.tx() as c:
            ids = [r[0] for r in c.execute("SELECT c.chunk_id FROM chunks c JOIN transcripts t USING(transcript_id) "
                                           "WHERE t.is_current=0")]
            for cid in ids:
                c.execute("DELETE FROM chunk_fts WHERE chunk_id=?", (cid,))
                c.execute("DELETE FROM chunks WHERE chunk_id=?", (cid,))
        return len(ids)

    # ---- events and checks -----------------------------------------------------------------------
    def _event(self, c, recording_id, event_type, payload: dict):
        c.execute("INSERT INTO ingest_events (recording_id, event_type, event_at_utc, safe_details_json) "
                  "VALUES (?,?,?,?)", (recording_id, event_type, utc_now(), json.dumps(payload, sort_keys=True)))

    def log_event(self, recording_id, event_type, payload: dict):
        with self.tx() as c:
            self._event(c, recording_id, event_type, payload)

    def counts(self) -> dict:
        tables = ["snapshots", "recordings", "stage_jobs", "download_chunks", "transcripts", "segments", "chunks",
                  "chunk_fts", "ingest_events", "summaries"]
        return {t: self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}

    def integrity_problems(self) -> list:
        """Sign-off checks (manual v2 section 7.2): FTS/chunk consistency, one current transcript per recording,
        no searchable text from retired transcripts."""
        q = {
            "orphan_fts_rows": "SELECT COUNT(*) FROM chunk_fts f LEFT JOIN chunks c USING(chunk_id) WHERE c.chunk_id IS NULL",
            "chunks_without_fts": "SELECT COUNT(*) FROM chunks c LEFT JOIN chunk_fts f USING(chunk_id) WHERE f.chunk_id IS NULL",
            "recordings_with_many_current": "SELECT COUNT(*) FROM (SELECT recording_id FROM transcripts "
                                            "WHERE is_current=1 GROUP BY recording_id HAVING COUNT(*)>1)",
            "chunks_of_retired_transcripts": "SELECT COUNT(*) FROM chunks c JOIN transcripts t USING(transcript_id) "
                                             "WHERE t.is_current=0",
        }
        return [f"{name}={n}" for name, sql in q.items() if (n := self.conn.execute(sql).fetchone()[0])]
