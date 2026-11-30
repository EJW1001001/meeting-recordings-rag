-- Meeting local pilot, initial migration (pilot specification, section 6 reference migration).
-- Extensions over the reference (allowed by the manual, core identifiers/state semantics unchanged):
--   snapshots.label (CLI alias such as "first15"); recordings.flag_* columns for the other source flags.
-- metadata_json is an allowlisted/sanitized projection: never signed URLs, meeting passwords or participant data.
PRAGMA foreign_keys=ON;
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS snapshots (
  snapshot_id TEXT PRIMARY KEY,
  observed_at_utc TEXT NOT NULL,
  selected_count INTEGER NOT NULL,
  snapshot_sha256 TEXT NOT NULL,
  selection_rule TEXT NOT NULL,
  label TEXT
);
CREATE INDEX IF NOT EXISTS ix_snapshots_label ON snapshots(label);

CREATE TABLE IF NOT EXISTS recordings (
  recording_id TEXT PRIMARY KEY,
  meeting_key TEXT,
  org_id TEXT NOT NULL,
  title TEXT,
  snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id),
  selection_index INTEGER NOT NULL,
  metadata_json TEXT NOT NULL,
  source_size_label TEXT,
  verified_size_bytes INTEGER,
  flag_transcript_generated INTEGER,
  flag_transcription_enabled INTEGER,
  flag_summary_generated INTEGER,
  media_status TEXT NOT NULL DEFAULT 'NOT_CHECKED',
  transcript_status TEXT NOT NULL DEFAULT 'NOT_CHECKED',
  video_path TEXT,
  video_sha256 TEXT,
  source_consistency TEXT NOT NULL DEFAULT 'UNVERIFIED',
  last_checked_utc TEXT
);

CREATE TABLE IF NOT EXISTS stage_jobs (
  recording_id TEXT NOT NULL REFERENCES recordings(recording_id),
  stage TEXT NOT NULL,
  status TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  next_offset INTEGER NOT NULL DEFAULT 0,
  expected_total INTEGER,
  last_error_code TEXT,
  updated_at_utc TEXT NOT NULL,
  PRIMARY KEY(recording_id, stage)
);

CREATE TABLE IF NOT EXISTS download_chunks (
  recording_id TEXT NOT NULL REFERENCES recordings(recording_id),
  start_byte INTEGER NOT NULL,
  end_byte INTEGER NOT NULL,
  expected_total INTEGER NOT NULL,
  chunk_sha256 TEXT NOT NULL,
  committed_at_utc TEXT NOT NULL,
  PRIMARY KEY(recording_id, start_byte),
  CHECK(start_byte >= 0 AND end_byte >= start_byte)
);

CREATE TABLE IF NOT EXISTS transcripts (
  transcript_id TEXT PRIMARY KEY,
  recording_id TEXT NOT NULL REFERENCES recordings(recording_id),
  origin TEXT NOT NULL CHECK(origin IN ('PLATFORM_NATIVE','LOCAL_ASR')),
  raw_text TEXT NOT NULL,
  normalized_text TEXT NOT NULL,
  source_sha256 TEXT NOT NULL,
  normalized_sha256 TEXT NOT NULL,
  language TEXT,
  asr_model TEXT,
  created_at_utc TEXT NOT NULL,
  is_current INTEGER NOT NULL DEFAULT 1
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_one_current_transcript
  ON transcripts(recording_id) WHERE is_current = 1;

CREATE TABLE IF NOT EXISTS segments (
  transcript_id TEXT NOT NULL REFERENCES transcripts(transcript_id),
  segment_no INTEGER NOT NULL,
  start_ms INTEGER,
  end_ms INTEGER,
  body TEXT NOT NULL,
  PRIMARY KEY(transcript_id, segment_no)
);

CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY,
  transcript_id TEXT NOT NULL REFERENCES transcripts(transcript_id),
  recording_id TEXT NOT NULL REFERENCES recordings(recording_id),
  chunk_no INTEGER NOT NULL,
  body TEXT NOT NULL,
  content_sha256 TEXT NOT NULL,
  start_ms INTEGER,
  end_ms INTEGER,
  UNIQUE(transcript_id, chunk_no)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
  chunk_id UNINDEXED, body, tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS ingest_events (
  event_id INTEGER PRIMARY KEY AUTOINCREMENT,
  recording_id TEXT,
  event_type TEXT NOT NULL,
  event_at_utc TEXT NOT NULL,
  safe_details_json TEXT NOT NULL
);
