-- Version headers (ETag / Last-Modified) seen on the FIRST range of a video transfer, pinned so that later ranges and
-- resumes can be compared against them (SOURCE_CHANGED_SUSPECTED on a change). No row = nothing pinned yet.
-- A row with both columns NULL means "the gateway sent no version headers" (today's live behaviour).
CREATE TABLE IF NOT EXISTS download_source_version (
  recording_id TEXT PRIMARY KEY REFERENCES recordings(recording_id),
  etag TEXT,
  last_modified TEXT,
  recorded_at_utc TEXT NOT NULL
);
