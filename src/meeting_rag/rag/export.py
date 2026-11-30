"""Developer 1 -> Developer 2 handoff (pilot specification sections 6.2, UC-19): chunks.v1.jsonl + sidecar manifest.

The file carries only current chunks. Developer 2 builds the FTS5 index from it with no OAuth/gateway access.
Real meeting content needs explicit access approval before it is exported; fixtures are synthetic.
"""
import json
from pathlib import Path

from ..core import fingerprint
from ..storage.manifest import Manifest, utc_now

SCHEMA_VERSION = "meetingrag.local.chunk.v1"
ORIGINS = {"PLATFORM_NATIVE", "LOCAL_ASR"}
FIELD_TYPES = {  # field -> accepted types (bool is checked apart from int)
    "schema_version": (str,), "organization_id": (str,), "recording_id": (str,), "transcript_id": (str,),
    "chunk_id": (str,), "transcript_origin": (str,), "body": (str,), "start_ms": (int, type(None)),
    "end_ms": (int, type(None)), "content_sha256": (str,), "is_current": (bool,),
}


def sidecar_path(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".manifest.json")


def export_chunks_jsonl(manifest: Manifest, path, organization_id) -> dict:
    """Write current chunks (ordered by recording, transcript, chunk_no) and the sidecar. Returns the sidecar dict."""
    rows = manifest.conn.execute("""
        SELECT c.recording_id, c.transcript_id, c.chunk_id, t.origin, c.body, c.start_ms, c.end_ms, c.content_sha256
        FROM chunks c JOIN transcripts t ON t.transcript_id = c.transcript_id
        WHERE t.is_current = 1
        ORDER BY c.recording_id, c.transcript_id, c.chunk_no
    """).fetchall()
    lines = [json.dumps({
        "schema_version": SCHEMA_VERSION, "organization_id": str(organization_id), "recording_id": r["recording_id"],
        "transcript_id": r["transcript_id"], "chunk_id": r["chunk_id"], "transcript_origin": r["origin"],
        "body": r["body"], "start_ms": r["start_ms"], "end_ms": r["end_ms"], "content_sha256": r["content_sha256"],
        "is_current": True,
    }, ensure_ascii=False, sort_keys=True) for r in rows]
    data = "".join(line + "\n" for line in lines).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    sidecar = {"schema_version": SCHEMA_VERSION, "file_name": path.name, "row_count": len(lines),
               "file_sha256": fingerprint.sha256_bytes(data), "exported_at_utc": utc_now()}
    sidecar_path(path).write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sidecar


def _read_rows(path):
    """Parse the file. Returns (rows, problems, total); rows holds (line_no, dict) for lines that parsed as
    objects, total counts every non-empty line."""
    rows, problems, total = [], [], 0
    for n, line in enumerate(Path(path).read_bytes().decode("utf-8").split("\n"), start=1):
        if not line:
            continue
        total += 1
        try:
            obj = json.loads(line)
        except ValueError:
            problems.append(f"line {n}: invalid JSON")
            continue
        if isinstance(obj, dict):
            rows.append((n, obj))
        else:
            problems.append(f"line {n}: not a JSON object")
    return rows, problems, total


def _row_problems(n, row):
    out = []
    for field, types in FIELD_TYPES.items():
        if field not in row:
            out.append(f"line {n}: missing field {field}")
        elif not isinstance(row[field], types) or (bool not in types and isinstance(row[field], bool)):
            out.append(f"line {n}: wrong type for {field}")
    if out:
        return out
    if row["schema_version"] != SCHEMA_VERSION:
        out.append(f"line {n}: unsupported schema_version")
    if row["transcript_origin"] not in ORIGINS:
        out.append(f"line {n}: invalid transcript_origin")
    if not row["is_current"]:
        out.append(f"line {n}: is_current must be true (export carries current chunks only)")
    if not row["body"].strip():
        out.append(f"line {n}: empty body")
    if row["content_sha256"] != fingerprint.sha256_text(row["body"]):
        out.append(f"line {n}: content_sha256 does not match body")
    return out


def validate_chunks_jsonl(path) -> list:
    """Schema, hash, uniqueness, one-transcript-per-recording and sidecar checks. Empty list = valid."""
    path = Path(path)
    if not path.is_file():
        return ["file not found"]
    rows, problems, total = _read_rows(path)
    seen, transcript_of = set(), {}
    for n, row in rows:
        found = _row_problems(n, row)
        problems += found
        if found:
            continue
        if row["chunk_id"] in seen:
            problems.append(f"line {n}: duplicate chunk_id")
        seen.add(row["chunk_id"])
        if transcript_of.setdefault(row["recording_id"], row["transcript_id"]) != row["transcript_id"]:
            problems.append(f"line {n}: recording has more than one current transcript")
    side = sidecar_path(path)
    if not side.is_file():
        return problems + ["sidecar manifest not found"]
    try:
        meta = json.loads(side.read_text(encoding="utf-8"))
        if meta["row_count"] != total:
            problems.append("row_count does not match sidecar")
        if meta["file_sha256"] != fingerprint.sha256_bytes(path.read_bytes()):
            problems.append("file checksum does not match sidecar")
    except (ValueError, KeyError, TypeError):
        problems.append("sidecar manifest is unreadable")
    return problems


def build_index_from_jsonl(manifest: Manifest, path) -> dict:
    """Build recordings/transcripts/chunks/FTS5 from a validated file using only data in the file (no gateway).
    Placeholder recordings/transcripts are marked imported. Returns {"recordings", "chunks"}."""
    problems = validate_chunks_jsonl(path)
    if problems:
        raise ValueError(f"Refusing to import an invalid file: {problems[:3]}")
    rows = [row for _, row in _read_rows(path)[0]]
    file_sha = fingerprint.sha256_bytes(Path(path).read_bytes())
    snapshot_id = f"imported-{file_sha[:16]}"
    recordings = list(dict.fromkeys(r["recording_id"] for r in rows))
    manifest.upsert_snapshot(snapshot_id, len(recordings), file_sha, selection_rule="imported_chunks_v1",
                             label="imported")
    org_of = {r["recording_id"]: r["organization_id"] for r in rows}
    for idx, rid in enumerate(recordings):
        manifest.upsert_recording(rid, org_of[rid], snapshot_id, idx, {"imported_from": SCHEMA_VERSION})
    with manifest.tx() as c:
        chunk_no = {}
        for t in dict.fromkeys((r["recording_id"], r["transcript_id"], r["transcript_origin"]) for r in rows):
            rid, tid, origin = t
            c.execute("UPDATE transcripts SET is_current=0 WHERE recording_id=? AND transcript_id<>?", (rid, tid))
            c.execute("""INSERT INTO transcripts (transcript_id, recording_id, origin, raw_text, normalized_text,
                         source_sha256, normalized_sha256, language, asr_model, created_at_utc, is_current)
                         VALUES (?,?,?,'','',?,?,NULL,'imported',?,1)
                         ON CONFLICT(transcript_id) DO UPDATE SET is_current=1""",
                      (tid, rid, origin, file_sha, file_sha, utc_now()))
            for (cid,) in c.execute("SELECT chunk_id FROM chunks WHERE transcript_id=?", (tid,)).fetchall():
                c.execute("DELETE FROM chunk_fts WHERE chunk_id=?", (cid,))
            c.execute("DELETE FROM chunks WHERE transcript_id=?", (tid,))
        for r in rows:
            no = chunk_no[r["transcript_id"]] = chunk_no.get(r["transcript_id"], -1) + 1
            c.execute("""INSERT INTO chunks (chunk_id, transcript_id, recording_id, chunk_no, body, content_sha256,
                         start_ms, end_ms) VALUES (?,?,?,?,?,?,?,?)""",
                      (r["chunk_id"], r["transcript_id"], r["recording_id"], no, r["body"], r["content_sha256"],
                       r["start_ms"], r["end_ms"]))
            c.execute("INSERT INTO chunk_fts (chunk_id, body) VALUES (?,?)", (r["chunk_id"], r["body"]))
    manifest.drop_obsolete_chunks()
    return {"recordings": len(recordings), "chunks": len(rows)}
