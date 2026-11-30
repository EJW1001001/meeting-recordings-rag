"""Access revoked or source removed: make a recording unsearchable (guide CT-12), on request or for recordings the gateway denied.

A fresh listing that no longer shows a recording proves nothing (the public listing returns only about 20 rows), so absence is NEVER used
as a trigger. Triggers are explicit: `revoke_recording` for one id, or `revoke_denied` for recordings whose media or transcript status is
ACCESS_DENIED (a 403 from the gateway) and that still have searchable text.

Default: the transcript is retired, its chunks, FTS rows, vectors and summaries are removed, the status becomes ACCESS_DENIED (so a normal
ingest does not ask again) and one event is logged (counts only). `erase=True` also blanks the stored transcript text and deletes the local
video file when it is inside the data directory. Dry run unless `confirm=True`.
"""
from pathlib import Path

from ..core import config, statuses


def _chunk_ids(m, recording_id) -> list:
    return [r[0] for r in m.conn.execute("SELECT chunk_id FROM chunks WHERE recording_id=?", (recording_id,))]


def revoke_recording(m, index, recording_id, reason="ACCESS_REVOKED", erase=False, confirm=False, data_dir=None) -> dict:
    rec = m.recording(recording_id)
    if rec is None:
        raise ValueError("Recording is not in the manifest")
    ids = _chunk_ids(m, recording_id)
    summary = {"recording_id": recording_id, "chunks": len(ids), "erase": erase, "applied": False}
    if not confirm:
        return summary
    with m.tx() as c:
        c.execute("UPDATE transcripts SET is_current=0 WHERE recording_id=?", (recording_id,))
        for cid in ids:
            c.execute("DELETE FROM chunk_fts WHERE chunk_id=?", (cid,))
        c.execute("DELETE FROM chunks WHERE recording_id=?", (recording_id,))
        c.execute("DELETE FROM summaries WHERE recording_id=?", (recording_id,))
        if erase:
            c.execute("UPDATE transcripts SET raw_text='', normalized_text='' WHERE recording_id=?", (recording_id,))
    removed_vectors = index.delete(ids) if (index is not None and ids) else 0
    deleted_video = False
    if erase and rec["video_path"]:
        root = Path(data_dir or config.DATA_DIR).resolve()
        path = Path(rec["video_path"])
        path = path if path.is_absolute() else root / path
        try:
            path = path.resolve()
            if root in path.parents and path.is_file():
                path.unlink()
                deleted_video = True
        except OSError:
            pass
    m.set_recording_status(recording_id, transcript_status=statuses.ACCESS_DENIED)
    m.log_event(recording_id, "ACCESS_REVOKED", {"reason": reason, "chunks_removed": len(ids),
                                                 "vectors_removed": removed_vectors, "erased": erase})
    return {**summary, "applied": True, "vectors_removed": removed_vectors, "video_deleted": deleted_video}


def denied_with_text(m) -> list:
    """Recordings the gateway denied (403) that still have a current transcript, i.e. still searchable."""
    rows = m.conn.execute(
        "SELECT r.recording_id FROM recordings r WHERE (r.media_status=? OR r.transcript_status=?) AND EXISTS "
        "(SELECT 1 FROM transcripts t WHERE t.recording_id=r.recording_id AND t.is_current=1) ORDER BY r.recording_id",
        (statuses.ACCESS_DENIED, statuses.ACCESS_DENIED))
    return [r[0] for r in rows]


def revoke_denied(m, index, erase=False, confirm=False, data_dir=None) -> dict:
    ids = denied_with_text(m)
    done = [revoke_recording(m, index, rid, "GATEWAY_ACCESS_DENIED", erase, confirm, data_dir) for rid in ids]
    return {"found": len(ids), "applied": sum(d["applied"] for d in done), "dry_run": not confirm}
