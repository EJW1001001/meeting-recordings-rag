"""Add specific recordings (by recordingId) to the pilot database WITHOUT touching the frozen first-N cohort, then fetch their
native transcripts (read-only, no video download). Use it when the gateway list has changed and a few new recordings are readable.

  python scripts/add_recordings.py <recordingId> [<recordingId> ...] [--label extra]

What it does: one GET /v1/recordings, a NEW snapshot (label `--label`) holding only the requested ids (rows already known keep their
snapshot, state and selection index), then the normal `batch.ingest(max_videos=0)`: 1 KiB size probe + native transcript per recording.
Nothing is printed except counts and statuses. Needs the same .env as the CLI and a data folder outside synced folders.
After it: `python -m meeting_rag.cli embed --model minilm` to chunk by tokens and add the vectors.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.core import config  # noqa: E402
from meeting_rag.ingestion import batch, inventory  # noqa: E402

FIRST_INDEX = inventory.FIRST_INDEX


def add(client, manifest, pilot, ids, label, org_id, sleep=None):
    """One GET /v1/recordings, add the unknown ids (src/meeting_rag/ingestion/inventory.add_ids), then ingest them."""
    listed = inventory.listed_recordings(client.get_inventory(), pilot.gateway_mapping)
    added = inventory.add_ids(manifest, pilot, listed, ids, label, org_id)
    new = added["new"]
    result = {"requested": len(ids), "added": len(new), "already_known": len(added["known"]),
              "not_in_gateway_list": len(added["missing"])}
    if new:
        kwargs = {"sleep": sleep} if sleep else {}
        out = batch.ingest(client, manifest, pilot, added["snapshot_id"], max_videos=0, **kwargs)
        result["per_recording"] = {k[:8] + "...": v for k, v in out["per_recording"].items()}
        result["requests"] = out["requests"]
        result["transcripts_now"] = {k[:8] + "...": manifest.recording(k)["transcript_status"] for k in new}
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--label", default="extra")
    a = ap.parse_args(argv)
    problem = config.synced_problem(config.DATA_DIR, config.DB_PATH)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    from meeting_rag import cli
    from meeting_rag.storage.manifest import Manifest
    env = config.gateway_env()
    print(json.dumps(add(cli._client(), Manifest(), config.load_pilot(), list(dict.fromkeys(a.ids)), a.label, env["MEETING_ORG_ID"]),
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
