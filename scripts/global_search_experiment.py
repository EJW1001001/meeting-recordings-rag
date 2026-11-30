"""Global-search experiment runner: arms A, A+, B, A+budget (protocol 11.1 JSONL). See docs/global_search_experiment.md.

  PYTHONPATH=src python scripts/global_search_experiment.py run --arm A --queries <file> --out runs_A.jsonl
  PYTHONPATH=src python scripts/global_search_experiment.py run --arm A A+ B --queries <file> --out <dir> --shuffle-seed 7

Reads the data dir from MEETING_LOCAL_DATA_DIR (keep it outside OneDrive). Read-only on the database and the vector index. Records hold
ids, branch labels and numbers only (no question text, no transcript text). No network, no LLM, no model download beyond the
embedder the pilot already uses (cached). Arm B / A+budget run only with L1_VIDEO_RETRIEVAL_ENABLED=1 or an explicit --arm B.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.core import config  # noqa: E402
from meeting_rag.experiments import global_search as gs  # noqa: E402


def _parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one or more arms over a queries file")
    r.add_argument("--arm", nargs="+", required=True, choices=gs.ARMS, help="one arm, or several (then --out is a directory)")
    r.add_argument("--queries", required=True, help="labeled-queries JSON (same as `cli eval`) or protocol gold/queries .jsonl")
    r.add_argument("--out", required=True, help="output .jsonl (one arm) or directory (several arms)")
    r.add_argument("--video-top-k", type=int, default=5, help="B: distinct recordings from the video stage (3/5/10)")
    r.add_argument("--chunks-per-video", type=int, default=8, help="B: chunks searched per selected recording")
    r.add_argument("--principal", help="principal name looked up in --grants (default: each query's evaluation_principal)")
    r.add_argument("--grants", help='JSON {"principal": ["recording_id", ...] | null}; no file = every recording visible')
    r.add_argument("--model", default="minilm", help="embedding model key of the existing index (default minilm)")
    r.add_argument("--chunker", default=None, help="check the index was built with this chunker (tokens|turns)")
    r.add_argument("--snapshot-id", default="", help="recorded in the config (and its hash)")
    r.add_argument("--shuffle-seed", type=int, default=None, help="randomise the arm order per query (timing-bias control)")
    return p


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    problem = config.synced_problem(config.DATA_DIR, config.DB_PATH)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    if len(a.arm) > 1 and Path(a.out).suffix.lower() == ".jsonl":
        print("Several arms need --out to be a directory", file=sys.stderr)
        return 2
    from meeting_rag.cli import _dense_checked
    from meeting_rag.storage.manifest import Manifest
    m = Manifest()
    try:
        embedder, index = _dense_checked(m, a.model, a.chunker)
        grants = json.loads(Path(a.grants).read_text(encoding="utf-8")) if a.grants else None
        cfg = gs.ExperimentConfig(video_top_k=a.video_top_k, chunks_per_selected_video=a.chunks_per_video,
                                  snapshot_id=a.snapshot_id)
        summary = gs.run_experiment(m.conn, index, embedder, gs.load_experiment_queries(a.queries), a.arm, cfg, a.out,
                                    grants=grants, principal=a.principal, shuffle_seed=a.shuffle_seed, explicit_arm_b=True)
    except (gs.L1Disabled, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    finally:
        m.close()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
