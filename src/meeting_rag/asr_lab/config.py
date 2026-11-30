"""Benchmark settings (no side effects on import)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]             # project root (platform-video-knowledge-poc)
EVAL_DIR = Path(os.getenv("EVAL_DIR", ROOT / "fixtures" / "asr_eval"))      # <name>.mp4/.wav + <name>.reference.txt
EVAL_OUT = Path(os.getenv("EVAL_OUT", ROOT / "reports" / "asr_benchmark"))
