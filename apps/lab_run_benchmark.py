"""Compare models offline:  python apps/lab_run_benchmark.py whisper_local:tiny whisper_local:base whisper_local:small
Files in data/eval/ (<name>.mp4 + <name>.reference.txt); report in data/eval_output/report.md"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sys

from meeting_rag.asr_lab.evaluation.benchmark import run

if __name__ == "__main__":
    run(sys.argv[1:] or ["whisper_local:tiny", "whisper_local:base", "whisper_local:small"])
