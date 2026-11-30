"""UC-18 static check: no secret VALUE from .env may appear in any other project file (code, docs, reports, board).
Prints counts and file paths only, never the values. Exit code 1 when something is found.

    python scripts/check_no_secrets.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET_NAMES = re.compile(r"(?m)^([A-Z0-9_]*(?:SECRET|KEY|TOKEN|PASSWORD)[A-Z0-9_]*|OAUTH_CLIENT_ID)=(.*)$")
SKIP_DIRS = {".private_data", "__pycache__", ".pytest_cache", ".venv"}
SKIP_SUFFIXES = {".mp4", ".wav", ".m4a", ".png", ".sqlite", ".pyc", ".db"}


def main() -> int:
    env_file = ROOT / ".env"
    if not env_file.exists():
        print("no .env: nothing to check")
        return 0
    values = {v.strip().strip('"').strip("'") for _, v in SECRET_NAMES.findall(env_file.read_text(encoding="utf-8"))}
    values = {v for v in values if len(v) >= 8}
    scan_roots = [ROOT, ROOT.parent / ".claude"]
    scanned = hits = 0
    for base in scan_roots:
        for path in base.rglob("*"):
            if (not path.is_file() or path.name == ".env" or SKIP_DIRS & set(path.parts) or path.suffix in SKIP_SUFFIXES):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            scanned += 1
            for value in values:
                if value in text:
                    hits += 1
                    print(f"SECRET VALUE FOUND in {path}")
    print(f"scanned {scanned} files for {len(values)} secret values: {hits} hit(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
