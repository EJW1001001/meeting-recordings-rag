"""Offline connector over fixtures/transcripts/*.json (synthetic, non-sensitive). Used by the local demo and tests."""
import json
from pathlib import Path

from ..core import config

SNAPSHOT_ID = "fixture-local"


class FixtureSource:
    def __init__(self, folder: Path = config.FIXTURES_DIR / "transcripts"):
        self.folder = Path(folder)

    def transcripts(self):
        for path in sorted(self.folder.glob("*.json")):
            yield json.loads(path.read_text(encoding="utf-8"))


class FixtureGateway:
    """Offline stand-in for MediaGatewayClient (same methods, counts `requests`) over fixtures/daily/day*.json.
    day1 is always listed; later days appear only when `days` includes them ("a new recording appears tomorrow")."""

    def __init__(self, days=(1,), folder: Path = config.FIXTURES_DIR / "daily"):
        self.requests = 0
        self.recordings, self.texts = [], {}
        for day in days:
            data = json.loads((Path(folder) / f"day{day}.json").read_text(encoding="utf-8"))
            self.recordings += data["recordings"]
            self.texts.update(data["transcripts"])

    def get_inventory(self):
        self.requests += 1
        return {"recordings": list(self.recordings), "count": len(self.recordings)}

    def get_meetings(self):
        self.requests += 1
        return {"meetings": []}

    def get_transcript(self, recording_id) -> str:
        from ..core.errors import GatewayError
        self.requests += 1
        if recording_id not in self.texts:
            raise GatewayError("NOT_FOUND", "no such transcript", 404)
        return self.texts[recording_id]

    def video_range(self, recording_id, lo, hi, sink) -> int:
        """Tiny synthetic 'mp4' (2 KiB): enough for the size probe; the dummy job never downloads video."""
        self.requests += 1
        blob = (b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + bytes(2048))[:2048]
        sink.write(blob[lo:hi + 1])
        return len(blob)
