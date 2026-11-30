"""Result object returned by every transcriber."""
from dataclasses import dataclass, field


@dataclass
class TranscriptResult:
    text: str                                       # full transcript
    segments: list = field(default_factory=list)    # [{"start": s, "end": s, "text": "..."}]
    language: str = ""
    duration_s: float = 0.0
