"""What every connector gives the pipeline."""
from typing import Iterable, Protocol


class TranscriptSource(Protocol):
    def transcripts(self) -> Iterable[dict]:
        """Yield {recording_id, title, origin, language, text | segments[{start_ms, end_ms, text}]}."""
        ...
