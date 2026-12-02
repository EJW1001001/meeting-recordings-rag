"""What every connector gives the pipeline. The pipeline depends on these protocols only, never on a vendor:
plug in any video/meeting platform by writing one adapter that satisfies `RecordingProvider`."""
from typing import Iterable, Protocol, runtime_checkable


class TranscriptSource(Protocol):
    def transcripts(self) -> Iterable[dict]:
        """Yield {recording_id, title, origin, language, text | segments[{start_ms, end_ms, text}]}."""
        ...


@runtime_checkable
class RecordingProvider(Protocol):
    """A source of meeting recordings (inventory, optional native transcript, ranged video download).

    Adapters shipped here: `media_gateway.MediaGatewayClient` (generic HTTP API behind an OAuth client-credentials
    token, four GET routes) and `fixture.FixtureGateway` (offline, synthetic). JSON field names of the inventory are
    mapped in config/pilot.yaml (`gateway_mapping`), so a different platform usually needs only a new mapping or a thin
    adapter that exposes these four methods.
    """
    requests: int          # HTTP requests made so far (run summaries)

    def get_inventory(self) -> dict:
        """The recordings list payload; its list key and item fields are named by `gateway_mapping`."""
        ...

    def get_meetings(self) -> dict:
        """{"meetings": [{<meeting_key_field>: ..., "topic": ...}]} used only for titles; may be empty."""
        ...

    def get_transcript(self, recording_id: str) -> str:
        """The platform's native transcript as text. Raise GatewayError when there is none."""
        ...

    def video_range(self, recording_id: str, lo: int, hi: int, sink) -> int:
        """Write bytes [lo, hi] (at most 4 MiB) to `sink`; return the full file size."""
        ...
