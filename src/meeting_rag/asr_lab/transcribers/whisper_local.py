"""Free, local transcription with faster-whisper (CPU)."""
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from ..audio import import_whisper_model, load_audio
from .base import Transcriber, TranscriptResult

OPTIONS = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]


class Model(Transcriber):
    def __init__(self, option: str = "base"):
        super().__init__(option or "base")
        WhisperModel = import_whisper_model()
        self._model = WhisperModel(self.option, device="cpu", compute_type="int8")

    def transcribe(self, path: str) -> TranscriptResult:
        segs, info = self._model.transcribe(load_audio(path), vad_filter=True)
        segments = [{"start": round(s.start, 1), "end": round(s.end, 1), "text": s.text.strip()} for s in segs]
        return TranscriptResult(text=" ".join(s["text"] for s in segments), segments=segments,
                                language=info.language, duration_s=round(info.duration, 1))
