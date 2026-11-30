"""Local ASR fallback for the pilot: reuses the lab's decoder and faster-whisper plug-in (asr_lab/).
One model instance per batch; segments are converted to milliseconds. Heavy imports happen lazily."""
import subprocess

from .transcript import NoAudio, NoSpeech


class LocalTranscriber:
    def __init__(self, model_name="small"):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from ..asr_lab.transcribers.whisper_local import Model
            self._model = Model(self.model_name)
        return self._model

    def __call__(self, recording_row) -> dict:
        path = recording_row["video_path"]
        if not path:
            raise NoAudio("no local video")
        try:
            result = self._load().transcribe(path)
        except (subprocess.CalledProcessError, StopIteration) as exc:   # ffmpeg found no audio stream
            raise NoAudio("media has no decodable audio") from exc
        segments = [{"start_ms": round(s["start"] * 1000), "end_ms": round(s["end"] * 1000), "speaker": None,
                     "text": s["text"]} for s in result.segments if s["text"].strip()]
        if not segments:
            raise NoSpeech("ASR produced no usable speech")
        return {"text": "\n".join(s["text"] for s in segments), "segments": segments,
                "language": result.language, "model_name": f"faster-whisper:{self.model_name}"}
