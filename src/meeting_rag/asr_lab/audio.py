"""Audio helpers for local models.

load_audio(path)        any video/audio file → 16 kHz mono float32 numpy array.
                        PyAV if it loads; else the ffmpeg.exe from `pip install imageio-ffmpeg` (or ffmpeg on PATH).
                        PyAV can be blocked by Windows Smart App Control.
import_whisper_model()  faster_whisper.WhisperModel even when PyAV is blocked.
"""
import shutil
import subprocess
import sys
import types

import numpy as np

SR = 16000


def _av_available():
    try:
        import av
        return hasattr(av, "open")   # False for our stub
    except ImportError:
        return False


def _ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("No audio decoder: run `pip install imageio-ffmpeg`.")
        return exe


def load_audio(path, sr=SR):
    if _av_available():
        import av
        chunks = []
        with av.open(str(path)) as container:
            stream = next(s for s in container.streams if s.type == "audio")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
            for frame in container.decode(stream):
                chunks += [f.to_ndarray() for f in resampler.resample(frame)]
            chunks += [f.to_ndarray() for f in resampler.resample(None)]
        return np.concatenate(chunks, axis=1).flatten().astype(np.float32) / 32768.0
    out = subprocess.run([_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-i", str(path),
                          "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"], capture_output=True, check=True)
    return np.frombuffer(out.stdout, np.int16).astype(np.float32) / 32768.0


def import_whisper_model():
    if not _av_available() and "av" not in sys.modules:
        sys.modules["av"] = types.ModuleType("av")   # stub: we pass numpy audio, PyAV is never called
    from faster_whisper import WhisperModel
    return WhisperModel
