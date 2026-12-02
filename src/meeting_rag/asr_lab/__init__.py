"""Speech-to-text building blocks (the fallback when the video platform has no transcript) and the model benchmark.

audio.py        any media file -> 16 kHz mono samples (imageio-ffmpeg; PyAV can be blocked by Windows Smart App Control)
transcribers/   pluggable models: one file per model with OPTIONS and Model.transcribe(); the only place that changes to try a new one
evaluation/     WER / CER / RTF and the benchmark (python apps/lab_run_benchmark.py <model> <model> ...)
The pilot pipeline (meeting_rag.ingestion.asr) and the visual lab reuse transcribers/ and audio.py.
"""
