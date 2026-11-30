"""The contract every transcription model or API must follow.

To add a model: create transcribers/<name>.py with
    OPTIONS = ["..."]                      # choices of the benchmark and the visual lab
    class Model(Transcriber):
        def transcribe(self, path) -> TranscriptResult: ...
Then select "<name>:<option>". Nothing else in the service changes.
"""
from abc import ABC, abstractmethod

from ..domain import TranscriptResult  # noqa: F401  (re-exported for model modules)


class Transcriber(ABC):
    """option = whatever follows ':' in the model spec (e.g. model size)."""

    def __init__(self, option: str = ""):
        self.option = option

    @property
    def name(self) -> str:
        return f"{self.__class__.__module__.split('.')[-1]}:{self.option}"

    @abstractmethod
    def transcribe(self, path: str) -> TranscriptResult:
        ...
