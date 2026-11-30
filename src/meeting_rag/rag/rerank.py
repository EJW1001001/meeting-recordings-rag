"""Optional cross-encoder reranker (OFF by default). Scores (question, passage) pairs locally on CPU; nothing leaves the machine.

The model must already be in the Hugging Face cache (offline: it is never downloaded here). The light model measured in
`reports/reranker_light_experiment.md` is `cross-encoder/ms-marco-MiniLM-L-6-v2`. Scores are mapped to 0..1 (sigmoid of the logit),
so thresholds are comparable between models only after a new calibration.
"""
import math
import os

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker:
    """Callable `(question, texts) -> [score in 0..1]`, one score per text, same order."""

    def __init__(self, model: str = DEFAULT_MODEL, max_length: int = 512):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import CrossEncoder          # imported only when the reranker is switched on
        self._model = CrossEncoder(model, max_length=max_length, device="cpu")

    def __call__(self, question: str, texts: list) -> list:
        if not texts:
            return []
        raw = self._model.predict([(question, t) for t in texts], batch_size=8, show_progress_bar=False)
        return [float(x) if 0.0 <= float(x) <= 1.0 else _sigmoid(float(x)) for x in raw]
