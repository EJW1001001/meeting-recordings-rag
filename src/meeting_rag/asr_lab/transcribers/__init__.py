"""Model registry. get_transcriber("whisper_local:small") loads transcribers/whisper_local.py → Model("small")."""
import ast
import importlib
import pathlib

from .base import Transcriber, TranscriptResult  # noqa: F401


def available_models():
    """Every '<module>:<option>' from each module's OPTIONS list (read without loading any model)."""
    specs = []
    for f in sorted(pathlib.Path(__file__).parent.glob("*.py")):
        if f.stem in ("__init__", "base"):
            continue
        opts = [""]
        for node in ast.parse(f.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "OPTIONS":
                opts = ast.literal_eval(node.value)
        specs += [f"{f.stem}:{o}" for o in opts]
    return specs


def get_transcriber(spec: str) -> Transcriber:
    module_name, _, option = spec.partition(":")
    module = importlib.import_module(f"{__name__}.{module_name}")
    return module.Model(option)
