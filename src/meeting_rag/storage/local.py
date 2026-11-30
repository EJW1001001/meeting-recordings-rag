"""Local filesystem backend under PRIVATE_DATA_DIR (gitignored)."""
import shutil
from pathlib import Path

from ..core import config


class LocalStorage:
    def __init__(self, root: Path = config.DATA_DIR):
        self.root = Path(root)

    def _path(self, logical_key: str) -> Path:
        path = (self.root / logical_key).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError("logical key escapes the storage root")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def put_text(self, logical_key, text):
        path = self._path(logical_key)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        return path.as_uri()

    def get_text(self, logical_key):
        return self._path(logical_key).read_text(encoding="utf-8")

    def put_stream(self, logical_key, stream):
        path = self._path(logical_key)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as out:
            shutil.copyfileobj(stream, out, 64 * 1024)
        tmp.replace(path)
        return path.as_uri()
