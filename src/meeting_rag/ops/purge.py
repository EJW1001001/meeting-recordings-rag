"""Retention control in the code (not in the operating system): delete everything the pilot stored, on request.

Real meeting content lives only under the data directory (videos, transcripts, vectors, state database). When the POC
ends, `purge` removes it. It is a dry run unless `confirm=True`, it only ever deletes inside the configured data
directory, it refuses dangerous targets (a drive root, the home folder, the project folder) and it never follows links.
Cloud equivalent: object lifecycle rules / deletion jobs on the bucket (see docs/data_protection.md).
"""
import os
import shutil
from pathlib import Path

from ..core import config

PILOT_DIRS = ("bronze", "quarantine", "silver", "state", "index")      # what the pipeline itself writes


class PurgeRefused(ValueError):
    """The target is not a safe data directory."""


def _check_target(data_dir: Path) -> Path:
    target = Path(data_dir).resolve()
    root = config.ROOT.resolve()
    dangerous = {Path(target.anchor), Path.home().resolve(), root}
    if target in dangerous:
        raise PurgeRefused("Refusing to purge this folder: it is a drive root, the home folder or the project itself")
    if target in root.parents or target in Path.home().resolve().parents:
        raise PurgeRefused("Refusing to purge a folder that CONTAINS the project or the home folder")
    if root in target.parents and target.name != ".private_data":
        raise PurgeRefused("Refusing to purge a folder inside the project that is not .private_data")
    if target.exists() and not target.is_dir():
        raise PurgeRefused("The data directory is not a folder")
    if target.exists() and sum((target / d).exists() for d in PILOT_DIRS) < 2:
        raise PurgeRefused("Refusing to purge a folder that has fewer than two of the pilot's folders "
                           f"({', '.join(PILOT_DIRS)}): it does not look like a pilot data directory")
    return target


def _is_link(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(os.path, "isjunction", lambda p: False)(path))


def _size(path: Path) -> tuple:
    files = size = 0
    for here, dirs, names in os.walk(path):
        dirs[:] = [d for d in dirs if not _is_link(Path(here) / d)]        # never enter a symlink or junction
        for n in names:
            f = Path(here) / n
            if not f.is_symlink():
                files += 1
                size += f.stat().st_size
    return files, size


def plan(data_dir=None, include_other: bool = False) -> dict:
    """What a purge would delete: per top-level folder, file count and bytes. Names are folder names only."""
    target = _check_target(data_dir or config.DATA_DIR)
    if not target.exists():
        return {"data_dir": str(target), "folders": {}, "files": 0, "bytes": 0}
    folders = {}
    for child in sorted(target.iterdir()):
        if _is_link(child):
            continue                                      # never follow or delete links
        if child.name in PILOT_DIRS or include_other:
            files, size = _size(child) if child.is_dir() else (1, child.stat().st_size)
            folders[child.name] = {"files": files, "bytes": size}
    return {"data_dir": str(target), "folders": folders, "files": sum(f["files"] for f in folders.values()),
            "bytes": sum(f["bytes"] for f in folders.values())}


def purge(data_dir=None, confirm: bool = False, include_other: bool = False) -> dict:
    """Dry run by default. With confirm=True deletes the planned folders (the data directory itself stays)."""
    report = plan(data_dir, include_other)
    report["deleted"] = False
    if not confirm:
        return report
    target = Path(report["data_dir"])
    failed = {}
    for name in report["folders"]:
        path = target / name
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError as exc:                         # a file in use (Windows) must not hide the rest of the report
            failed[name] = type(exc).__name__
    report["deleted"] = not failed
    report["not_deleted"] = failed
    return report
