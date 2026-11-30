"""Retention control: purge is a dry run by default, stays inside the data directory and refuses dangerous targets."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import cli  # noqa: E402
from meeting_rag.core import config  # noqa: E402
from meeting_rag.ops import purge  # noqa: E402


@pytest.fixture
def data(tmp_path):
    base = tmp_path / "x" / "private_data" / "platform_pilot"
    for rel, size in (("bronze/videos/ORG/a.mp4", 100), ("bronze/manifests/ORG/a.json", 10), ("silver/transcripts/A.txt", 5),
                      ("state/meeting_rag.sqlite", 20), ("index/minilm.sqlite", 7), ("quarantine/ORG/b.part", 3),
                      ("voice_samples/me.m4a", 50), ("notes.txt", 1)):
        f = base / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * size)
    return base


def test_plan_counts_only_pilot_folders_by_default(data):
    p = purge.plan(data)
    assert set(p["folders"]) == {"bronze", "quarantine", "silver", "state", "index"}
    assert p["files"] == 6 and p["bytes"] == 145
    assert "voice_samples" not in p["folders"] and "notes.txt" not in p["folders"]


def test_dry_run_deletes_nothing(data):
    report = purge.purge(data)
    assert report["deleted"] is False and (data / "bronze" / "videos" / "ORG" / "a.mp4").exists()


def test_confirm_deletes_pilot_data_but_keeps_other_files_and_the_folder(data):
    report = purge.purge(data, confirm=True)
    assert report["deleted"] is True
    for gone in ("bronze", "quarantine", "silver", "state", "index"):
        assert not (data / gone).exists()
    assert (data / "voice_samples" / "me.m4a").exists() and (data / "notes.txt").exists() and data.exists()


def test_include_other_removes_everything_inside_the_folder(data):
    purge.purge(data, confirm=True, include_other=True)
    assert data.exists() and list(data.iterdir()) == []


@pytest.mark.parametrize("target", [lambda tmp: Path(tmp.anchor), lambda tmp: Path.home(), lambda tmp: config.ROOT,
                                    lambda tmp: config.ROOT.parent])
def test_dangerous_targets_are_refused(tmp_path, target):
    with pytest.raises(purge.PurgeRefused):
        purge.purge(target(tmp_path), confirm=True)


def test_a_folder_inside_the_project_other_than_private_data_is_refused():
    with pytest.raises(purge.PurgeRefused):
        purge.plan(config.ROOT / "src")


def test_links_are_never_followed(data, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("precious", encoding="utf-8")
    try:
        (data / "bronze" / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not allowed here")
    purge.purge(data, confirm=True)
    assert (outside / "keep.txt").read_text(encoding="utf-8") == "precious"


def test_missing_folder_is_an_empty_plan(tmp_path):
    assert purge.plan(tmp_path / "nothing" / "here" / "data")["files"] == 0


def test_cli_purge_is_a_dry_run_without_the_confirm_flag(data, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "DB_PATH", data.parent / "elsewhere.sqlite")
    assert cli.main(["purge"]) == 0
    assert (data / "silver" / "transcripts" / "A.txt").exists() and '"deleted": false' in capsys.readouterr().out
    assert cli.main(["purge", "--confirm-delete"]) == 0
    assert not (data / "silver").exists()
