"""Round-3 review fixes (2026-10-28): safe labeling aliases/manifest, atomic writes, purge marker rule, more synced
services, CLI guard before the DB file exists, null LLM content, token edge cases."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import cli  # noqa: E402
from meeting_rag.connectors.media_gateway import MediaGatewayClient, GatewayError  # noqa: E402
from meeting_rag.core import config  # noqa: E402
from meeting_rag.evaluation import labeling  # noqa: E402
from meeting_rag.llm import summarize  # noqa: E402
from meeting_rag.ops import purge  # noqa: E402
from test_review_rag import build_world  # noqa: E402
from test_uc17_token_expiry import ENV, Clock, FakeNet, Resp  # noqa: E402


# ---- labeling aliases and export manifest ------------------------------------------------------------------
def test_aliases_are_letters_only_and_unique_beyond_26():
    names = [labeling._alias(i) for i in range(80)]
    assert names[:3] == ["A", "B", "C"] and names[25] == "Z" and names[26] == "AA" and names[27] == "AB"
    assert len(set(names)) == 80 and all(n.isalpha() and n.isupper() for n in names)


def test_export_manifest_only_removes_its_own_txt_files(tmp_path):
    m, _, _ = build_world()
    outside = tmp_path / "outside.txt"
    outside.write_text("precious")
    out = tmp_path / "export"
    out.mkdir()
    (out / "my_queries.json").write_text("{}")
    (out / "sub").mkdir()
    (out / "sub" / "x.txt").write_text("keep")
    (out / "old.txt").write_text("ours, earlier run")
    (out / labeling.EXPORT_MANIFEST).write_text(json.dumps(["../outside.txt", "my_queries.json", "sub", "sub/x.txt", 5, "old.txt"]))
    labeling.export_transcripts(m, out)
    assert outside.exists() and (out / "my_queries.json").exists() and (out / "sub" / "x.txt").exists()
    assert not (out / "old.txt").exists()


def test_a_manifest_that_is_not_a_list_does_not_crash(tmp_path):
    m, _, _ = build_world()
    (tmp_path / labeling.EXPORT_MANIFEST).write_text("5")
    assert labeling.export_transcripts(m, tmp_path)


def test_atomic_write_never_exposes_a_partial_file_and_cleans_its_temp(tmp_path, monkeypatch):
    path = tmp_path / "q.json"
    path.write_text("OLD", encoding="utf-8")
    real = Path.write_text

    def half_then_fail(self, text, *a, **k):
        real(self, text[:2], *a, **k)            # a crash in the middle of the write
        raise OSError("disk full")
    monkeypatch.setattr(Path, "write_text", half_then_fail)
    with pytest.raises(OSError):
        labeling._write_atomic(path, "NEW-CONTENT")
    monkeypatch.undo()
    assert path.read_text(encoding="utf-8") == "OLD" and list(tmp_path.glob("*.tmp")) == []


# ---- purge ------------------------------------------------------------------------------------------------
def test_purge_needs_two_pilot_folders_so_a_web_project_is_not_wiped(tmp_path):
    (tmp_path / "index").mkdir()
    (tmp_path / "index" / "page.html").write_text("<html>")
    (tmp_path / "src").mkdir()
    with pytest.raises(purge.PurgeRefused):
        purge.purge(tmp_path, confirm=True, include_other=True)
    assert (tmp_path / "src").exists() and (tmp_path / "index" / "page.html").exists()


def test_a_short_root_like_d_data_is_not_refused_just_for_its_length(tmp_path):
    target = Path(tmp_path.anchor) / "zz_unit_test_nonexistent_data"
    assert not target.exists() and purge.plan(target)["files"] == 0


# ---- synced services -------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["Box", "MEGA", "pCloud Drive", "Box - Contoso", "OneDrive - Contoso", "Dropbox"])
def test_more_sync_services_are_detected(tmp_path, name):
    assert config.private_dir_problem(tmp_path / name / "data")


@pytest.mark.parametrize("name", ["sandbox", "boxing_stats", "megabytes", "local"])
def test_short_names_inside_other_words_are_not_flagged(tmp_path, name):
    assert config.private_dir_problem(tmp_path / name / "data") is None


@pytest.mark.parametrize("cmd", ["inventory", "report", "index"])
def test_these_commands_check_the_location_before_creating_the_database(tmp_path, monkeypatch, capsys, cmd):
    db = tmp_path / "OneDrive" / "state" / "x.sqlite"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "local")
    monkeypatch.setattr(config, "DB_PATH", db)
    assert cli.main([cmd]) == 2 and "synced folder" in capsys.readouterr().err
    assert not db.exists() and not db.parent.exists()


# ---- summarize --------------------------------------------------------------------------------------------
class Sess:
    trust_env = True

    def __init__(self, body):
        self.body = body

    def post(self, url, **kw):
        return SimpleNamespace(status_code=200, headers={}, raise_for_status=lambda: None, json=lambda: self.body)


@pytest.mark.parametrize("body", [{"message": None}, {"message": {"content": None}}, {"message": {"content": 5}}, {}, {"message": []}])
def test_a_reply_without_text_is_a_summary_error_not_a_crash(body):
    with pytest.raises(summarize.SummaryError):
        summarize.LocalLLM("m", session=Sess(body))("s", "u")


def test_the_llm_session_ignores_proxy_environment_variables():
    sess = Sess({"message": {"content": "x"}})
    summarize.LocalLLM("m", session=sess)
    assert sess.trust_env is False


@pytest.mark.parametrize("raw,expected", [("<THINK>x</THINK>- A", "- A"), ("<Think>never closed", ""), (None, "")])
def test_think_tags_are_removed_whatever_their_case(raw, expected):
    assert summarize.clean(raw) == expected


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434" + chr(92) + "x","http://127.0.0.1:11434/\tpath", "http://127.0.0.1:11434/\npath"])
def test_control_characters_and_backslashes_in_the_llm_url_are_refused(url):
    with pytest.raises(summarize.SummaryError):
        summarize.check_local_url(url)


# ---- gateway token edge cases ------------------------------------------------------------------------------
class OneAnswer(FakeNet):
    def __init__(self, clock, body):
        super().__init__(clock)
        self.body = body

    def post(self, url, json=None, **kw):
        return Resp(200, json_body=self.body)


@pytest.mark.parametrize("expires", [0, -5, 10 ** 400, float("inf"), "soon", None, [1]])
def test_a_token_answer_with_a_bad_lifetime_is_classified(expires):
    clock = Clock()
    client = MediaGatewayClient(ENV, session=OneAnswer(clock, {"access_token": "t", "expires_in": expires}), clock=clock)
    with pytest.raises(GatewayError) as e:
        client.token()
    assert e.value.code == "AUTH_TOKEN_FAILED" and "t" != str(e.value)
