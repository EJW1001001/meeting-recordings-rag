"""Offline tests for the records inventory (ingestion/records.py, `records` command, GET /records): date filters
(day, range, since-only, until-only, boundaries, offsets, last-days with an injected clock), missing start times,
fail-closed options, transcript filters, limit, both sources (gateway through a fake client doing exactly one
request), NO_RECORDS_IN_RANGE, table and --out output, no transcript text in any output, API route and auth."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import api, cli  # noqa: E402
from meeting_rag.core import config, statuses  # noqa: E402
from meeting_rag.core.errors import GatewayError  # noqa: E402
from meeting_rag.ingestion import records  # noqa: E402
from meeting_rag.rag import corpus  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

NOW = datetime(2026, 10, 30, 12, 0, 0, tzinfo=timezone.utc)
SECRET_TEXT = "zebra-quartz-confidential-sentence"


def ms(*args):
    return int(datetime(*args, tzinfo=timezone.utc).timestamp() * 1000)


# id, start ms (None = absent), size, transcript text (None = no transcript), snapshot label
POP = [
    ("rec-a-0001", ms(2026, 10, 30, 8), 100 * 1048576, SECRET_TEXT, "first15"),
    ("rec-b-0002", ms(2026, 10, 29, 0), 200, SECRET_TEXT, "extra3"),                  # exactly midnight
    ("rec-c-0003", ms(2026, 10, 29, 23, 59, 59), None, None, "daily-20261029"),
    ("rec-d-0004", ms(2026, 10, 28, 12), 300, SECRET_TEXT, "first15"),
    ("rec-e-0005", ms(2026, 10, 30, 0), None, None, "extra3"),                        # exactly next midnight
    ("rec-f-0006", None, 600, SECRET_TEXT, "first15"),                                 # no start time
    ("rec-g-0007", ms(2026, 10, 20, 9), 700, None, "first15"),
]


def build(path=":memory:", population=POP):
    m = Manifest(path)
    for rid, start, size, text, label in population:
        m.upsert_snapshot("snap-" + label, 1, "x", label=label)
        meta = {"meeting_key": "MK-" + rid[-4:], "duration": 1800000}
        if start is not None:
            meta["start_time"] = start
        m.upsert_recording(rid, "example-org", "snap-" + label, 0, meta, meeting_key="MK-" + rid[-4:],
                           verified_size_bytes=size)
        if text:
            m.save_transcript(rid, "PLATFORM_NATIVE", text)
    return m


@pytest.fixture
def m():
    mm = build()
    yield mm
    mm.close()


def ids(res):
    return [r["recording_id"] for r in res["records"]]


def lst(m, **kw):
    kw.setdefault("now", NOW)
    return records.list_records(m.conn, **kw)


# ---- date filters ---------------------------------------------------------------------------------
def test_unfiltered_lists_everything_newest_first_with_null_date_last(m):
    res = lst(m)
    assert ids(res) == ["rec-a-0001", "rec-e-0005", "rec-c-0003", "rec-b-0002", "rec-d-0004", "rec-g-0007", "rec-f-0006"]
    assert res["records"][-1]["start_time_utc"] is None and res["records"][-1]["day"] is None
    assert res["counts"] == {"total": 7, "in_range": 7, "matched": 7, "returned": 7, "without_start_time": 1}
    assert res["status"] == "OK"


def test_single_day_is_midnight_inclusive_to_next_midnight_exclusive(m):
    res = lst(m, date="2026-10-29")
    assert ids(res) == ["rec-c-0003", "rec-b-0002"]            # 00:00:00 in, 23:59:59 in, next day's 00:00 out
    assert res["filters"]["since_utc"] == "2026-10-29T00:00:00.000Z"
    assert res["filters"]["until_utc"] == "2026-10-29T23:59:59.999Z"
    assert res["records"][0]["day"] == "2026-10-29"


def test_range_since_and_until_dates(m):
    res = lst(m, since="2026-10-28", until="2026-10-29")
    assert ids(res) == ["rec-c-0003", "rec-b-0002", "rec-d-0004"]


def test_since_only_means_from_here_onwards_and_is_inclusive(m):
    res = lst(m, since="2026-10-30")
    assert ids(res) == ["rec-a-0001", "rec-e-0005"]
    assert res["filters"]["until_utc"] is None
    assert lst(m, since="2026-10-30T08:00:00Z")["counts"]["matched"] == 1
    assert lst(m, since="2026-10-30T08:00:00.001Z")["counts"]["matched"] == 0


def test_until_only_date_covers_whole_day_and_datetime_is_inclusive(m):
    res = lst(m, until="2026-10-29")
    assert ids(res) == ["rec-c-0003", "rec-b-0002", "rec-d-0004", "rec-g-0007"]       # up to 23:59:59.999 of the 29th
    assert ids(lst(m, until="2026-10-29T00:00:00Z")) == ["rec-b-0002", "rec-d-0004", "rec-g-0007"]   # inclusive datetime
    assert "rec-b-0002" not in ids(lst(m, until="2026-10-28T23:59:59Z"))


def test_mixed_offsets_are_converted_to_utc(m):
    # 2026-10-29T02:00+02:00 == 2026-10-29T00:00Z -> includes rec-b exactly at midnight
    assert "rec-b-0002" in ids(lst(m, since="2026-10-29T02:00:00+02:00", until="2026-10-29T23:59:59Z"))
    # 2026-10-28T19:00-05:00 == 2026-10-29T00:00Z
    assert ids(lst(m, since="2026-10-28T19:00:00-05:00", until="2026-10-28T19:00:00-05:00")) == ["rec-b-0002"]
    # naive datetime = UTC
    assert ids(lst(m, since="2026-10-29T00:00:00", until="2026-10-29T00:00:00")) == ["rec-b-0002"]


def test_date_given_as_datetime_selects_its_utc_day(m):
    assert ids(lst(m, date="2026-10-29T15:30:00Z")) == ids(lst(m, date="2026-10-29"))
    assert ids(lst(m, date="2026-10-29T01:00:00+03:00")) == ids(lst(m, date="2026-10-28"))   # = 22:00Z on the 28th


def test_last_days_with_injected_clock(m):
    res = lst(m, last_days=2)                                   # [2026-10-28T12:00Z, 2026-10-30T12:00Z]
    assert ids(res) == ["rec-a-0001", "rec-e-0005", "rec-c-0003", "rec-b-0002", "rec-d-0004"]   # 28th 12:00 is inclusive
    assert res["filters"]["since_utc"] == "2026-10-28T12:00:00.000Z"
    assert res["filters"]["until_utc"] == "2026-10-30T12:00:00.000Z"
    early = lst(m, last_days=1, now=datetime(2026, 10, 30, 8, 0, 0, tzinfo=timezone.utc))
    assert ids(early) == ["rec-a-0001", "rec-e-0005", "rec-c-0003"]          # [29th 08:00, 30th 08:00], both inclusive


def test_missing_start_time_excluded_when_filtered_and_counted(m):
    res = lst(m, since="2000-01-01")
    assert "rec-f-0006" not in ids(res) and res["counts"]["without_start_time"] == 1
    assert res["counts"]["matched"] == 6 and res["counts"]["total"] == 7


def test_no_records_in_range_status_and_counts(m):
    res = lst(m, date="2026-01-01")
    assert res["status"] == records.NO_RECORDS == "NO_RECORDS_IN_RANGE"
    assert res["records"] == [] and res["counts"] == {"total": 7, "in_range": 0, "matched": 0, "returned": 0,
                                                       "without_start_time": 1}


# ---- fail closed ----------------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [
    {"date": "2026-10-29", "since": "2026-10-28"}, {"date": "2026-10-29", "until": "2026-10-30"},
    {"date": "2026-10-29", "last_days": 3}, {"last_days": 3, "since": "2026-10-28"},
    {"last_days": 3, "until": "2026-10-28"}, {"since": "2026-10-30", "until": "2026-10-29"},
    {"date": "2026-13-45"}, {"since": "yesterday"}, {"until": ""}, {"date": ""}, {"last_days": 0}, {"limit": 0},
    {"limit": True}, {"source": "carrier-pigeon"},
])
def test_bad_or_exclusive_options_fail_closed(m, kw):
    with pytest.raises(records.RecordsError):
        lst(m, **kw)


def test_since_after_until_message_is_clear(m):
    with pytest.raises(records.RecordsError, match="since is after until"):
        lst(m, since="2026-10-30", until="2026-10-29")


# ---- transcript filter, limit, fields -------------------------------------------------------------
def test_transcript_filters(m):
    has = lst(m, transcript=True)
    no = lst(m, transcript=False)
    assert set(ids(has)) == {"rec-a-0001", "rec-b-0002", "rec-d-0004", "rec-f-0006"}
    assert set(ids(no)) == {"rec-c-0003", "rec-e-0005", "rec-g-0007"}
    assert lst(m, date="2026-10-29", transcript=True)["counts"] == {
        "total": 7, "in_range": 2, "matched": 1, "returned": 1, "without_start_time": 1}
    only_filter = lst(m, date="2026-10-29", transcript=False)
    assert ids(only_filter) == ["rec-c-0003"] and only_filter["status"] == "OK"


def test_transcript_filter_emptying_a_populated_range_is_not_no_records(m):
    res = lst(m, date="2026-10-28", transcript=False)
    assert res["counts"]["in_range"] == 1 and res["counts"]["matched"] == 0 and res["status"] == "NO_MATCHING_RECORDS"


def test_limit_keeps_the_newest_and_reports_counts(m):
    res = lst(m, limit=2)
    assert res["truncated"] is True and res["filters"]["limit"] == 2 and res["filters"]["all"] is False
    assert ids(res) == ["rec-a-0001", "rec-e-0005"]
    assert res["counts"]["matched"] == 7 and res["counts"]["returned"] == 2


def test_ties_are_ordered_by_id():
    same = ms(2026, 10, 29, 10)
    mm = build(population=[("rec-z", same, 1, None, "g"), ("rec-b", same, 1, None, "g"), ("rec-m", same, 1, None, "g")])
    assert ids(lst(mm)) == ["rec-b", "rec-m", "rec-z"]
    mm.close()


def test_record_fields(m, tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    m.set_recording_status("rec-a-0001", media_status=statuses.MEDIA_DOWNLOADED, video_path=str(video))
    m.set_recording_status("rec-b-0002", media_status=statuses.MEDIA_DOWNLOADED, video_path=str(tmp_path / "gone.mp4"))
    rec = {r["recording_id"]: r for r in lst(m)["records"]}
    a = rec["rec-a-0001"]
    assert a["short_id"] == corpus.short_id("rec-a-0001") and a["short_id"].startswith("R") and len(a["short_id"]) == 9
    assert a["start_time_utc"] == "2026-10-30T08:00:00Z" and a["day"] == "2026-10-30"
    assert a["duration_min"] == 30.0 and a["meeting_key"] == "MK-0001" and a["size_bytes"] == 100 * 1048576
    assert a["has_transcript"] is True and a["transcript_origin"] == "native" and a["transcript_source"] == "manifest"
    assert a["media_status"] == statuses.MEDIA_DOWNLOADED and a["local_video"] is True
    assert a["snapshot_label"] == "first15"
    assert rec["rec-b-0002"]["local_video"] is False                     # status says downloaded but the file is gone
    assert rec["rec-c-0003"]["size_bytes"] is None and rec["rec-c-0003"]["has_transcript"] is False
    assert rec["rec-c-0003"]["transcript_origin"] is None and rec["rec-c-0003"]["snapshot_label"] == "daily-20261029"
    assert "_start_ms" not in a


def test_no_transcript_text_anywhere_in_the_output(m):
    res = lst(m)
    assert SECRET_TEXT not in json.dumps(res) and SECRET_TEXT not in records.format_table(res)


# ---- gateway source -------------------------------------------------------------------------------
class FakeClient:
    def __init__(self, items=None):
        self.requests = 0
        self.items = items if items is not None else [
            {"recordingId": "rec-a-0001", "meetingKey": "MK-0001", "startTimeinMs": ms(2026, 10, 30, 8), "duration": 600000,
             "isTranscriptGenerated": True},
            {"recordingId": "rec-a-0001", "meetingKey": "MK-0001", "startTimeinMs": ms(2026, 10, 30, 8), "duration": 600000,
             "isTranscriptGenerated": True},                                   # duplicate id: listed once
            {"recordingId": "gw-new-1", "meetingKey": "MK-N", "startTimeinMs": ms(2026, 10, 29, 9), "duration": 1200000,
             "isTranscriptGenerated": False},
            {"recordingId": "gw-new-2", "meetingKey": "MK-N2", "startTimeinMs": ms(2026, 10, 29, 10), "duration": 1200000,
             "isTranscriptGenerated": None},
            {"recordingId": "gw-nostart", "meetingKey": "MK-N3", "duration": 5, "isTranscriptGenerated": True},
        ]

    def get_inventory(self):
        self.requests += 1
        return {"recordings": self.items, "count": len(self.items)}

    def get_meetings(self):
        raise AssertionError("not needed")

    def get_transcript(self, rid):
        raise AssertionError("never download a transcript")

    def video_range(self, *a):
        raise AssertionError("never download media")


def test_gateway_source_one_request_in_manifest_flag_and_distinct_ids(m):
    fake = FakeClient()
    res = records.list_records(m.conn, source="gateway", client=fake, pilot=config.load_pilot(), now=NOW)
    assert fake.requests == 1
    assert res["source"] == "gateway" and res["counts"]["total"] == 4 and res["counts"]["without_start_time"] == 1
    by = {r["recording_id"]: r for r in res["records"]}
    assert by["rec-a-0001"]["in_manifest"] is True and by["gw-new-1"]["in_manifest"] is False
    assert by["rec-a-0001"]["size_bytes"] == 100 * 1048576 and by["rec-a-0001"]["snapshot_label"] == "first15"
    assert by["gw-new-1"]["size_bytes"] is None and by["gw-new-1"]["media_status"] is None
    assert by["gw-new-1"]["has_transcript"] is False and by["gw-new-1"]["transcript_source"] == "gateway_flag"
    assert by["gw-new-2"]["has_transcript"] is None and by["rec-a-0001"]["duration_min"] == 10.0
    assert by["gw-new-1"]["day"] == "2026-10-29"


def test_gateway_filters_apply_and_unknown_flag_matches_neither_transcript_filter(m):
    fake = FakeClient()
    kw = dict(source="gateway", client=fake, pilot=config.load_pilot(), now=NOW)
    assert ids(records.list_records(m.conn, date="2026-10-29", **kw)) == ["gw-new-2", "gw-new-1"]
    assert ids(records.list_records(m.conn, date="2026-10-29", transcript=False, **kw)) == ["gw-new-1"]
    assert ids(records.list_records(m.conn, date="2026-10-29", transcript=True, **kw)) == []
    assert fake.requests == 3


def test_gateway_without_a_client_or_with_a_bad_wrapper_fails_closed(m):
    with pytest.raises(records.RecordsError):
        records.list_records(m.conn, source="gateway")
    bad = FakeClient()
    bad.get_inventory = lambda: {"unexpected": []}
    with pytest.raises(records.RecordsError):
        records.list_records(m.conn, source="gateway", client=bad, pilot=config.load_pilot())


def test_bad_options_do_not_reach_the_gateway(m):
    fake = FakeClient()
    with pytest.raises(records.RecordsError):
        records.list_records(m.conn, source="gateway", client=fake, pilot=config.load_pilot(), date="x")
    assert fake.requests == 0


# ---- CLI ------------------------------------------------------------------------------------------
@pytest.fixture
def run_cli(m, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "Manifest", lambda: m)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "private_dir_problem", lambda *a, **k: None)

    def go(*argv):
        capsys.readouterr()
        code = cli.main(["records", *argv])
        out = capsys.readouterr()
        return code, out.out, out.err
    return go


def test_cli_json_default_and_filters(run_cli):
    code, out, _ = run_cli("--date", "2026-10-29")
    body = json.loads(out)
    assert code == 0 and body["source"] == "manifest" and [r["recording_id"] for r in body["records"]] == \
        ["rec-c-0003", "rec-b-0002"]
    assert SECRET_TEXT not in out


def test_cli_since_until_has_no_transcript_and_limit(run_cli):
    _, out, _ = run_cli("--since", "2026-10-28", "--until", "2026-10-30", "--has-transcript", "--limit", "2")
    body = json.loads(out)
    assert [r["recording_id"] for r in body["records"]] == ["rec-a-0001", "rec-b-0002"]
    assert body["counts"]["matched"] == 3 and body["counts"]["returned"] == 2
    _, out, _ = run_cli("--no-transcript", "--since", "2026-10-30")
    assert [r["recording_id"] for r in json.loads(out)["records"]] == ["rec-e-0005"]


def test_cli_last_days_uses_the_real_clock(monkeypatch, run_cli, m):
    import time
    now_ms = int(time.time() * 1000)
    m.upsert_snapshot("snap-now", 1, "x", label="daily-now")
    m.upsert_recording("rec-fresh", "example-org", "snap-now", 0, {"start_time": now_ms - 3600_000})
    _, out, _ = run_cli("--last-days", "1")
    assert [r["recording_id"] for r in json.loads(out)["records"]] == ["rec-fresh"]


@pytest.mark.parametrize("argv", [
    ["--date", "2026-10-29", "--since", "2026-10-01"], ["--last-days", "2", "--until", "2026-10-01"],
    ["--since", "2026-10-30", "--until", "2026-10-01"], ["--date", "nonsense"], ["--limit", "0"],
])
def test_cli_exit_2_with_a_clear_message(run_cli, argv):
    code, out, err = run_cli(*argv)
    assert code == 2 and out == "" and err.strip()


def test_cli_transcript_flags_are_mutually_exclusive(run_cli):
    with pytest.raises(SystemExit) as exc:
        run_cli("--has-transcript", "--no-transcript")
    assert exc.value.code == 2


def test_cli_no_records_status(run_cli):
    code, out, _ = run_cli("--date", "2001-01-01")
    assert code == 0 and json.loads(out)["status"] == "NO_RECORDS_IN_RANGE"


def test_cli_table_format(run_cli):
    code, out, _ = run_cli("--date", "2026-10-30", "--format", "table")
    lines = out.strip().splitlines()
    assert code == 0 and "status: OK" in lines[0] and lines[2].split()[:2] == ["id", "start"]
    assert len(lines) == 3 + 2 and corpus.short_id("rec-a-0001") in out and "100.0" in out
    assert SECRET_TEXT not in out


def test_cli_out_writes_full_json_and_prints_the_header_only(run_cli, tmp_path):
    target = tmp_path / "sub" / "records.json"
    code, out, _ = run_cli("--since", "2026-10-29", "--out", str(target))
    shown = json.loads(out)
    assert code == 0 and "records" not in shown and shown["out"] == str(target) and shown["counts"]["matched"] == 4
    assert len(json.loads(target.read_text(encoding="utf-8"))["records"]) == 4


def test_cli_gateway_source_makes_one_request(run_cli, monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(cli, "_client", lambda: fake)
    code, out, _ = run_cli("--source", "gateway", "--date", "2026-10-29")
    body = json.loads(out)
    assert code == 0 and fake.requests == 1 and body["source"] == "gateway"
    assert all("in_manifest" in r for r in body["records"]) and len(body["records"]) == 2


def test_cli_gateway_failure_is_exit_1_without_details(run_cli, monkeypatch):
    class Down(FakeClient):
        def get_inventory(self):
            raise GatewayError("UPSTREAM_ERROR", "secret-detail-xyz", 502)
    monkeypatch.setattr(cli, "_client", lambda: Down())
    code, out, err = run_cli("--source", "gateway")
    assert code == 1 and "UPSTREAM_ERROR" in err and "secret-detail-xyz" not in err


# ---- API ------------------------------------------------------------------------------------------
def client(m, **kw):
    return TestClient(api.create_app(m, **kw), raise_server_exceptions=False)


def test_api_records_same_result_as_the_function(m):
    c = client(m)
    r = c.get("/records", params={"since": "2026-10-28", "until": "2026-10-29", "has_transcript": "true", "limit": 5})
    assert r.status_code == 200
    body = r.json()
    assert [x["recording_id"] for x in body["records"]] == ["rec-b-0002", "rec-d-0004"]
    assert body["filters"]["transcript"] == "has" and body["source"] == "manifest"
    assert SECRET_TEXT not in r.text
    assert c.get("/records", params={"date": "2001-01-01"}).json()["status"] == "NO_RECORDS_IN_RANGE"


@pytest.mark.parametrize("params", [
    {"date": "2026-10-29", "since": "2026-10-28"}, {"date": "bad"}, {"since": "2026-10-30", "until": "2026-10-29"},
    {"has_transcript": "true", "no_transcript": "true"}, {"limit": 0}, {"last_days": 0}, {"source": "gateway"},
    {"source": "other"}, {"since": "x" * 41},
])
def test_api_bad_parameters_are_422(m, params):
    assert client(m).get("/records", params=params).status_code == 422


def test_api_gateway_source_uses_the_configured_client(m):
    fake = FakeClient()
    c = client(m, records_client=fake, records_pilot=config.load_pilot())
    r = c.get("/records", params={"source": "gateway", "date": "2026-10-30"})
    assert r.status_code == 200 and fake.requests == 1
    assert [x["recording_id"] for x in r.json()["records"]] == ["rec-a-0001"] and r.json()["records"][0]["in_manifest"]


def test_api_auth_is_unchanged(m):
    c = client(m, api_key="s3cret-key")
    assert c.get("/records").status_code == 401
    assert c.get("/records", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/records", headers={"Authorization": "Bearer s3cret-key"}).status_code == 200
    assert c.get("/health").status_code == 200


def test_api_routes_are_exactly_the_documented_ones(m):
    assert {r.path for r in api.create_app(m).routes} == {"/health", "/corpus", "/records", "/search", "/query", "/summary"}


# ---- default cap of 10, --all ---------------------------------------------------------------------
@pytest.fixture
def big():
    pop = [(f"rec-{i:03d}", ms(2026, 10, 1) + i * 3_600_000, 1, None, "g") for i in range(22)]
    mm = build(population=pop)
    yield mm
    mm.close()


def test_default_returns_10_and_says_truncated(big):
    res = lst(big)
    assert res["counts"]["matched"] == 22 and res["counts"]["returned"] == 10 and res["truncated"] is True
    assert res["filters"]["limit"] == 10 and res["filters"]["all"] is False
    assert ids(res)[0] == "rec-021"                                       # newest first
    assert "showing 10 of 22; use --all or --limit N" in records.format_table(res)


def test_all_returns_every_match_not_truncated(big):
    res = lst(big, all_records=True)
    assert res["counts"]["returned"] == 22 and res["truncated"] is False
    assert res["filters"]["limit"] is None and res["filters"]["all"] is True
    assert "showing" not in records.format_table(res)
    assert lst(big, limit=22)["truncated"] is False


def test_all_with_limit_and_limit_above_1000_fail_closed(big):
    with pytest.raises(records.RecordsError):
        lst(big, limit=5, all_records=True)
    with pytest.raises(records.RecordsError):
        lst(big, limit=1001)
    assert lst(big, limit=1000)["counts"]["returned"] == 22


def test_cli_default_all_and_exclusive(big, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "Manifest", lambda: big)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "private_dir_problem", lambda *a, **k: None)
    assert cli.main(["records"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["counts"]["returned"] == 10 and body["truncated"] is True
    assert cli.main(["records", "--all"]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["returned"] == 22
    assert cli.main(["records", "--all", "--limit", "3"]) == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_api_default_all_and_exclusive(big):
    c = client(big)
    body = c.get("/records").json()
    assert body["counts"]["returned"] == 10 and body["truncated"] is True
    assert c.get("/records", params={"all": "true"}).json()["counts"]["returned"] == 22
    assert c.get("/records", params={"all": "true", "limit": 3}).status_code == 422
    assert c.get("/records", params={"limit": 1001}).status_code == 422
