"""Pilot recording view: read-only endpoints over a SYNTHETIC pilot database built in a tmp dir (never the real one),
the video endpoint with HTTP Range, its path/id guards, and the page. No server is started (TestClient only)."""
import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi.testclient import TestClient  # noqa: E402

from meeting_rag.core import fingerprint, statuses  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from visual_lab import server as lab_server  # noqa: E402

START = int(datetime(2026, 10, 29, 10, 0, tzinfo=timezone.utc).timestamp() * 1000)
VIDEO = bytes(range(256)) * 8                      # 2048 synthetic bytes, every offset distinguishable by value % 256


def _add(m, rid, start, texts, video_path=None):
    m.upsert_snapshot("snap-p", 1, "x", label="first15")
    meta = {"meeting_key": "MK-" + rid[-4:], "duration": 1800}
    if start:
        meta["start_time"] = start
    m.upsert_recording(rid, "example-org", "snap-p", 0, meta, meeting_key="MK-" + rid[-4:], verified_size_bytes=len(VIDEO))
    tid, _ = m.save_transcript(rid, "PLATFORM_NATIVE", " ".join(texts))
    m.replace_chunks(tid, [{"chunk_id": fingerprint.chunk_id(tid, i, fingerprint.sha256_text(t)), "transcript_id": tid,
                            "recording_id": rid, "chunk_no": i, "body": t, "content_sha256": fingerprint.sha256_text(t),
                            "start_ms": i * 1000, "end_ms": i * 1000 + 900} for i, t in enumerate(texts)])
    if video_path is not None:
        m.set_recording_status(rid, media_status=statuses.MEDIA_DOWNLOADED, video_path=str(video_path))


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    data = tmp_path / "data"
    videos = data / "bronze" / "videos" / "example-org"
    videos.mkdir(parents=True)
    good = videos / "rec-good.mp4"
    good.write_bytes(VIDEO)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"SECRET-OUTSIDE")
    m = Manifest(data / "state" / "meeting_rag.sqlite")
    texts = [f"synthetic chunk number {i} about the roadmap" for i in range(6)]
    _add(m, "rec-good", START, texts, good)
    _add(m, "rec-novideo", START + 1000, ["only text here"])
    _add(m, "rec-outside", START + 2000, ["x"], outside)
    _add(m, "rec-dotdot", START + 3000, ["x"], videos / ".." / ".." / ".." / "outside.mp4")
    _add(m, "rec-missing", START + 4000, ["x"], videos / "gone.mp4")
    m.close()
    monkeypatch.setenv("MEETING_LOCAL_DATA_DIR", str(data))
    monkeypatch.setattr(lab_server, "DEMO_DIR", tmp_path / "demo")
    client = TestClient(lab_server.create_app(), base_url="http://127.0.0.1:8030", headers={"X-Lab": "1"})
    return client, data, tmp_path


def _digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---- recording endpoint -------------------------------------------------------------------------------------------------
def test_recording_returns_metadata_and_ordered_chunks_with_the_cited_ones_flagged(pilot):
    client, _, _ = pilot
    r = client.get("/api/pilot/recording/rec-good?chunks=4,2")
    assert r.status_code == 200
    j = r.json()
    assert j["meeting_key"] == "MK-good" and j["start_time_utc"] == "2026-10-29T10:00:00Z" and j["duration"] == 1800
    assert j["transcript_origin"] == "PLATFORM_NATIVE" and j["has_video"] is True
    assert j["video_url"] == "/api/pilot/media/rec-good" and j["video_note"] is None
    assert [c["chunk_no"] for c in j["chunks"]] == [0, 1, 2, 3, 4, 5]
    assert j["highlight"] == [2, 4] and [c["chunk_no"] for c in j["chunks"] if c["cited"]] == [2, 4]
    assert j["chunks"][3]["body"] == "synthetic chunk number 3 about the roadmap" and j["chunks"][3]["start_ms"] == 3000
    assert "video_path" not in json.dumps(j) and "bronze" not in json.dumps(j)


def test_recording_without_chunks_param_has_nothing_highlighted_and_bad_chunks_are_422(pilot):
    client, _, _ = pilot
    j = client.get("/api/pilot/recording/rec-good").json()
    assert j["highlight"] == [] and not any(c["cited"] for c in j["chunks"])
    for bad in ("a", "1,,2", "-1", "1;2", ",".join(["1"] * 51)):
        assert client.get("/api/pilot/recording/rec-good", params={"chunks": bad}).status_code == 422


def test_no_local_video_gives_a_clear_note(pilot):
    client, _, _ = pilot
    for rid in ("rec-novideo", "rec-outside", "rec-dotdot", "rec-missing"):
        j = client.get(f"/api/pilot/recording/{rid}").json()
        assert j["has_video"] is False and j["video_url"] is None
        assert "not downloaded" in j["video_note"] and "token" in j["video_note"]


def test_unknown_or_invalid_ids_are_404(pilot):
    client, _, _ = pilot
    for bad in ("nope", "..", "rec%2Fgood", "rec good", "x" * 200, "rec-GOOD"):
        assert client.get(f"/api/pilot/recording/{bad}").status_code == 404, bad
        assert client.get(f"/api/pilot/media/{bad}").status_code == 404, bad


def test_the_list_is_newest_first_with_short_ids_and_counts(pilot):
    client, _, _ = pilot
    j = client.get("/api/pilot/recordings").json()
    assert j["configured"] is True and j["total"] == 5
    assert [x["recording_id"] for x in j["recordings"]] == ["rec-missing", "rec-dotdot", "rec-outside", "rec-novideo", "rec-good"]
    good = j["recordings"][-1]
    assert good["chunks"] == 6 and good["has_video"] is True and good["short_id"].startswith("R") and len(good["short_id"]) == 9
    assert [x["has_video"] for x in j["recordings"]] == [False, False, False, False, True]


# ---- no pilot database --------------------------------------------------------------------------------------------------
def test_no_pilot_database_configured_or_present_gives_a_clear_message(pilot, monkeypatch, tmp_path):
    client, _, _ = pilot
    monkeypatch.delenv("MEETING_LOCAL_DATA_DIR")
    j = client.get("/api/pilot/recordings").json()
    assert j["configured"] is False and "MEETING_LOCAL_DATA_DIR" in j["message"] and j["recordings"] == []
    r = client.get("/api/pilot/recording/rec-good")
    assert r.status_code == 503 and "MEETING_LOCAL_DATA_DIR" in r.json()["detail"]
    assert client.get("/api/pilot/media/rec-good").status_code == 503
    monkeypatch.setenv("MEETING_LOCAL_DATA_DIR", str(tmp_path / "empty"))
    assert "not found" in client.get("/api/pilot/recordings").json()["message"]
    assert "not found" in client.get("/api/pilot/recording/rec-good").json()["detail"]
    assert not (tmp_path / "empty").exists()                                   # nothing was created


# ---- read-only ------------------------------------------------------------------------------------------------------------
def test_the_pilot_database_is_opened_read_only_and_is_never_changed(pilot):
    client, data, _ = pilot
    db = data / "state" / "meeting_rag.sqlite"
    before = _digest(db)
    for url in ("/api/pilot/recordings", "/api/pilot/recording/rec-good?chunks=1", "/api/pilot/media/rec-good"):
        assert client.get(url).status_code == 200
    conn = lab_server._pilot_conn()
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM chunks")
    conn.close()
    assert _digest(db) == before
    assert client.post("/api/pilot/recording/rec-good", json={}).status_code == 405


# ---- media endpoint -------------------------------------------------------------------------------------------------------
def test_media_serves_the_whole_file_and_advertises_ranges(pilot):
    client, _, _ = pilot
    r = client.get("/api/pilot/media/rec-good")
    assert r.status_code == 200 and r.content == VIDEO
    assert r.headers["content-type"] == "video/mp4" and r.headers["accept-ranges"] == "bytes"
    assert r.headers["content-length"] == str(len(VIDEO))


@pytest.mark.parametrize("header,first,last", [
    ("bytes=0-0", 0, 0), ("bytes=0-99", 0, 99), ("bytes=100-199", 100, 199), ("bytes=2000-", 2000, 2047),
    ("bytes=-48", 2000, 2047), ("bytes=2040-9999", 2040, 2047), ("bytes=0-", 0, 2047), ("bytes=-99999", 0, 2047)])
def test_media_range_requests_return_206_with_the_right_bytes(pilot, header, first, last):
    client, _, _ = pilot
    r = client.get("/api/pilot/media/rec-good", headers={"Range": header})
    assert r.status_code == 206
    assert r.headers["content-range"] == f"bytes {first}-{last}/{len(VIDEO)}"
    assert r.headers["content-length"] == str(last - first + 1) and r.headers["content-type"] == "video/mp4"
    assert r.content == VIDEO[first:last + 1]


@pytest.mark.parametrize("header", ["bytes=2048-", "bytes=5000-6000", "bytes=9-3", "bytes=0-1,5-6", "bytes=-0", "bytes=-",
                                    "items=0-1", "bytes=a-b"])
def test_media_unsatisfiable_ranges_return_416(pilot, header):
    client, _, _ = pilot
    r = client.get("/api/pilot/media/rec-good", headers={"Range": header})
    assert r.status_code == 416 and r.headers["content-range"] == f"bytes */{len(VIDEO)}"


def test_media_is_streamed_in_bounded_blocks(pilot, monkeypatch):
    client, _, _ = pilot
    monkeypatch.setattr(lab_server, "MEDIA_BLOCK", 100)
    sizes = []
    real = lab_server._file_blocks

    def spy(f, start, length):
        for block in real(f, start, length):
            sizes.append(len(block))
            yield block
    monkeypatch.setattr(lab_server, "_file_blocks", spy)
    r = client.get("/api/pilot/media/rec-good", headers={"Range": "bytes=10-1009"})
    assert r.content == VIDEO[10:1010] and max(sizes) <= 100 and len(sizes) == 10


def test_media_refuses_a_video_path_outside_the_bronze_folder(pilot):
    client, _, _ = pilot
    for rid in ("rec-outside", "rec-dotdot", "rec-missing", "rec-novideo"):
        r = client.get(f"/api/pilot/media/{rid}")
        assert r.status_code == 404 and b"SECRET" not in r.content, rid
        assert client.get(f"/api/pilot/media/{rid}", headers={"Range": "bytes=0-5"}).status_code == 404


def test_media_refuses_a_symlink_that_escapes_the_bronze_folder(pilot):
    client, data, tmp = pilot
    link = data / "bronze" / "videos" / "example-org" / "link.mp4"
    try:
        os.symlink(tmp / "outside.mp4", link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this platform/user")
    db = sqlite3.connect(data / "state" / "meeting_rag.sqlite")
    db.execute("UPDATE recordings SET video_path=? WHERE recording_id='rec-novideo'", (str(link),))   # test setup, tmp DB
    db.commit()
    db.close()
    assert client.get("/api/pilot/media/rec-novideo").status_code == 404
    assert client.get("/api/pilot/recording/rec-novideo").json()["has_video"] is False


def test_media_refuses_a_sibling_folder_with_the_same_prefix(pilot):
    client, data, _ = pilot
    twin = data / "bronze" / "videos_evil"
    twin.mkdir()
    (twin / "v.mp4").write_bytes(b"EVIL")
    db = sqlite3.connect(data / "state" / "meeting_rag.sqlite")
    db.execute("UPDATE recordings SET video_path=? WHERE recording_id='rec-novideo'", (str(twin / "v.mp4"),))
    db.commit()
    db.close()
    assert client.get("/api/pilot/media/rec-novideo").status_code == 404


# ---- the page --------------------------------------------------------------------------------------------------------------
def test_the_page_has_the_pilot_recording_view_and_keeps_every_previous_tab(pilot):
    client, _, _ = pilot
    html = client.get("/").text
    for tab in ("1 · Process", "2 · Compare", "3 · Flow", "4 · Pilot recording"):
        assert tab in html, tab
    for marker in ('id="v-pilot"', 'id="tab-pilot"', 'id="pl-video"', 'id="pl-chunks"', 'id="pl-list"', "Pilot recordings",
                   "URLSearchParams(location.search)", "/api/pilot/recording/", 'get("chunks")', 'get("q")', "scrollIntoView"):
        assert marker in html, marker
    for kept in ('id="v-process"', 'id="v-compare"', 'id="v-flow"', "Meeting Gateway", "Gateway Pilot"):
        assert kept in html, kept
    for gone in ("reviewer", "Our program", "Local API"):
        assert gone not in html, gone
    script = html[html.index("// ---------- Pilot recording view"):html.index("(async()=>{\n  const o=await api")]
    assert "innerHTML" not in script and "insertAdjacentHTML" not in script        # every pilot value goes in as text
