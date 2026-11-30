"""Offline tests for the query engine (rag/query_engine.py, `query` command, POST /query): date filter BEFORE
retrieval, `latest N`, per-video vs N, cross-video ranking, statuses, links, fail-closed dates, --out, API parity.
Synthetic recordings with different start times, HashEmbedder, in-memory vector index: no model, no network."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag import api, cli  # noqa: E402
from meeting_rag.core import config, fingerprint, statuses  # noqa: E402
from meeting_rag.rag import corpus, query_engine as qe, keyword as rag  # noqa: E402
from meeting_rag.rag.embedding import HashEmbedder  # noqa: E402
from meeting_rag.rag.vector_index import LocalVectorIndex  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402

NOW = datetime(2026, 10, 30, 12, 0, 0, tzinfo=timezone.utc)


def ms(*args):
    return int(datetime(*args, tzinfo=timezone.utc).timestamp() * 1000)


# id, start ms (None = absent), size, chunk texts (None = no transcript)
DEG = "model degradation observed in production accuracy"
POP = [
    ("rec-new-0001", ms(2026, 10, 30, 8), 100,
     [DEG + " first mention", "budget review next quarter", "model degradation again after the release"]),
    ("rec-mid-0002", ms(2026, 10, 29, 10), 200, ["model degradation monitoring plan agreed"]),
    ("rec-old-0003", ms(2026, 10, 20, 9), 300, ["model degradation model degradation perfect match"]),
    ("rec-nosize-0004", ms(2026, 10, 30, 7), None, ["model degradation without a verified size"]),
    ("rec-notext-0005", ms(2026, 10, 30, 6), 500, None),
    ("rec-nostart-0006", None, 600, ["model degradation but no start time"]),
    ("rec-other-0007", ms(2026, 10, 29, 11), 700, ["holiday calendar published for the whole team"]),
]


def add(m, rid, start, size, texts, extra_meta=None):
    m.upsert_snapshot("snap-q", 1, "x", label="first15")
    meta = {"meeting_key": "MK-" + rid[-4:], "duration": 1800, **(extra_meta or {})}
    if start is not None:
        meta["start_time"] = start
    m.upsert_recording(rid, "example-org", "snap-q", 0, meta, meeting_key="MK-" + rid[-4:], verified_size_bytes=size)
    if texts is None:
        return
    tid, _ = m.save_transcript(rid, "PLATFORM_NATIVE", " ".join(texts))
    m.replace_chunks(tid, [{"chunk_id": fingerprint.chunk_id(tid, i, fingerprint.sha256_text(t)), "transcript_id": tid,
                            "recording_id": rid, "chunk_no": i, "body": t, "content_sha256": fingerprint.sha256_text(t),
                            "start_ms": None, "end_ms": None} for i, t in enumerate(texts)])


def embed_all(m, idx, emb):
    rows = m.conn.execute("SELECT chunk_id, recording_id, transcript_id, body FROM chunks ORDER BY chunk_id").fetchall()
    idx.upsert([r["chunk_id"] for r in rows], emb.embed([r["body"] for r in rows]),
               [{"recording_id": r["recording_id"], "transcript_id": r["transcript_id"]} for r in rows])


@pytest.fixture
def world():
    m, emb, idx = Manifest(":memory:"), HashEmbedder(), LocalVectorIndex(":memory:")
    for rid, start, size, texts in POP:
        add(m, rid, start, size, texts)
    embed_all(m, idx, emb)
    yield m, idx, emb
    idx.close()
    m.close()


def run(world, q="model degradation", mode="hybrid", **kw):
    m, idx, emb = world
    kw.setdefault("now", NOW)
    return qe.run_query(m.conn, idx, emb, q, mode, **kw)


def ids(res):
    return [x["recording_id"] for x in res["matches"]]


# ---- date filter: boundaries, timezone, clock ------------------------------------------------------
def test_since_is_inclusive_and_date_only_until_covers_the_whole_day(world):
    exact = run(world, since="2026-10-29T10:00:00Z", until="2026-10-29", mode="keyword")
    assert ids(exact) == ["rec-mid-0002"]                              # 10:00:00 itself is included (since inclusive)
    after = run(world, since="2026-10-29T10:00:00.001Z", until="2026-10-29", mode="keyword")
    assert after["counts"]["in_range"] == 1 and "rec-mid-0002" not in ids(after)      # only the 11:00 recording
    whole_day = run(world, since="2026-10-29", until="2026-10-29", mode="keyword")
    assert whole_day["counts"]["in_range"] == 2
    cut = run(world, since="2026-10-29", until="2026-10-29T10:00:00Z", mode="keyword")      # datetime until: inclusive
    assert cut["counts"]["in_range"] == 1 and ids(cut) == ["rec-mid-0002"]


def test_naive_values_are_utc_and_offsets_are_converted(world):
    naive = run(world, since="2026-10-29T10:00:00", until="2026-10-29T10:00:00", mode="keyword")
    utc = run(world, since="2026-10-29T10:00:00Z", until="2026-10-29T10:00:00Z", mode="keyword")
    shifted = run(world, since="2026-10-29T12:00:00+02:00", until="2026-10-29T12:00:00+02:00", mode="keyword")
    assert ids(naive) == ids(utc) == ids(shifted) == ["rec-mid-0002"]


def test_last_days_uses_the_injected_clock(world):
    two = run(world, last_days=2, mode="keyword")
    assert set(ids(two)) == {"rec-new-0001", "rec-mid-0002", "rec-nosize-0004"} and two["counts"]["in_range"] == 5
    later = run(world, last_days=2, mode="keyword", now=datetime(2026, 11, 20, tzinfo=timezone.utc))
    assert later["status"] == qe.NO_RECORDINGS and later["counts"]["in_range"] == 0
    wide = run(world, last_days=11, mode="keyword")
    assert "rec-old-0003" in ids(wide)


def test_recordings_without_start_time_are_excluded_and_counted(world):
    res = run(world, last_days=30, mode="keyword")
    assert "rec-nostart-0006" not in ids(res)
    assert res["counts"]["without_start_time"] == 1 and res["counts"]["excluded_no_start_time"] == 1
    plain = run(world, mode="keyword")                                  # no date filter: it takes part
    assert "rec-nostart-0006" in ids(plain) and plain["counts"]["excluded_no_start_time"] == 0


@pytest.mark.parametrize("kw", [
    {"since": "not-a-date"}, {"until": "2026-13-45"}, {"since": ""}, {"since": "2026-10-30", "until": "2026-10-01"},
    {"since": "2026-10-30T10:00:00Z", "until": "2026-10-30T09:00:00Z"}, {"last_days": 0}, {"last_days": -3},
    {"last_days": 2, "since": "2026-10-01"}, {"latest": 0}, {"latest": 5000}, {"top": 0}, {"per_video": 4},
])
def test_bad_dates_and_counts_fail_closed(world, kw):
    with pytest.raises(qe.QueryError):
        run(world, mode="keyword", **kw)


# ---- latest N -----------------------------------------------------------------------------------
def test_latest_n_needs_size_content_and_start_time_newest_first(world):
    res = run(world, latest=10, mode="keyword")
    c = res["counts"]
    assert ids(res) == ["rec-new-0001", "rec-mid-0002", "rec-old-0003"]          # equal coverage: newest first
    assert c["population"] == 7 and c["excluded_no_start_time"] == 1
    assert c["with_content"] == 5 and c["with_size_and_content"] == 4 and c["searched"] == 4
    two = run(world, latest=2, mode="keyword")
    assert two["counts"]["searched"] == 2 and set(ids(two)) <= {"rec-new-0001", "rec-mid-0002"}
    assert "rec-old-0003" not in ids(two)


def test_latest_combined_with_dates_filters_dates_first(world):
    res = run(world, latest=1, since="2026-10-01", until="2026-10-25", mode="keyword")
    assert ids(res) == ["rec-old-0003"] and res["counts"]["in_range"] == 1


# ---- filter before retrieval ---------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
def test_perfect_match_outside_the_range_never_appears(world, mode):
    res = run(world, last_days=2, mode=mode, top=20)
    assert "rec-old-0003" not in ids(res) and "rec-nostart-0006" not in ids(res)
    assert "rec-nosize-0004" in ids(res)            # size is only required by `latest`, not by a date filter
    assert json.dumps(res).count("perfect match") == 0


# ---- per video, ranking, top K -------------------------------------------------------------------
def test_per_video_one_vs_n_and_rank_across_videos(world):
    one = run(world, mode="keyword", top=20)
    assert len(ids(one)) == len(set(ids(one)))                         # one match per video
    assert [x["rank"] for x in one["matches"]] == list(range(1, len(one["matches"]) + 1))
    assert one["matches"][0]["recording_id"] == "rec-new-0001"         # equal coverage everywhere: newest first
    many = run(world, mode="keyword", top=20, per_video=2)
    assert len(many["matches"]) > len(one["matches"])
    assert ids(many).count("rec-new-0001") == 2
    assert {x["chunk_nos"][0] for x in many["matches"] if x["recording_id"] == "rec-new-0001"} == {0, 2}


def test_top_k_cuts_the_ranked_list(world):
    full = run(world, mode="hybrid", top=20)
    cut = run(world, mode="hybrid", top=2)
    assert len(cut["matches"]) == 2 and ids(cut) == ids(full)[:2]
    assert cut["counts"]["matches_returned"] == 2
    assert [x["score_kind"] for x in cut["matches"]] and all(x["evidence_status"] for x in cut["matches"])


def test_hybrid_ranking_is_strength_then_dense(world):
    res = run(world, mode="hybrid", top=20)
    keys = [(0 if x["evidence_status"] == "EVIDENCE_FOUND" else 1, -(x["scores"]["dense"] or 0)) for x in res["matches"]]
    assert keys == sorted(keys) and res["status"] in ("EVIDENCE_FOUND", "PARTIAL")


# ---- statuses -----------------------------------------------------------------------------------
def test_no_recordings_in_range_vs_insufficient_evidence(world):
    empty = run(world, since="2025-01-01", until="2025-01-02", mode="keyword")
    assert empty["status"] == "NO_RECORDINGS_IN_RANGE" and empty["matches"] == []
    assert empty["counts"]["population"] == 7 and empty["counts"]["in_range"] == 0
    nothing = run(world, q="quantum chromodynamics lattice gauge", last_days=2, mode="hybrid")
    assert nothing["status"] == "INSUFFICIENT_EVIDENCE" and nothing["matches"] == []
    assert nothing["counts"]["in_range"] == 5 and nothing["counts"]["searched"] == 4
    only_notext = run(world, since="2026-10-30T06:00:00Z", until="2026-10-30T06:00:00Z", mode="keyword")
    assert only_notext["status"] == "INSUFFICIENT_EVIDENCE" and only_notext["counts"]["with_content"] == 0


# ---- match content & text exposure -----------------------------------------------------------------
def test_match_fields_and_no_more_text_than_search(world):
    m, _, _ = world
    res = run(world, mode="keyword", top=20)
    x = next(y for y in res["matches"] if y["recording_id"] == "rec-mid-0002")
    assert x["short_id"] == corpus.short_id("rec-mid-0002") and x["start_time_utc"] == "2026-10-29T10:00:00Z"
    assert x["day"] == "2026-10-29" and x["duration"] == 1800 and x["meeting_key"] == "MK-0002"
    assert x["chunk_nos"] == [0] and "cited_start_ms" not in x            # no real timestamps -> not invented
    flat = {e["excerpt"] for e in rag.answer(m.conn, "model degradation", 20)["evidence"]}
    assert {y["excerpt"] for y in res["matches"]} <= flat
    assert "holiday calendar" not in json.dumps(res) and "budget review" not in json.dumps(res)


def test_cited_times_appear_only_when_chunks_have_real_timestamps(world):
    m, idx, emb = world
    tid = m.conn.execute("SELECT transcript_id FROM transcripts WHERE recording_id='rec-mid-0002'").fetchone()[0]
    m.conn.execute("UPDATE chunks SET start_ms=1000, end_ms=4000 WHERE transcript_id=?", (tid,))
    res = run(world, mode="keyword", top=20)
    x = next(y for y in res["matches"] if y["recording_id"] == "rec-mid-0002")
    assert (x["cited_start_ms"], x["cited_end_ms"]) == (1000, 4000)


# ---- links --------------------------------------------------------------------------------------
def test_lab_link_carries_cited_chunks_and_the_encoded_question(world, monkeypatch):
    monkeypatch.delenv("MEETING_LAB_URL", raising=False)
    res = run(world, q="model degradation & A/B? 100%", mode="keyword", top=20)
    assert res["matches"]
    for m in res["matches"]:
        lab = m["links"]["lab"]
        assert lab.startswith(f"http://127.0.0.1:8030/?recording={m['recording_id']}")
        assert ("&chunks=" + ",".join(str(n) for n in m["chunk_nos"])) in lab
        assert lab.endswith("&q=model%20degradation%20%26%20A%2FB%3F%20100%25")
    from meeting_rag.rag.query_engine import links_for
    bare = links_for({"rid": "rec-x", "video_path": None, "media_status": None})
    assert bare["lab"] == "http://127.0.0.1:8030/?recording=rec-x"


def test_links_gateway_local_and_lab(world, monkeypatch, tmp_path):
    m, _, _ = world
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    m.set_recording_status("rec-mid-0002", media_status=statuses.MEDIA_DOWNLOADED, video_path=str(video))
    m.set_recording_status("rec-new-0001", media_status=statuses.MEDIA_DOWNLOADED, video_path=str(tmp_path / "gone.mp4"))
    monkeypatch.setenv("MEETING_GATEWAY_URL", "https://gateway.example.com/")
    monkeypatch.setenv("OAUTH_CLIENT_SECRET", "s3cr3t-value")
    monkeypatch.delenv("MEETING_LAB_URL", raising=False)
    res = run(world, mode="keyword", top=20)
    by = {x["recording_id"]: x["links"] for x in res["matches"]}
    assert by["rec-mid-0002"]["video"] == "https://gateway.example.com/v1/recordings/rec-mid-0002/video"
    mid = next(x for x in res["matches"] if x["recording_id"] == "rec-mid-0002")
    nos = ",".join(str(n) for n in mid["chunk_nos"])
    assert by["rec-mid-0002"]["lab"] == f"http://127.0.0.1:8030/?recording=rec-mid-0002&chunks={nos}&q=model%20degradation"
    assert by["rec-mid-0002"]["local_video"] == video.resolve().as_uri()
    assert by["rec-new-0001"]["local_video"] is None and by["rec-old-0003"]["local_video"] is None
    assert "s3cr3t" not in json.dumps(res) and "token" not in by["rec-mid-0002"]["video"].lower()
    monkeypatch.setenv("MEETING_LAB_URL", "http://lab.local:9000/")
    again = run(world, mode="keyword", top=20)
    assert again["matches"][0]["links"]["lab"].startswith("http://lab.local:9000/?recording=")
    monkeypatch.delenv("MEETING_GATEWAY_URL")
    assert run(world, mode="keyword")["matches"][0]["links"]["video"] is None


# ---- CLI ----------------------------------------------------------------------------------------
@pytest.fixture
def run_cli(world, monkeypatch, tmp_path, capsys):
    m, idx, emb = world
    monkeypatch.setattr(cli, "Manifest", lambda: m)
    monkeypatch.setattr(cli, "_dense", lambda key: (emb, idx))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "private_dir_problem", lambda *a, **k: None)

    def go(*argv):
        code = cli.main(list(argv))
        cap = capsys.readouterr()
        return code, cap.out, cap.err
    return go


def test_cli_query_json_and_filters(run_cli):
    code, out, _ = run_cli("query", "--question", "model degradation", "--mode", "keyword", "--since", "2026-10-01",
                           "--until", "2026-10-25")
    body = json.loads(out)
    assert code == 0 and ids(body) == ["rec-old-0003"] and body["counts"]["in_range"] == 1
    assert body["filters"]["since"] == "2026-10-01" and "UTC" in body["filters"]["time_rule"]
    code, out, _ = run_cli("query", "--question", "model degradation", "--latest", "2", "--top", "1", "--per-video", "1")
    assert code == 0 and json.loads(out)["counts"]["matches_returned"] == 1


def test_cli_bad_dates_exit_2_with_a_clear_message(run_cli):
    code, out, err = run_cli("query", "--question", "x y", "--mode", "keyword", "--since", "2026-10-30", "--until", "2026-10-01")
    assert code == 2 and out == "" and "since is after until" in err
    code, _, err = run_cli("query", "--question", "x y", "--mode", "keyword", "--last-days", "2", "--since", "2026-10-01")
    assert code == 2 and "not both" in err


def test_cli_table_has_no_transcript_text(run_cli):
    code, out, _ = run_cli("query", "--question", "model degradation", "--mode", "keyword", "--format", "table",
                           "--since", "2026-10-29", "--until", "2026-10-30")
    assert code == 0 and "status:" in out and "recording=" in out and "observed in production" not in out


def test_cli_out_writes_full_json_and_keeps_text_off_screen(run_cli, tmp_path):
    target = tmp_path / "sub" / "q.json"
    code, out, _ = run_cli("query", "--question", "model degradation", "--mode", "keyword", "--out", str(target))
    written = json.loads(target.read_text(encoding="utf-8"))
    assert code == 0 and written["matches"] and "matches" not in json.loads(out) and json.loads(out)["out"] == str(target)
    assert "excerpt" not in out


def test_cli_stale_index_has_the_same_fix_as_search(run_cli, world):
    m, idx, emb = world
    add(m, "rec-late-0009", ms(2026, 10, 30, 9), 10, ["a new recording without vectors"])
    from meeting_rag.rag import indexing
    assert not indexing.index_health(m, idx)["ok"]
    with pytest.raises(SystemExit) as exc:
        run_cli("query", "--question", "model degradation")
    assert "embed --model minilm" in str(exc.value)


# ---- API ----------------------------------------------------------------------------------------
def client(world, **kw):
    m, idx, emb = world
    return TestClient(api.create_app(m, embedder=emb, index=idx, **kw), raise_server_exceptions=False)


def test_api_query_matches_the_engine(world):
    c = client(world)
    body = {"question": "model degradation", "since": "2026-10-29", "until": "2026-10-30", "top": 5}
    r = c.post("/query", json=body)
    direct = run(world, mode="hybrid", since="2026-10-29", until="2026-10-30", top=5)
    assert r.status_code == 200
    got = r.json()
    assert got["fallback"] is False and ids(got) == ids(direct) and got["counts"] == direct["counts"]
    assert got["status"] == direct["status"] and set(got) == set(direct) | {"fallback"}


def test_api_query_validation_and_fail_closed(world):
    c = client(world)
    assert c.post("/query", json={"question": "x y", "since": "2026-10-30", "until": "2026-10-01"}).status_code == 422
    assert c.post("/query", json={"question": "x y", "since": "garbage"}).status_code == 422
    assert c.post("/query", json={"question": "x y", "last_days": 0}).status_code == 422
    assert c.post("/query", json={"question": "x y", "last_days": 2, "until": "2026-10-30"}).status_code == 422
    assert c.post("/query", json={"question": "x y", "bogus": 1}).status_code == 422
    assert c.post("/query", json={"question": "x y", "top": "10"}).status_code == 422
    big = c.post("/query", content=b"{" + b" " * 5000 + b"}", headers={"content-type": "application/json"})
    assert big.status_code == 413


def test_api_query_auth_unchanged(world):
    c = client(world, api_key="test-key")
    body = {"question": "model degradation"}
    assert c.post("/query", json=body).status_code == 401
    assert c.post("/query", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.post("/query", json=body, headers={"Authorization": "Bearer test-key"}).status_code == 200
    assert c.get("/health").status_code == 200


def test_api_query_keyword_fallback_without_an_index(world):
    m, _, _ = world
    c = TestClient(api.create_app(m), raise_server_exceptions=False)
    r = c.post("/query", json={"question": "model degradation", "last_days": 400})
    assert r.status_code == 200 and r.json()["fallback"] is True


# ---- citations stay small even when every chunk is a candidate -------------------------------------
def test_long_recording_cites_only_the_supporting_chunks(world):
    m, idx, emb = world
    texts = [f"filler segment {i} about scheduling and lunch plans" for i in range(40)]
    texts[17] = "model degradation was discussed here in detail"
    add(m, "rec-long-0010", ms(2026, 10, 30, 10), 900, texts)
    embed_all(m, idx, emb)
    before = run(world, mode="keyword", since="2026-10-30T10:00:00Z", until="2026-10-30T10:00:00Z")
    res = run(world, mode="hybrid", since="2026-10-30T10:00:00Z", until="2026-10-30T10:00:00Z")
    assert ids(res) == ["rec-long-0010"] and res["status"] in ("EVIDENCE_FOUND", "PARTIAL")
    cited = res["matches"][0]["chunk_nos"]
    assert 17 in cited and 1 <= len(cited) <= qe.MAX_CITED_CHUNKS
    assert ids(before) == ["rec-long-0010"] and 17 in before["matches"][0]["chunk_nos"]


def test_cite_chunks_caps_a_giant_passage_around_the_best_chunk(world):
    m, _, _ = world
    texts = [f"filler segment {i} about scheduling" for i in range(40)]
    texts[30] = "model degradation was discussed here"
    add(m, "rec-giant-0011", ms(2026, 10, 30, 11), 1, texts)
    rows = m.conn.execute("SELECT chunk_id, chunk_no FROM chunks WHERE recording_id='rec-giant-0011' ORDER BY chunk_no").fetchall()
    p = {"chunk_ids": [r[0] for r in rows], "chunk_nos": [r[1] for r in rows], "excerpt": "model degradation was discussed"}
    cited = qe.cite_chunks(m.conn, p, "model degradation")
    assert cited == [29, 30, 31]
    short = {**p, "chunk_ids": p["chunk_ids"][:2], "chunk_nos": [0, 1]}
    assert qe.cite_chunks(m.conn, short, "model degradation") == [0, 1]
