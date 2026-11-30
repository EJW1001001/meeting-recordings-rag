"""turns-v1 (contextual passages from whole turns) - synthetic text only."""
from types import SimpleNamespace

from meeting_rag.core import fingerprint
from meeting_rag.rag import chunking, indexing

LINES = [
    "We reviewed the delivery plan for the new billing module and agreed the schedule is realistic for this quarter.",
    "Yes.",
    "The testing team still needs two more weeks to finish the regression suite before the release can go ahead.",
    "Yes.",
    "Yes.",
    "",
    "Ok, thanks.",
    "Marketing will prepare the announcement once the release date is confirmed by the engineering managers today.",
    "Marketing will prepare the announcement once the release date is confirmed by the engineering managers today.",
    "Finance asked for a final budget summary covering licences, cloud costs and contractor hours for the project.",
    "Next review meeting is on Friday morning with the full steering group and all the team leads attending.",
    "Everyone agreed to send their updates by Thursday evening so the summary can be prepared on time for it.",
]
TEXT = "\n".join(LINES)
# chunk ids of build_chunks_by_tokens("T1","R1",text=TEXT,target_tokens=40), computed before the turns work
GOLDEN_TOK_V1 = "4d1f48d54c80ed2dbe8dbcfab7c50612377a73891f4b42ae7a2b06ad69f3034f"


def build(**kw):
    kw.setdefault("target_tokens", 40)
    kw.setdefault("min_turn_tokens", 5)
    return chunking.build_chunks_by_turns("T1", "R1", text=TEXT, **kw)


def test_deterministic():
    assert build() == build()
    assert [c["chunk_id"] for c in build()] == [c["chunk_id"] for c in build()]


def test_keys_and_none_times():
    for c in build():
        assert {"chunk_id", "transcript_id", "recording_id", "chunk_no", "body", "content_sha256",
                "start_ms", "end_ms", "turn_ids"} <= set(c)
        assert c["start_ms"] is None and c["end_ms"] is None
        assert c["content_sha256"] == fingerprint.sha256_text(c["body"])


def test_no_chunk_over_cap():
    for cap in (25, 40, 60):
        for c in build(target_tokens=cap, max_tokens=cap):
            assert len(c["body"].split()) <= cap
    long_turn = " ".join(["Sentence number %d has several words in it." % i for i in range(30)])
    for c in chunking.build_chunks_by_turns("T", "R", text=long_turn + "\nShort line here ok.", target_tokens=30, max_tokens=30):
        assert len(c["body"].split()) <= 30


def test_short_turns_merged_and_no_empty_or_duplicates():
    for c in build():
        lines = c["body"].split("\n")
        assert all(ln.strip() for ln in lines)
        assert all(a != b for a, b in zip(lines, lines[1:]))
        assert not any(ln in ("Yes.", "Ok, thanks.") for ln in lines)     # fragments never stand alone
    all_lines = [ln for c in build(overlap_turns=0) for ln in c["body"].split("\n")]
    assert sum("Marketing will prepare" in ln for ln in all_lines) == 1


def test_overlap_repeats_whole_turns_only():
    chunks = build(overlap_turns=1, target_tokens=70)
    assert len(chunks) >= 2
    for prev, nxt in zip(chunks, chunks[1:]):
        last_turn = prev["body"].split("\n")[-1]
        assert nxt["body"].split("\n")[0] == last_turn        # a whole turn, never a fragment
        assert set(prev["turn_ids"]) & set(nxt["turn_ids"])
    assert build(overlap_turns=0, target_tokens=70) != chunks
    no_overlap = build(overlap_turns=0, target_tokens=70)
    for prev, nxt in zip(no_overlap, no_overlap[1:]):
        assert not set(prev["turn_ids"]) & set(nxt["turn_ids"])


def test_turn_ids_map_back_to_source():
    source = TEXT.split("\n")
    for c in build():
        for tid in c["turn_ids"]:
            piece = source[tid].strip()
            assert piece and piece in c["body"] or len(piece.split()) < 5   # merged short turns appear inside a longer one
        assert c["turn_ids"] == sorted(set(c["turn_ids"]))
    covered = {t for c in build() for t in c["turn_ids"]}
    assert covered == {i for i, ln in enumerate(source) if ln.strip() and i not in (4, 8)}  # 4, 8 = consecutive duplicates


def test_segments_keep_speaker_and_times():
    segs = [{"text": "Hello team, shall we start with the status of the migration work today?", "speaker": "Ana",
             "start_ms": 0, "end_ms": 4000},
            {"text": "Yes, that is completed.", "speaker": "Luis", "start_ms": 4000, "end_ms": 6000},
            {"text": "Great, then we move on to the next topic on the agenda for this call.", "speaker": "Ana",
             "start_ms": 6000, "end_ms": 9000}]
    chunks = chunking.build_chunks_by_turns("T", "R", segments=segs, target_tokens=200, min_turn_tokens=8)
    assert len(chunks) == 1
    c = chunks[0]
    assert c["body"].split("\n")[0].startswith("Ana: Hello team")
    assert "Luis: Yes, that is completed." in c["body"]       # short turn merged into the previous one
    assert c["turn_ids"] == [0, 1, 2] and (c["start_ms"], c["end_ms"]) == (0, 9000)


def test_single_block_falls_back_to_sentences():
    text = "First sentence is here and long enough. Second sentence follows right after it. Third one ends it all now."
    chunks = chunking.build_chunks_by_turns("T", "R", text=text, target_tokens=12, min_turn_tokens=3)
    assert len(chunks) >= 2 and all(len(c["body"].split()) <= 12 for c in chunks)


def test_default_tok_v1_unchanged():
    chunks = chunking.build_chunks_by_tokens("T1", "R1", text=TEXT, target_tokens=40)
    assert chunking.CHUNKER_VERSION_TOKENS == "tok-v1"
    assert all("turn_ids" not in c for c in chunks)
    digest = fingerprint.sha256_text("|".join(c["chunk_id"] for c in chunks))
    assert digest == GOLDEN_TOK_V1


def test_config_fingerprint_differs_by_strategy_and_default_is_stable():
    emb = SimpleNamespace(name="minilm", dim=384)
    tok = indexing.config_fingerprint(emb, 200, 0.15)
    assert tok == fingerprint.key("minilm", 384, "tok-v1", 200, 0.15)         # historical value: no forced re-embed
    assert tok == indexing.config_fingerprint(emb, 200, 0.15, "tokens")
    turns = indexing.config_fingerprint(emb, 200, 0.15, "turns")
    assert turns != tok and turns == indexing.config_fingerprint(emb, 200, 0.15, "turns")
    assert turns != indexing.config_fingerprint(emb, 200, 0.15, "turns", overlap_turns=2)
