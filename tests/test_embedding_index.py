"""Offline tests for R1/R2: local vector index, token-aware chunking, build_index. A deterministic FakeEmbedder
(hash bag-of-words, whitespace tokens) keeps everything light; one real-model test is skipped when unavailable."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeting_rag.rag import chunking, embedding  # noqa: E402
from meeting_rag.rag.indexing import IndexVerificationError, build_index  # noqa: E402
from meeting_rag.storage.manifest import Manifest  # noqa: E402
from meeting_rag.ingestion.pipeline import index_transcript  # noqa: E402
from meeting_rag.rag.vector_index import LocalVectorIndex  # noqa: E402

DIM = 32


class FakeEmbedder:
    """Hash-based bag of words, L2-normalized; counts calls so tests can prove nothing was re-embedded."""

    def __init__(self, name="fake", max_tokens=40, dim=DIM):
        self.name, self.dim, self.max_tokens = name, dim, max_tokens
        self.embed_calls = 0
        self.texts_embedded = 0

    def count_tokens(self, text):
        return len(text.split())

    def embed(self, texts, is_query=False):
        self.embed_calls += 1
        self.texts_embedded += len(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def unit(*values):
    v = np.array(values, dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def index():
    ix = LocalVectorIndex(":memory:")
    yield ix
    ix.close()


@pytest.fixture
def manifest():
    m = Manifest(":memory:")
    m.upsert_snapshot("s", 1, "h", "test")
    yield m
    m.close()


def add_recording(m, rid):
    m.upsert_recording(rid, "ORG", "s", 0, {})


def sentences(prefix, n, words=8):
    return " ".join(f"{prefix} number {i} " + " ".join(f"{prefix}{i}w{j}" for j in range(words - 3)) + "." for i in range(n))


# ---- vector index ------------------------------------------------------------------------------
def test_upsert_query_delete_count(index):
    index.upsert(["a", "b", "c"], np.stack([unit(1, 0, 0), unit(1, 1, 0), unit(0, 0, 1)]),
                 [{"recording_id": "R1"}, {"recording_id": "R1"}, {"recording_id": "R2"}])
    assert index.count() == 3
    hits = index.query(unit(1, 0, 0), top_k=2)
    assert [h.id for h in hits] == ["a", "b"]
    assert hits[0].score == pytest.approx(1.0) and hits[0].score > hits[1].score
    assert hits[0].metadata == {"recording_id": "R1"}
    assert index.delete(["a", "missing"]) == 1
    assert index.count() == 2 and "a" not in [h.id for h in index.query(unit(1, 0, 0), 5)]


def test_persists_to_file_and_reopens(tmp_path):
    path = tmp_path / "sub" / "vectors.sqlite"
    first = LocalVectorIndex(path)
    first.upsert(["a"], unit(1, 2, 3).reshape(1, 3), [{"recording_id": "R1"}])
    first.set_meta("config_fingerprint", {"k": [1, 2]})
    first.close()
    second = LocalVectorIndex(path)
    assert second.count() == 1 and second.get_meta("config_fingerprint") == {"k": [1, 2]}
    assert second.query(unit(1, 2, 3), 1)[0].id == "a"
    assert second.get_meta("absent") is None
    with pytest.raises(ValueError):
        second.upsert(["b"], unit(1, 2).reshape(1, 2), [{}])          # dimension is persisted too
    second.close()


def test_upsert_is_idempotent_and_overwrites(index):
    index.upsert(["a"], unit(1, 0).reshape(1, 2), [{"recording_id": "R1"}])
    index.upsert(["a"], unit(1, 0).reshape(1, 2), [{"recording_id": "R1"}])
    assert index.count() == 1
    index.upsert(["a"], unit(0, 1).reshape(1, 2), [{"recording_id": "R2"}])
    hit = index.query(unit(0, 1), 1)[0]
    assert index.count() == 1 and hit.score == pytest.approx(1.0) and hit.metadata["recording_id"] == "R2"


def test_dimension_mismatch_rejected_before_any_write(index):
    index.upsert(["a"], unit(1, 0, 0).reshape(1, 3), [{}])
    with pytest.raises(ValueError):                                    # CT-14
        index.upsert(["b", "c"], np.ones((2, 4), dtype=np.float32), [{}, {}])
    with pytest.raises(ValueError):
        index.query(unit(1, 0), 1)
    assert index.count() == 1 and index.ids() == ["a"]


def test_rejects_nan_and_length_mismatch(index):
    with pytest.raises(ValueError):
        index.upsert(["a"], np.array([[np.nan, 1.0]], dtype=np.float32), [{}])
    with pytest.raises(ValueError):
        index.upsert(["a", "b"], unit(1, 0).reshape(1, 2), [{}, {}])
    assert index.count() == 0


def test_allow_filter_is_applied_before_ranking(index):
    best = unit(1, 0, 0)
    index.upsert(["secret", "p1", "p2"], np.stack([best, unit(1, 1, 0), unit(0, 1, 1)]),
                 [{"recording_id": "R-SECRET"}, {"recording_id": "R1"}, {"recording_id": "R1"}])
    hits = index.query(best, top_k=2, allow={"recording_id": ["R1"]})
    assert [h.id for h in hits] == ["p1", "p2"]                        # top_k filled from allowed rows only
    assert index.query(best, 5, allow={"recording_id": []}) == []
    assert index.query(best, 5, allow={"recording_id": ["R-NONE"]}) == []
    assert index.query(best, 1)[0].id == "secret"


def test_ties_are_deterministic_by_id(index):
    ids = ["z", "b", "m", "a"]
    index.upsert(ids, np.stack([unit(1, 0)] * 4), [{}] * 4)
    assert [h.id for h in index.query(unit(1, 0), 4)] == ["a", "b", "m", "z"]
    assert [h.id for h in index.query(unit(1, 0), 2)] == ["a", "b"]


def test_failed_batch_leaves_nothing_half_written(index):
    index.upsert(["keep"], unit(1, 0).reshape(1, 2), [{"recording_id": "R1"}])
    with pytest.raises(TypeError):
        index.upsert(["x", "y"], np.stack([unit(1, 0), unit(0, 1)]), [{"recording_id": "R1"}, {"bad": object()}])
    assert index.ids() == ["keep"]
    assert [h.id for h in index.query(unit(1, 0), 5)] == ["keep"]       # cache also consistent
    index.upsert(["ok"], unit(0, 1).reshape(1, 2), [{}])                # connection still usable
    assert index.count() == 2


def test_cache_is_invalidated_by_writes(index):
    index.upsert(["a"], unit(1, 0).reshape(1, 2), [{}])
    assert [h.id for h in index.query(unit(1, 0), 5)] == ["a"]
    index.upsert(["b"], unit(1, 0.1).reshape(1, 2), [{}])
    assert {h.id for h in index.query(unit(1, 0), 5)} == {"a", "b"}
    index.delete(["a"])
    assert [h.id for h in index.query(unit(1, 0), 5)] == ["b"]


def test_empty_index_can_change_dimension(index):
    index.upsert(["a"], unit(1, 0).reshape(1, 2), [{}])
    index.delete(["a"])
    index.upsert(["b"], unit(1, 0, 0).reshape(1, 3), [{}])
    assert index.count() == 1


# ---- chunking by tokens ------------------------------------------------------------------------
def tok(text):
    return len(text.split())


def test_text_chunks_keep_whole_sentences_and_overlap():
    text = sentences("s", 30)                                           # 30 sentences of 8 tokens
    chunks = chunking.build_chunks_by_tokens("T", "R", text=text, count_tokens=tok, target_tokens=40,
                                             overlap_ratio=0.15, max_tokens=40)
    assert len(chunks) > 3
    all_sentences = [s.strip() + "." for s in text.split(".") if s.strip()]
    for ch in chunks:
        assert ch["body"].endswith(".") and tok(ch["body"]) <= 40
        for part in [s.strip() + "." for s in ch["body"].split(".") if s.strip()]:
            assert part in all_sentences                                # only whole sentences, never cut
    assert " ".join(c["body"] for c in chunks).count("s number 0 ") == 1
    covered = {s for ch in chunks for s in all_sentences if s in ch["body"]}
    assert covered == set(all_sentences)                                # nothing lost
    for prev, nxt in zip(chunks, chunks[1:]):                           # carried tail is whole sentences, ~15%
        shared = [s for s in all_sentences if s in prev["body"] and s in nxt["body"]]
        assert len(shared) <= 1                                         # 15% of 40 tokens = 6 < one 8-token sentence
    big = chunking.build_chunks_by_tokens("T", "R", text=sentences("q", 40, words=4), count_tokens=tok,
                                          target_tokens=40, overlap_ratio=0.25, max_tokens=40)
    pairs = [(a["body"], b["body"]) for a, b in zip(big, big[1:])]
    overlaps = [sum(1 for s in a.split(".") if s.strip() and s.strip() in b) for a, b in pairs]
    assert all(2 <= o <= 3 for o in overlaps[:-1])                      # 25% of 40 tokens = 10 -> 2 sentences of 4


def test_no_overlap_when_ratio_zero():
    chunks = chunking.build_chunks_by_tokens("T", "R", text=sentences("s", 12), count_tokens=tok, target_tokens=20,
                                             overlap_ratio=0, max_tokens=20)
    assert " ".join(c["body"] for c in chunks) == sentences("s", 12)


def test_segments_keep_real_times_and_whole_segments():
    segs = [{"start_ms": i * 1000, "end_ms": i * 1000 + 900, "text": f"segment {i} " + "w " * 6} for i in range(20)]
    chunks = chunking.build_chunks_by_tokens("T", "R", segments=segs, count_tokens=tok, target_tokens=30,
                                             max_tokens=30)
    seg_text = {s["text"].strip(): s for s in segs}
    for ch in chunks:
        first = ch["body"].split(" segment ")[0]
        inside = [s for t, s in seg_text.items() if t in ch["body"]]
        assert ch["start_ms"] == inside[0]["start_ms"] and ch["end_ms"] == inside[-1]["end_ms"]
        assert first.startswith("segment ")
        assert " ".join(s["text"].strip() for s in inside) == ch["body"]   # whole segments, in order
    assert chunks[0]["start_ms"] == 0 and chunks[-1]["end_ms"] == 19900


def test_plain_text_never_gets_times():
    chunks = chunking.build_chunks_by_tokens("T", "R", text=sentences("s", 10), count_tokens=tok, target_tokens=20,
                                             max_tokens=20)
    assert chunks and all(c["start_ms"] is None and c["end_ms"] is None for c in chunks)


def test_oversize_unit_split_only_on_word_boundaries_and_under_limit():
    words = [f"word{i}" for i in range(100)]
    chunks = chunking.build_chunks_by_tokens("T", "R", text="Short one. " + " ".join(words) + ". Short two.",
                                             count_tokens=tok, target_tokens=30, max_tokens=30)
    assert all(tok(c["body"]) <= 30 for c in chunks)
    seen = [w.rstrip(".") for c in chunks for w in c["body"].split()]
    assert all(w in seen for w in words)                                # every word intact (no mid-word cut)
    assert {w for w in seen if w.startswith("word")} == set(words)


def test_oversize_segment_pieces_keep_its_times():
    segs = [{"start_ms": 5, "end_ms": 99, "text": " ".join(f"w{i}" for i in range(50))}]
    chunks = chunking.build_chunks_by_tokens("T", "R", segments=segs, count_tokens=tok, target_tokens=20,
                                             max_tokens=20)
    assert len(chunks) >= 3 and all(c["start_ms"] == 5 and c["end_ms"] == 99 for c in chunks)
    assert all(tok(c["body"]) <= 20 for c in chunks)


def test_single_giant_word_is_cut_to_respect_the_limit():
    count = lambda t: -(-len(t) // 4) if t.strip() else 0   # noqa: E731 - 4 chars per token, no whitespace tokens
    chunks = chunking.build_chunks_by_tokens("T", "R", text="x" * 100, count_tokens=count, target_tokens=5,
                                             max_tokens=5)
    assert all(count(c["body"]) <= 5 for c in chunks) and "".join(c["body"] for c in chunks).count("x") >= 100


def test_chunks_are_deterministic_and_shaped_like_build_chunks():
    kwargs = dict(text=sentences("s", 25), count_tokens=tok, target_tokens=30, max_tokens=30)
    a = chunking.build_chunks_by_tokens("T", "R", **kwargs)
    b = chunking.build_chunks_by_tokens("T", "R", **kwargs)
    assert a == b
    reference = chunking.build_chunks("T", "R", text="one two three")[0]
    assert set(a[0]) == set(reference)
    assert [c["chunk_no"] for c in a] == list(range(len(a)))
    assert len({c["chunk_id"] for c in a}) == len(a)
    assert chunking.CHUNKER_VERSION_TOKENS == "tok-v1"


def test_abbreviations_and_decimals_do_not_split_sentences():
    chunks = chunking.build_chunks_by_tokens("T", "R", text="Dr. Smith pays 3.5 percent. Next one starts here.",
                                             count_tokens=tok, target_tokens=6, overlap_ratio=0, max_tokens=6)
    assert [c["body"] for c in chunks] == ["Dr. Smith pays 3.5 percent.", "Next one starts here."]


def test_newlines_split_units_and_bad_args_rejected():
    chunks = chunking.build_chunks_by_tokens("T", "R", text="first line no stop\nsecond line no stop",
                                             count_tokens=tok, target_tokens=4, overlap_ratio=0, max_tokens=4)
    assert [c["body"] for c in chunks] == ["first line no stop", "second line no stop"]
    with pytest.raises(ValueError):
        chunking.build_chunks_by_tokens("T", "R", text="a", count_tokens=tok, target_tokens=0)
    assert chunking.build_chunks_by_tokens("T", "R", text="", count_tokens=tok) == []


# ---- build_index -------------------------------------------------------------------------------
def ingest_text(m, rid, text, segments=None):
    add_recording(m, rid)
    return index_transcript(m, rid, "PLATFORM_NATIVE" if not segments else "LOCAL_ASR", text, segments=segments)


def test_build_index_counts_match_and_fts_is_consistent(manifest, index):
    ingest_text(manifest, "R1", sentences("alpha", 20))
    ingest_text(manifest, "R2", sentences("beta", 15))
    emb = FakeEmbedder()
    report = build_index(manifest, emb, index, target_tokens=30)
    n = manifest.counts()["chunks"]
    assert report["chunks"] == n == index.count() == report["embedded"] == report["index_count"] > 2
    assert report["verified"] and not report["skipped_unchanged"] and report["transcripts"] == 2
    assert manifest.counts()["chunk_fts"] == n and manifest.integrity_problems() == []
    assert all(len(c["body"].split()) <= emb.max_tokens
               for c in manifest.conn.execute("SELECT body FROM chunks"))
    assert {h.metadata["recording_id"] for h in index.query(emb.embed(["alpha"])[0], 100)} == {"R1", "R2"}


def test_second_run_embeds_nothing(manifest, index):
    ingest_text(manifest, "R1", sentences("alpha", 20))
    emb = FakeEmbedder()
    build_index(manifest, emb, index)
    calls = emb.embed_calls
    again = build_index(manifest, emb, index)
    assert emb.embed_calls == calls and again["skipped_unchanged"] and again["embedded"] == 0
    assert again["chunks_written"] == 0 and again["verified"]


def test_changed_transcript_embeds_only_new_chunks_and_removes_stale(manifest, index):
    ingest_text(manifest, "R1", sentences("alpha", 20))
    ingest_text(manifest, "R2", sentences("beta", 20))
    emb = FakeEmbedder()
    build_index(manifest, emb, index, target_tokens=30)
    r2_before = {h.id for h in index.query(emb.embed(["beta"])[0], 1000, allow={"recording_id": ["R2"]})}
    r1_before = {h.id for h in index.query(emb.embed(["alpha"])[0], 1000, allow={"recording_id": ["R1"]})}
    ingest_text(manifest, "R1", sentences("gamma", 20))                  # R1 replaced: old transcript retired
    emb.texts_embedded = 0
    report = build_index(manifest, emb, index, target_tokens=30)
    r1_after = {h.id for h in index.query(emb.embed(["gamma"])[0], 1000, allow={"recording_id": ["R1"]})}
    assert emb.texts_embedded - 1 == report["embedded"] == len(r1_after)  # -1: the probe query above
    assert report["deleted"] == len(r1_before) and not (r1_before & r1_after)
    assert {h.id for h in index.query(emb.embed(["beta"])[0], 1000, allow={"recording_id": ["R2"]})} == r2_before
    assert index.count() == manifest.counts()["chunks"] and manifest.integrity_problems() == []


def test_config_changed_rebuilds_everything(manifest, index):
    ingest_text(manifest, "R1", sentences("alpha", 30))
    emb = FakeEmbedder()
    first = build_index(manifest, emb, index, target_tokens=30)
    old_ids = set(index.ids())
    smaller = build_index(manifest, emb, index, target_tokens=16)
    assert smaller["config_changed"] and smaller["embedded"] == smaller["chunks"] > first["chunks"]
    assert not (old_ids & set(index.ids())) and index.count() == manifest.counts()["chunks"]
    other = build_index(manifest, FakeEmbedder(name="fake-2"), index, target_tokens=16)
    assert other["config_changed"] and other["embedded"] == other["chunks"]
    wider = build_index(manifest, FakeEmbedder(name="fake-2", dim=48), index, target_tokens=16)
    assert wider["config_changed"] and index.query(FakeEmbedder(dim=48).embed(["alpha"])[0], 1)
    assert manifest.integrity_problems() == []


def test_changed_overlap_is_config_changed(manifest, index):
    ingest_text(manifest, "R1", sentences("alpha", 30))
    emb = FakeEmbedder()
    build_index(manifest, emb, index, target_tokens=30, overlap_ratio=0.15)
    assert build_index(manifest, emb, index, target_tokens=30, overlap_ratio=0.3)["config_changed"]


def test_crash_midway_resumes_without_duplicates(manifest, index):
    ingest_text(manifest, "R1", sentences("alpha", 40))

    class Flaky(FakeEmbedder):
        fail = False

        def embed(self, texts, is_query=False):
            if self.fail and self.embed_calls == 1:
                raise RuntimeError("boom")
            return super().embed(texts, is_query)

    emb = Flaky()
    emb.fail = True
    with pytest.raises(RuntimeError):
        build_index(manifest, emb, index, target_tokens=30, batch_size=2)
    assert 0 < index.count() < manifest.counts()["chunks"]
    emb.fail = False
    report = build_index(manifest, emb, index, target_tokens=30, batch_size=2)
    assert index.count() == manifest.counts()["chunks"] == report["index_count"] and report["verified"]


def test_asr_segments_give_timed_chunks_and_text_gives_none(manifest, index):
    segs = [{"start_ms": i * 1000, "end_ms": i * 1000 + 900, "text": f"segment {i} spoken words here now"}
            for i in range(30)]
    ingest_text(manifest, "R1", " ".join(s["text"] for s in segs), segments=segs)
    ingest_text(manifest, "R2", sentences("beta", 10))
    build_index(manifest, FakeEmbedder(), index, target_tokens=30)
    rows = {r["recording_id"]: [] for r in manifest.conn.execute("SELECT recording_id FROM chunks")}
    for r in manifest.conn.execute("SELECT recording_id, start_ms, end_ms FROM chunks"):
        rows[r["recording_id"]].append((r["start_ms"], r["end_ms"]))
    assert all(s is not None and e is not None and s < e for s, e in rows["R1"])
    assert all(s is None and e is None for s, e in rows["R2"])


def test_verification_catches_oversize_chunks_and_bad_vectors(manifest, index, monkeypatch):
    ingest_text(manifest, "R1", sentences("alpha", 10))
    real = chunking.build_chunks_by_tokens

    def too_big(tid, rid, **kwargs):                                     # a chunker bug the check must catch
        return real(tid, rid, **{**kwargs, "target_tokens": 60, "max_tokens": 60})

    monkeypatch.setattr(chunking, "build_chunks_by_tokens", too_big)
    with pytest.raises(IndexVerificationError):
        build_index(manifest, FakeEmbedder(), index, target_tokens=30)
    monkeypatch.undo()

    class Broken(FakeEmbedder):
        def embed(self, texts, is_query=False):
            out = super().embed(texts, is_query)
            out[0, 0] = np.nan
            return out

    fresh = LocalVectorIndex(":memory:")
    with pytest.raises(embedding.EmbeddingError):
        build_index(manifest, Broken(), fresh, target_tokens=30)
    assert fresh.count() == 0


def test_self_search_failure_is_reported(manifest, index):
    ingest_text(manifest, "R1", sentences("alpha", 10))

    class Scrambled(LocalVectorIndex):
        def query(self, vector, top_k, allow=None):
            return super().query(-vector, top_k, allow)

    bad = Scrambled(":memory:")
    with pytest.raises(IndexVerificationError):
        build_index(manifest, FakeEmbedder(), bad, target_tokens=30)


# ---- embedding helpers (no model) --------------------------------------------------------------
def test_get_embedder_registry_and_unknown_key():
    assert embedding.get_embedder("minilm").name == "sentence-transformers/all-MiniLM-L6-v2"
    assert embedding.get_embedder("bge-m3").name == "BAAI/bge-m3"
    qwen = embedding.get_embedder("qwen3-0.6b")
    assert qwen.name == "Qwen/Qwen3-Embedding-0.6B" and qwen.query_prompt_name == "query"
    with pytest.raises(ValueError):
        embedding.get_embedder("nope")
    with pytest.raises(ValueError):
        embedding.SentenceTransformerEmbedder("x", device="tpu")


def test_check_vectors_fails_fast():
    good = np.eye(3, dtype=np.float32)
    assert embedding.check_vectors(good, 3, 3).dtype == np.float32
    assert embedding.check_vectors(np.zeros((0, 3)), 0, 3).shape == (0, 3)
    for bad in (good[:2], np.where(good == 1, np.nan, good), np.where(good == 1, np.inf, good), good * 2):
        with pytest.raises(embedding.EmbeddingError):
            embedding.check_vectors(bad, 3, 3)


# ---- real model --------------------------------------------------------------------------------
@pytest.mark.real_model
def test_minilm_real_model():
    pytest.importorskip("sentence_transformers")
    emb = embedding.get_embedder("minilm", device="cpu")
    try:
        dim = emb.dim
    except Exception as exc:                                             # offline / model not downloadable
        pytest.skip(f"model unavailable: {type(exc).__name__}")
    assert dim == 384 and emb.max_tokens == 256
    assert emb.embed([]).shape == (0, 384)
    vecs = emb.embed(["How do I reset my password?", "Steps to change a forgotten login password",
                      "The cat sat on the warm windowsill."])
    assert vecs.dtype == np.float32 and vecs.shape == (3, 384)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-3)
    assert vecs[0] @ vecs[1] > vecs[0] @ vecs[2]
    assert emb.count_tokens("hello world") >= 2
