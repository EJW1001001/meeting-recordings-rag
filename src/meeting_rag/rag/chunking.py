"""Deterministic overlapping word windows with lineage (pilot specification sections 5-6).

Time ranges come ONLY from real segment timestamps (ASR). Native text without timestamps
gets start_ms/end_ms = None; positions are never turned into estimated times.
"""
import re

from ..core import fingerprint

CHUNKER_VERSION = "words-v1"


def build_chunks(transcript_id, recording_id, text=None, segments=None, words_per=350, overlap=60):
    """segments: [{"start_ms", "end_ms", "text"}] (ASR) → time-bounded chunks; else plain text."""
    if not 0 <= overlap < words_per:
        raise ValueError("Invalid chunk size/overlap")
    words, word_seg = [], []
    if segments:
        for i, seg in enumerate(segments):
            seg_words = seg["text"].split()
            words += seg_words
            word_seg += [i] * len(seg_words)
    else:
        words = (text or "").split()
    output = []
    step = words_per - overlap
    for index, start in enumerate(range(0, len(words), step)):
        end = min(start + words_per, len(words))
        body = " ".join(words[start:end])
        content_sha = fingerprint.sha256_text(body)
        start_ms = end_ms = None
        if segments:
            first, last = segments[word_seg[start]], segments[word_seg[end - 1]]
            start_ms, end_ms = first.get("start_ms"), last.get("end_ms")
        output.append({
            "chunk_id": fingerprint.chunk_id(transcript_id, index, content_sha),
            "transcript_id": transcript_id,
            "recording_id": recording_id,
            "chunk_no": index,
            "body": body,
            "content_sha256": content_sha,
            "start_ms": start_ms,
            "end_ms": end_ms,
        })
        if end == len(words):
            break
    return output


# ---- token-aware chunking (RAG plan R2; PDF p.5: whole units, ~15% overlap, below the embedder's input limit) ----
CHUNKER_VERSION_TOKENS = "tok-v1"
_ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.", "e.g.", "i.e.", "no."}


def _split_sentences(text):
    """Sentence units: split at . ! ? followed by whitespace, and at newlines. Decimals ("3.5") and common
    abbreviations ("Dr. Smith") do not end a sentence."""
    units = []
    for line in text.split("\n"):
        sentences = []
        for piece in re.split(r"(?<=[.!?])\s+", line.strip()):
            if sentences and sentences[-1].split()[-1].lower() in _ABBREVIATIONS:
                sentences[-1] += " " + piece
            elif piece:
                sentences.append(piece)
        units += sentences
    return units


def _fit_prefix(words, limit, count_tokens):
    """Largest number of leading words whose text stays within `limit` tokens (at least 1)."""
    n = 0
    for n in range(1, len(words) + 1):
        if count_tokens(" ".join(words[:n])) > limit:
            return max(1, n - 1)
    return n


def _split_oversize(text, limit, count_tokens):
    """Last resort for one unit above the model limit: pieces on word boundaries; a single word longer than the
    limit is cut by characters so that no piece ever exceeds it."""
    pieces, words = [], text.split()
    while words:
        n = _fit_prefix(words, limit, count_tokens)
        piece = " ".join(words[:n])
        if n == 1 and count_tokens(piece) > limit:
            cut = len(piece)
            while cut > 1 and count_tokens(piece[:cut]) > limit:
                cut //= 2
            words = [piece[cut:], *words[1:]] if piece[cut:] else words[1:]
            piece = piece[:cut]
        else:
            words = words[n:]
        pieces.append(piece)
    return pieces


def _units(text, segments, cap, count_tokens):
    """[(text, start_ms, end_ms)]: ASR segments keep their real times; plain text has none."""
    raw = [(s["text"].strip(), s.get("start_ms"), s.get("end_ms")) for s in segments] if segments \
        else [(s, None, None) for s in _split_sentences(text or "")]
    units = []
    for body, start, end in raw:
        if not body:
            continue
        if count_tokens(body) > cap:
            units += [(piece, start, end) for piece in _split_oversize(body, cap, count_tokens)]
        else:
            units.append((body, start, end))
    return units


def build_chunks_by_tokens(transcript_id, recording_id, text=None, segments=None, count_tokens=None,
                           target_tokens=150, overlap_ratio=0.15, max_tokens=None):
    """Greedy packing of WHOLE units (ASR segments, or sentences of plain text) up to `target_tokens`, carrying the
    trailing whole units worth about `overlap_ratio` of the chunk into the next one. `count_tokens` must be the
    embedder's own tokenizer; no chunk exceeds `max_tokens` (default: the target). Same output shape as build_chunks."""
    if target_tokens < 1 or not 0 <= overlap_ratio < 1:
        raise ValueError("Invalid token target/overlap")
    count_tokens = count_tokens or (lambda t: len(t.split()))
    cap = max_tokens or target_tokens
    target = min(target_tokens, cap)
    units = _units(text, segments, cap, count_tokens)
    sizes = [count_tokens(u[0]) for u in units]

    def joined(a, b):
        return " ".join(u[0] for u in units[a:b])

    output, start = [], 0
    while start < len(units):
        end = start + 1
        while end < len(units) and count_tokens(joined(start, end + 1)) <= target:
            end += 1
        body = joined(start, end)
        content_sha = fingerprint.sha256_text(body)
        index = len(output)
        output.append({
            "chunk_id": fingerprint.chunk_id(transcript_id, index, content_sha),
            "transcript_id": transcript_id,
            "recording_id": recording_id,
            "chunk_no": index,
            "body": body,
            "content_sha256": content_sha,
            "start_ms": units[start][1],
            "end_ms": units[end - 1][2],
        })
        if end == len(units):
            break
        budget, carried, nxt = overlap_ratio * count_tokens(body), 0, end
        while nxt - 1 > start and carried + sizes[nxt - 1] <= budget:
            nxt -= 1
            carried += sizes[nxt]
        while nxt < end and count_tokens(joined(nxt, end + 1)) > target:
            nxt += 1                      # the carried units leave no room for a new one: drop them
        start = nxt
    return output


# ---- turn-based contextual passages (experiment; WhisperX note section 5, step 3 "Build contextual passages") ----
CHUNKER_VERSION_TURNS = "turns-v1"
CHUNK_STRATEGIES = ("tokens", "turns")


def _source_turns(text, segments):
    """[(source_index, text, speaker, start_ms, end_ms)] before any cleaning. Segments (speaker/time kept when present),
    else the non-empty lines of the text, else (single block) its sentences."""
    if segments:
        return [(i, s["text"], s.get("speaker"), s.get("start_ms"), s.get("end_ms")) for i, s in enumerate(segments)]
    lines = (text or "").split("\n")
    if sum(1 for ln in lines if ln.strip()) <= 1:
        lines = _split_sentences(text or "")
    return [(i, ln, None, None, None) for i, ln in enumerate(lines)]


def _clean_turns(raw):
    """Drop empty turns and consecutive duplicates; normalize whitespace; prefix `SPEAKER: ` when a label exists."""
    turns, last = [], None
    for idx, body, speaker, start, end in raw:
        body = " ".join((body or "").split())
        if not body:
            continue
        speaker = " ".join(str(speaker).split()) if speaker else None
        if (speaker, body) == last:
            continue
        last = (speaker, body)
        turns.append({"text": f"{speaker}: {body}" if speaker else body, "ids": [idx], "start": start, "end": end})
    return turns


def _merge(a, b):
    return {"text": a["text"] + " " + b["text"], "ids": a["ids"] + b["ids"], "start": a["start"], "end": b["end"]}


def _merge_short(turns, min_tokens, target, count_tokens):
    """A turn below `min_tokens` joins the PREVIOUS turn (the next one if it is the first) so no fragment stands alone;
    never when the merged turn would exceed `target`."""
    out, carry = [], None
    for turn in turns:
        if carry is not None:
            if count_tokens(carry["text"] + " " + turn["text"]) <= target:
                turn = _merge(carry, turn)
            else:
                out.append(carry)
            carry = None
        if count_tokens(turn["text"]) >= min_tokens:
            out.append(turn)
        elif out and count_tokens(out[-1]["text"] + " " + turn["text"]) <= target:
            out[-1] = _merge(out[-1], turn)
        elif not out:
            carry = turn
        else:
            out.append(turn)
    if carry is not None:
        out.append(carry)
    return out


def _split_turn(turn, cap, target, count_tokens):
    """A turn above the cap is split by sentence (sentences packed up to `target`; one sentence above the cap is cut on
    word boundaries). Pieces keep the turn's ids and times; only the first piece carries a speaker prefix."""
    sentences = []
    for s in _split_sentences(turn["text"]) or [turn["text"]]:
        sentences += _split_oversize(s, cap, count_tokens) if count_tokens(s) > cap else [s]
    pieces, current = [], ""
    for s in sentences:
        candidate = f"{current} {s}" if current else s
        if current and count_tokens(candidate) > target:
            pieces.append(current)
            current = s
        else:
            current = candidate
    if current:
        pieces.append(current)
    return [{**turn, "text": p} for p in pieces]


def build_chunks_by_turns(transcript_id, recording_id, text=None, segments=None, count_tokens=None,
                          target_tokens=200, overlap_turns=1, min_turn_tokens=12, max_tokens=None):
    """Contextual passages: consecutive WHOLE turns packed into windows up to `target_tokens` (segments, else lines, else
    sentences of the text); short turns are merged into a neighbour; the last `overlap_turns` whole turns open the next
    window when they fit. Same keys as build_chunks_by_tokens plus `turn_ids` (source turn indexes). No chunk exceeds
    `max_tokens` (default: the target). Text-only adaptation: Platform native transcripts carry no speakers or timestamps."""
    if target_tokens < 1 or overlap_turns < 0 or min_turn_tokens < 0:
        raise ValueError("Invalid turn target/overlap")
    count_tokens = count_tokens or (lambda t: len(t.split()))
    cap = max_tokens or target_tokens
    target = min(target_tokens, cap)
    turns = _merge_short(_clean_turns(_source_turns(text, segments)), min_turn_tokens, target, count_tokens)
    flat = []
    for turn in turns:
        flat += _split_turn(turn, cap, target, count_tokens) if count_tokens(turn["text"]) > cap else [turn]
    turns = flat

    def joined(a, b):
        return "\n".join(t["text"] for t in turns[a:b])

    output, start = [], 0
    while start < len(turns):
        end = start + 1
        while end < len(turns) and count_tokens(joined(start, end + 1)) <= target:
            end += 1
        body = joined(start, end)
        content_sha = fingerprint.sha256_text(body)
        index = len(output)
        output.append({
            "chunk_id": fingerprint.chunk_id(transcript_id, index, content_sha),
            "transcript_id": transcript_id,
            "recording_id": recording_id,
            "chunk_no": index,
            "body": body,
            "content_sha256": content_sha,
            "start_ms": turns[start]["start"],
            "end_ms": turns[end - 1]["end"],
            "turn_ids": sorted({i for t in turns[start:end] for i in t["ids"]}),
        })
        if end == len(turns):
            break
        nxt = max(end - overlap_turns, start + 1)
        while nxt < end and count_tokens(joined(nxt, end + 1)) > target:
            nxt += 1                      # the carried turns leave no room for a new one: drop them
        start = nxt
    return output
