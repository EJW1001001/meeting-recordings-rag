"""Dummy RAG: SQLite FTS5 (BM25) retrieval with extractive, cited evidence (pilot specification sections 6.1, 7 UC-13/14).
No LLM. Response contract (6.1): {"query", "status", "answer_type", "evidence": [...]}.

Safety: only tokenizer-produced terms reach the MATCH expression, and it is bound as a parameter.
Scope: only chunks of is_current=1 transcripts are searchable.

Relevance gate (conservative abstention): FTS5 matches with OR, so one shared word can pull in an unrelated
chunk. A chunk is returned as evidence only if it contains at least MIN_TERM_FRACTION of the DISTINCT query
terms (stopwords removed, diacritics folded). If no chunk passes, the answer is INSUFFICIENT_EVIDENCE with an
empty evidence list. This favours abstaining over a weak match; it is a keyword rule, not proof of truth.
The excerpt is the stored-text window with the most query terms.
Timestamps are copied from the chunk (null when the chunk has none); they are never estimated.
"""
import re
import unicodedata

from ..core import config

MIN_TERM_FRACTION = 0.5
MAX_TERMS = 12
EXCERPT_WORDS = 60
ANSWER_TYPE = "EXTRACTIVE_DUMMY_RAG"


def _fold(text: str) -> str:
    """Lowercase and strip diacritics, matching the FTS5 unicode61 tokenizer folding."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


STOPWORDS = {_fold(w) for w in (
    # English
    "a", "an", "the", "what", "which", "where", "when", "who", "do", "does", "did", "was", "is", "are", "in",
    "on", "of", "and", "or", "to", "for", "about", "show", "me", "any", "that", "this", "it", "how", "said",
)}

STOPWORDS |= {_fold(w) for w in (
    # English interrogatives and auxiliaries
    "why", "whom", "whose", "can", "could", "would", "should", "will", "were", "be", "been", "has", "have", "had",
    "there", "these", "those", "their", "they", "them", "he", "she", "we", "you", "i", "my", "our", "your",
)}


def _tokens(text: str) -> list:
    return re.findall(r"\w+", _fold(text), flags=re.UNICODE)


def query_terms(question: str) -> list:
    """Distinct searchable terms in question order (at most MAX_TERMS)."""
    return list(dict.fromkeys(t for t in _tokens(question) if t not in STOPWORDS))[:MAX_TERMS]


def safe_fts_query(question: str) -> str:
    terms = query_terms(question)
    if not terms:
        raise ValueError("Question has no searchable terms")
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


def allow_clause(allow):
    """SQL fragment + bound parameters for an access filter {"recording_id": [...]}, applied INSIDE the query.
    None = no restriction; an empty list matches nothing. Only recording_id filtering is supported."""
    if allow is None:
        return "", []
    unknown = set(allow) - {"recording_id"}
    if unknown:
        raise ValueError("Unsupported allow filter")
    ids = list(allow.get("recording_id") or [])
    return f" AND c.recording_id IN ({','.join('?' * len(ids))})" if ids else " AND 0", ids


_CANDIDATE_SQL = """
    SELECT c.chunk_id, c.recording_id, c.chunk_no, c.transcript_id, c.body, c.start_ms, c.end_ms, t.origin,
           bm25(chunk_fts) AS bm25
    FROM chunk_fts
    JOIN chunks c ON c.chunk_id = chunk_fts.chunk_id
    JOIN transcripts t ON t.transcript_id = c.transcript_id
    WHERE chunk_fts MATCH ? AND t.is_current = 1{allow}
    ORDER BY bm25 ASC, c.chunk_id ASC{limit}
"""


def bm25_candidates(conn, question: str, limit: int = 20, allow=None) -> list:
    """BM25 candidates for hybrid fusion (PDF stage 7): current chunks ranked best first, WITHOUT the relevance gate
    (the dense side supplies the semantics; the gate only suits keyword-only mode). Dicts with the chunk fields,
    origin and the raw `bm25` score (lower = better). The access filter runs inside the SQL."""
    if not query_terms(question):
        return []
    clause, ids = allow_clause(allow)
    sql = _CANDIDATE_SQL.format(allow=clause, limit=" LIMIT ?")
    rows = conn.execute(sql, (safe_fts_query(question), *ids, int(limit))).fetchall()
    return [dict(r) for r in rows]


def retrieve(conn, question: str, top_k=None, allow=None):
    """Ranked rows (best BM25 first) of current chunks that pass the relevance gate, at most top_k."""
    top_k = config.load_pilot().top_k if top_k is None else top_k
    if not 1 <= top_k <= 20:
        raise ValueError("top_k outside pilot limits")
    terms = query_terms(question)
    if not terms:
        return []
    clause, ids = allow_clause(allow)
    rows = conn.execute(_CANDIDATE_SQL.format(allow=clause, limit=""), (safe_fts_query(question), *ids)).fetchall()
    kept = [r for r in rows if _coverage(terms, r["body"]) >= MIN_TERM_FRACTION]
    return kept[:top_k]


def _coverage(terms: list, body: str) -> float:
    present = set(_tokens(body))
    return sum(t in present for t in terms) / len(terms)


def _excerpt(body: str, terms: list, n: int) -> str:
    """The n-word window of the chunk that contains the most distinct query terms (earliest on ties), so the cited
    text shows why the chunk matched. It is always a contiguous run of the stored body (never rewritten)."""
    words = body.split()
    if len(words) <= n:
        return " ".join(words)
    present = [set(_tokens(w)) & set(terms) for w in words]
    best_start, best_score = 0, -1
    for start in range(len(words) - n + 1):
        score = len(set().union(*present[start:start + n]))
        if score > best_score:
            best_start, best_score = start, score
    return " ".join(words[best_start:best_start + n])


def answer(conn, question: str, top_k=None, excerpt_words: int = EXCERPT_WORDS, allow=None) -> dict:
    rows = retrieve(conn, question, top_k, allow)
    terms = query_terms(question)
    evidence = [{
        "recording_id": r["recording_id"],
        "transcript_origin": r["origin"],
        "chunk_id": r["chunk_id"],
        "excerpt": _excerpt(r["body"], terms, excerpt_words),
        "start_ms": r["start_ms"],
        "end_ms": r["end_ms"],
    } for r in rows]
    return {"query": question, "status": "EVIDENCE_FOUND" if evidence else "INSUFFICIENT_EVIDENCE",
            "answer_type": ANSWER_TYPE, "evidence": evidence}
