"""Local API (PDF stage 10, plans R7/R8): GET /health, GET /corpus, GET /records (inventory by date, ids and metadata only), POST /search, POST /query, POST /summary and POST /transcripts, nothing else.
/query is the query engine (date filter first, top matches across videos with links; rag/query_engine.py).
POST /transcripts (key required) adds one transcript sent as text and embeds it (ingestion/upload.py).

/search with group_by=recording (+ optional recording/origin/snapshot filters) returns one entry per recording
(rag/corpus.py); /corpus returns counts only.
/search returns the evidence response of evidence.answer (hybrid) or of the keyword path (flagged `fallback` when
hybrid was asked for but no embedder + index are configured). Input is validated strictly (422); errors never carry
exception text or a stack trace; questions and transcript text are never logged. Optional bearer auth: when an
api_key is given (or MEETING_API_KEY is set when the app is created) every route except /health needs
`Authorization: Bearer <key>`, compared in constant time.

SQLite connections are bound to their thread, so the app reads through its own read-only connection (a snapshot copy
for an in-memory manifest) guarded by a lock.
"""
import hmac
import logging
import os
import sqlite3
import threading
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .core import config
from .core.errors import GatewayError
from .ingestion import records, upload
from .rag import corpus, evidence, query_engine
from .rag.routing import RoutingError
from .llm import summarize
from .storage.manifest import Manifest

log = logging.getLogger("meeting_rag.api")
MAX_BODY_BYTES = 4096            # a question is at most 500 characters; anything bigger is refused before parsing
MAX_UPLOAD_BYTES = 256 * 1024    # POST /transcripts only


_Date = Annotated[str | None, Query(min_length=1, max_length=40)]


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    top_k: int = Field(default=5, ge=1, le=20, strict=True)
    mode: Literal["hybrid", "keyword"] = "hybrid"
    group_by: Literal["recording"] | None = None
    recording_ids: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]] =         Field(default_factory=list, max_length=20)
    exclude_recording_ids: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]] =         Field(default_factory=list, max_length=20)
    origin: Literal["native", "asr"] | None = None
    snapshot_label: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)] | None = None
    route: bool = False                                           # L1 video routing (hybrid only; off by default)
    route_top_k: int = Field(default=3, ge=1, le=20, strict=True)

    @model_validator(mode="after")
    def _filters_need_grouping(self):
        if self.group_by is None and (self.recording_ids or self.exclude_recording_ids or self.origin or self.snapshot_label):
            raise ValueError("filters need group_by=recording")
        return self


class QueryRequest(BaseModel):
    """Query engine (rag/query_engine.py): date filter first, then ranked matches across videos."""
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    top: int = Field(default=10, ge=1, le=50, strict=True)
    per_video: int = Field(default=1, ge=1, le=3, strict=True)
    mode: Literal["hybrid", "keyword"] = "hybrid"
    last_days: int | None = Field(default=None, ge=1, le=3650, strict=True)
    since: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)] | None = None
    until: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)] | None = None
    latest: int | None = Field(default=None, ge=1, le=1000, strict=True)


class TranscriptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100_000)]
    origin: Literal["PLATFORM_NATIVE", "LOCAL_ASR"] = "PLATFORM_NATIVE"
    asr_model: Annotated[str, StringConstraints(min_length=1, max_length=64)] | None = None


class SummaryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recording_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
    force: bool = False


def _reader(manifest) -> sqlite3.Connection:
    if str(manifest.db_path) == ":memory:":
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.deserialize(manifest.conn.serialize())
    else:
        conn = sqlite3.connect(f"file:{manifest.db_path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def create_app(manifest, embedder=None, index=None, cfg=None, api_key=None, llm=None, llm_model=None,
               records_client=None, records_pilot=None, reranker=None) -> FastAPI:
    """records_client + records_pilot (optional) enable GET /records?source=gateway (one read-only list request)."""
    if str(manifest.db_path) != ":memory:" and config.synced_problem(manifest.db_path):
        raise RuntimeError(config.synced_problem(manifest.db_path))
    key = api_key or os.getenv("MEETING_API_KEY") or None
    conn, lock = _reader(manifest), threading.Lock()
    hybrid_ready = embedder is not None and index is not None
    app = FastAPI(title="Gateway pilot search", docs_url=None, redoc_url=None, openapi_url=None)

    def require_key(authorization: str | None = Header(default=None)):
        if key is None:
            return
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), key.encode()):
            raise HTTPException(status_code=401, detail="unauthorized", headers={"WWW-Authenticate": "Bearer"})

    @app.middleware("http")
    async def _cap_body(request, call_next):
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdigit():
                return JSONResponse(status_code=411, content={"detail": "content-length required"})
            if int(length) > (MAX_UPLOAD_BYTES if request.url.path == "/transcripts" else MAX_BODY_BYTES):
                return JSONResponse(status_code=413, content={"detail": "request too large"})
        return await call_next(request)

    @app.exception_handler(Exception)
    async def _generic_error(request, exc):
        log.error("unhandled error: %s", type(exc).__name__)          # class only: never the message or the text
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    @app.get("/health")
    def health():
        with lock:
            one = lambda sql: conn.execute(sql).fetchone()[0]          # noqa: E731
            counts = {"recordings": one("SELECT COUNT(*) FROM recordings"),
                      "current_transcripts": one("SELECT COUNT(*) FROM transcripts WHERE is_current=1"),
                      "chunks": one("SELECT COUNT(*) FROM chunks")}
        return {"status": "ok", "hybrid_available": hybrid_ready, "auth_required": key is not None,
                "vectors": index.count() if hybrid_ready else 0, **counts}

    @app.post("/search", dependencies=[Depends(require_key)])
    def search(req: SearchRequest):
        use_hybrid = req.mode == "hybrid" and hybrid_ready
        extra = {"route_top_k": req.route_top_k} if req.route and use_hybrid else {}
        if req.group_by == "recording":
            flt = corpus.CorpusFilters(tuple(req.recording_ids), tuple(req.exclude_recording_ids), req.origin,
                                       req.snapshot_label)
            try:
                with lock:
                    grouped = corpus.search_corpus(conn, index, embedder, req.question,
                                                   "hybrid" if use_hybrid else "keyword", req.top_k, flt, cfg, **extra)
            except (corpus.CorpusError, RoutingError) as exc:    # message holds no transcript text
                raise HTTPException(status_code=422, detail=str(exc)) from None
            return {**grouped, "fallback": req.mode == "hybrid" and not use_hybrid}
        try:
            with lock:
                result = evidence.answer(conn, index, embedder, req.question, top_k=req.top_k, cfg=cfg,
                                         mode="hybrid" if use_hybrid else "keyword",
                                         reranker=reranker if use_hybrid else None, **extra)
        except RoutingError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        return {**result, "mode": "hybrid" if use_hybrid else "keyword",
                "fallback": req.mode == "hybrid" and not use_hybrid}

    @app.post("/transcripts", dependencies=[Depends(require_key)])
    def add_transcript(req: TranscriptRequest):
        """Ingest one transcript sent as text. Writing needs a configured key, a file database and the embedder."""
        if key is None:
            raise HTTPException(status_code=403, detail="uploads need MEETING_API_KEY")
        if not hybrid_ready or str(manifest.db_path) == ":memory:":
            raise HTTPException(status_code=503, detail="uploads are not configured")
        with lock:
            writer = Manifest(manifest.db_path)           # connections are thread-bound: open one for this request
            try:
                return upload.add_transcript(writer, embedder, index, req.title, req.text, req.origin, req.asr_model)
            except upload.UploadRefused as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from None
            finally:
                writer.close()

    @app.post("/query", dependencies=[Depends(require_key)])
    def query(req: QueryRequest):
        """Query engine: same parameters and result shape as the `query` command."""
        use_hybrid = req.mode == "hybrid" and hybrid_ready
        try:
            with lock:
                result = query_engine.run_query(conn, index, embedder, req.question,
                                                "hybrid" if use_hybrid else "keyword", req.top, req.per_video,
                                                req.since, req.until, req.last_days, req.latest, cfg=cfg)
        except corpus.CorpusError as exc:                        # QueryError too; messages hold no transcript text
            raise HTTPException(status_code=422, detail=str(exc)) from None
        return {**result, "fallback": req.mode == "hybrid" and not use_hybrid}

    @app.get("/records", dependencies=[Depends(require_key)])
    def records_inventory(source: Literal["manifest", "gateway"] = "manifest", date: _Date = None, since: _Date = None,
                          until: _Date = None, last_days: Annotated[int | None, Query(ge=1, le=3650)] = None,
                          has_transcript: bool = False, no_transcript: bool = False,
                          limit: Annotated[int | None, Query(ge=1, le=records.MAX_LIMIT)] = None,
                          all: bool = False):
        """Records inventory: same parameters and result shape as the `records` command (ids and metadata only)."""
        if has_transcript and no_transcript:
            raise HTTPException(status_code=422, detail="has_transcript and no_transcript are mutually exclusive")
        try:
            with lock:
                return records.list_records(conn, source, date, since, until, last_days,
                                            True if has_transcript else False if no_transcript else None, limit,
                                            records_client, records_pilot, all_records=all)
        except corpus.CorpusError as exc:                        # RecordsError too; messages hold no transcript text
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except GatewayError as exc:
            raise HTTPException(status_code=502, detail=f"gateway request failed: {exc.code}") from None

    @app.get("/corpus", dependencies=[Depends(require_key)])
    def corpus_counts():
        """The searchable population as counts only (no text, no full ids)."""
        with lock:
            return corpus.overview(conn, {embedder.name: index} if hybrid_ready else {})

    @app.post("/summary", dependencies=[Depends(require_key)])
    def summary(req: SummaryRequest):
        """Summary of the current transcript of one recording, generated by the LOCAL LLM and cached per transcript
        version. Needs a file-backed database (it writes) and a configured local LLM."""
        if llm is None or str(manifest.db_path) == ":memory:":
            raise HTTPException(status_code=503, detail="summaries are not configured")
        writer = Manifest(manifest.db_path)               # connections are thread-bound: open one for this request
        try:
            result = summarize.summarize_recording(writer, req.recording_id, llm, llm_model or summarize.DEFAULT_MODEL,
                                                   req.force)
        except LookupError:
            raise HTTPException(status_code=404, detail="no transcript for this recording") from None
        except summarize.SummaryError:
            raise HTTPException(status_code=502, detail="summary unavailable") from None
        finally:
            writer.close()
        g = result["grounding"]
        return {"recording_id": req.recording_id, "summary": result["summary"], "cached": result["cached"],
                "model": result["model"], "grounded": g["grounded"], "claims_checked": g["claims_checked"],
                "unsupported_count": g["unsupported_count"], "unsupported": g.get("unsupported", [])}

    return app
