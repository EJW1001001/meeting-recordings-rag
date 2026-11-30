"""CLI (pilot specification section 8):  python -m meeting_rag.cli <command>   (PYTHONPATH=src)

doctor | inventory | report | ingest | transcribe | index | embed | export | export-transcripts | eval-template | eval-add | eval | search | query | records | corpus | summarize | purge | ingest-fixture | job
Live commands use the four deployed gateway routes only. Output never contains secrets. Only `search` and `query` (and
`eval-add` with --relevant) show short transcript excerpts to the person who runs them; every other command prints counts and ids.
"""
import argparse
import json
import sys

from .ingestion import batch, inventory
from .core import config
from .rag import keyword as rag
from .connectors.fixture import FixtureGateway, FixtureSource
from .storage.manifest import Manifest
from .ingestion.pipeline import ingest as ingest_fixture


def _client():
    from .connectors.media_gateway import MediaGatewayClient
    return MediaGatewayClient(config.gateway_env())


def _reranker():
    from .rag import rerank
    return rerank.CrossEncoderReranker()


def _dense_checked(m, model_key, chunker=None):
    """_dense plus a health check: hybrid search must not quietly fall back to keyword-only behavior."""
    from .rag import indexing
    embedder, index = _dense(model_key)
    if chunker and not indexing.index_matches_strategy(embedder, index, chunker):
        raise SystemExit(f"This index was not built with --chunker {chunker}. "
                         f"Run: python -m meeting_rag.cli embed --model {model_key} --chunker {chunker}")
    health = indexing.index_health(m, index)
    if not health["ok"]:
        raise SystemExit(f"Vector index is out of date ({health['missing_vectors']} chunks without vectors, "
                         f"{health['orphan_vectors']} orphan vectors). Run: python -m meeting_rag.cli embed --model {model_key}")
    return embedder, index


def _dense(model_key):
    """(embedder, index) for one model; the index file is per model (never mix vectors of different models)."""
    from .rag.embedding import get_embedder
    from .rag.vector_index import LocalVectorIndex
    import os
    if os.environ.get("VECTOR_BACKEND", "local") == "pinecone":          # optional hosted store; refuses real data without approval
        from .rag.pinecone_index import PineconeIndex
        embedder = get_embedder(model_key)
        return embedder, PineconeIndex(dimension=embedder.dim)
    path = config.DATA_DIR / "index" / f"{model_key}.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    return get_embedder(model_key), LocalVectorIndex(path)


def _chunk_kib(text):
    try:
        return config.validate_transfer(int(text), 0)[0]
    except ValueError:
        raise argparse.ArgumentTypeError("must be a whole number between 1 and 4096") from None


def _pacing_seconds(text):
    try:
        return config.validate_transfer(4096, float(text))[1]
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number between 0 and 15") from None


def _parser():
    ap = argparse.ArgumentParser(prog="meeting_rag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="offline config check; --live also tests auth + the two list routes")
    sub.choices["doctor"].add_argument("--live", action="store_true")
    i = sub.add_parser("inventory", help="LIVE: freeze first N recordings (metadata only)")
    i.add_argument("--limit", type=int, default=None)
    i.add_argument("--snapshot", default="first15", help="label for this snapshot")
    r = sub.add_parser("report", help="aggregate redacted report + pilot_inventory.csv")
    r.add_argument("--snapshot", default="first15")
    r.add_argument("--verify-idempotency", action="store_true")
    qp = sub.add_parser("queue", help="durable local job queue: enqueue returns at once, a worker processes later (counts only)")
    qsub = qp.add_subparsers(dest="queue_cmd", required=True)
    qe = qsub.add_parser("enqueue", help="add idempotent jobs for the recordings of a snapshot")
    qe.add_argument("--snapshot", required=True)
    qe.add_argument("--type", choices=["transcript", "video", "both"], default="both")
    qw = qsub.add_parser("work", help="LIVE: process due jobs one at a time (native transcript, bounded video download; never ASR)")
    qw.add_argument("--max-jobs", type=int, default=10)
    qw.add_argument("--wait", action="store_true", help="also wait for jobs in retry backoff (up to 1 hour)")
    qsub.add_parser("status", help="job counts per status and type")
    rv = sub.add_parser("revoke", help="access revoked: make recording(s) unsearchable (dry run unless --confirm)")
    rv.add_argument("--recording-id", default=None, help="one recording (full id)")
    rv.add_argument("--denied", action="store_true", help="every recording the gateway denied (ACCESS_DENIED) that still has text")
    rv.add_argument("--erase", action="store_true", help="also blank the stored transcript text and delete the local video")
    rv.add_argument("--confirm", action="store_true")
    sub.add_parser("recheck-sources", help="LIVE, small: compare the gateway's total size of each downloaded video with the stored one (UC-08)")
    g = sub.add_parser("ingest", help="LIVE: size probe, native transcript, bounded video download")
    g.add_argument("--snapshot", default="first15")
    g.add_argument("--dry-run", action="store_true", help="size probes only; no transcript, no video")
    g.add_argument("--max-videos", type=int, default=0)
    g.add_argument("--needs-asr", action="store_true", help="only recordings whose missing transcript still needs local ASR")
    g.add_argument("--smallest-first", action="store_true", help="process known sizes in ascending order")
    g.add_argument("--retry-failed", action="store_true", help="also retry denied/unavailable/integrity-failed items")
    g.add_argument("--retry-until-minutes", type=float, default=0,
                   help="watch mode: retry pending videos (502 etc.) every --retry-interval-minutes for up to N minutes")
    g.add_argument("--retry-interval-minutes", type=float, default=3.0)
    g.add_argument("--chunk-kib", type=_chunk_kib, default=None,
                   help="video range size in KiB, 1..4096 (default: pilot setting, 4096)")
    g.add_argument("--pacing-seconds", type=_pacing_seconds, default=0,
                   help="seconds to wait between video range requests, 0..15 (default 0)")
    g.add_argument("--max-wait-minutes", type=float, default=10.0, help="patient backoff budget per video per pass")
    t = sub.add_parser("transcribe", help="local ASR only for verified-missing native transcripts")
    t.add_argument("--snapshot", default="first15")
    t.add_argument("--only-verified-missing", action="store_true", required=True)
    x = sub.add_parser("index", help="rebuild chunks + FTS5 from stored transcripts, or from a chunks.v1.jsonl file")
    x.add_argument("--snapshot", default="first15")
    x.add_argument("--from-jsonl", default=None, help="build the index from a validated export (no credentials needed)")
    e = sub.add_parser("export", help="write chunks.v1.jsonl (+ sidecar) for the search developer")
    e.add_argument("--out", required=True)
    xt = sub.add_parser("export-transcripts", help="write current transcripts as .txt files for a person to read")
    xt.add_argument("--out-dir", default=None)
    et = sub.add_parser("eval-template", help="write the queries file a person fills in (labeling kit)")
    et.add_argument("--out", default=None)
    ea = sub.add_parser("eval-add", help="add one human-dictated question to the labeling file")
    ea.add_argument("--query", required=True)
    ea.add_argument("--relevant", action="append", default=[], help='"A|exact words from the transcript" (repeatable)')
    ea.add_argument("--abstain", action="store_true", help="the question has NO answer in any transcript")
    ea.add_argument("--file", default=None)
    sm = sub.add_parser("summarize", help="summary of a transcript with the LOCAL LLM (text goes to a file, never to the screen)")
    sm.add_argument("--recording-id", default=None, help="full id or its last characters")
    sm.add_argument("--all", action="store_true", help="every recording with a current transcript")
    sm.add_argument("--model", default=None, help="Ollama model (default MEETING_LLM_MODEL or qwen3:4b)")
    sm.add_argument("--force", action="store_true", help="generate again even if a summary is stored")
    pg = sub.add_parser("purge", help="retention: delete everything the pilot stored (dry run unless --confirm-delete)")
    pg.add_argument("--confirm-delete", action="store_true")
    pg.add_argument("--include-other", action="store_true", help="also delete other files in the data folder (voice samples...)")
    v = sub.add_parser("eval", help="Precision@3 / Recall@5 / citations / abstention on a labeled queries file")
    v.add_argument("--queries", default=str(config.FIXTURES_DIR / "qa" / "labeled_queries.json"))
    v.add_argument("--report", default=None)
    v.add_argument("--mode", choices=["keyword", "hybrid"], default="keyword")
    v.add_argument("--model", default="minilm")
    v.add_argument("--chunker", choices=["tokens", "turns"], default=None,
                   help="hybrid only: refuse an index built with another chunk strategy (default: no check)")
    v.add_argument("--recording-k", type=int, default=None, help="also report recording_hit_at_k over the top-k recordings")
    v.add_argument("--rerank", action="store_true", help="hybrid only: local cross-encoder reranker (off by default; model must be cached)")
    v.add_argument("--route", action="store_true", help="hybrid only: L1 video routing (off by default); adds video_hit_at_k")
    v.add_argument("--route-top-k", type=int, default=3, help="videos routed per question with --route (default 3)")
    em =sub.add_parser("embed", help="token-aware chunking + embeddings + vector index (local, free)")
    em.add_argument("--model", default="minilm", help="minilm | bge-m3 | qwen3-0.6b")
    em.add_argument("--target-tokens", type=int, default=None)
    em.add_argument("--chunker", choices=["tokens", "turns"], default="tokens",
                    help="tokens = tok-v1 (default); turns = turns-v1 experiment (whole turns/lines, contextual passages)")
    s = sub.add_parser("search", help="evidence-only search: keyword (default) or hybrid BM25 + dense")
    s.add_argument("--mode", choices=["keyword", "hybrid"], default="keyword")
    s.add_argument("--model", default="minilm")
    s.add_argument("--chunker", choices=["tokens", "turns"], default=None,
                   help="hybrid only: refuse an index built with another chunk strategy (default: no check)")
    s.add_argument("--question", required=True)
    s.add_argument("--rerank", action="store_true", help="hybrid only: local cross-encoder reranker (off by default; model must be cached)")
    s.add_argument("--route", action="store_true", help="hybrid only: L1 video routing (off by default); can only add candidates")
    s.add_argument("--route-top-k", type=int, default=3, help="videos routed with --route (default 3)")
    s.add_argument("--top-k", type=int, default=None, help="passages (default) or, with --group-by recording, recordings")
    s.add_argument("--group-by", choices=["recording"], default=None, help="one entry per recording instead of a mixed list")
    s.add_argument("--recording-id", action="append", default=[], help="only this recording: full id, unique prefix or short id (repeatable)")
    s.add_argument("--exclude-recording-id", action="append", default=[], help="skip this recording (repeatable)")
    s.add_argument("--origin", choices=["native", "asr"], default=None, help="only transcripts of this origin")
    s.add_argument("--snapshot-label", default=None, help="only recordings of this snapshot label (first15, extra3, daily-YYYYMMDD...)")
    q = sub.add_parser("query", help="QUERY ENGINE: filter recordings by date first, then rank the closest passages across videos")
    q.add_argument("--question", required=True)
    q.add_argument("--last-days", type=int, default=None, help="recordings that started in the last N days (UTC, relative to now)")
    q.add_argument("--since", default=None, help="ISO date/datetime, inclusive; naive values are UTC")
    q.add_argument("--until", default=None, help="ISO date (whole day included) or datetime (inclusive); naive values are UTC")
    q.add_argument("--latest", type=int, default=None, help="only the N newest recordings that have a size AND a transcript")
    q.add_argument("--top", type=int, default=10, help="matches returned (default 10)")
    q.add_argument("--per-video", type=int, default=1, help="best passages kept per video (default 1, max 3)")
    q.add_argument("--mode", choices=["keyword", "hybrid"], default="hybrid")
    q.add_argument("--model", default="minilm")
    q.add_argument("--format", choices=["json", "table"], default="json")
    q.add_argument("--out", default=None, help="write the full JSON here; the screen then shows counts only")
    rc = sub.add_parser("records", help="INVENTORY of every recording, filtered by date (UTC): one day, a range, from/up to a moment")
    rc.add_argument("--source", choices=["manifest", "gateway"], default="manifest",
                    help="manifest = local SQLite, no network (default); gateway = ONE read-only list request, flags in_manifest")
    rc.add_argument("--date", default=None, help="the whole UTC day D (cannot be combined with --since/--until/--last-days)")
    rc.add_argument("--since", default=None, help="from this moment on (inclusive); naive values are UTC")
    rc.add_argument("--until", default=None, help="up to this moment: a date covers the whole day, a datetime is inclusive")
    rc.add_argument("--last-days", type=int, default=None, help="[now - N days, now] (cannot be combined with --since/--until)")
    tr = rc.add_mutually_exclusive_group()
    tr.add_argument("--has-transcript", action="store_true", help="only recordings with a transcript")
    tr.add_argument("--no-transcript", action="store_true", help="only recordings without a transcript")
    rc.add_argument("--limit", type=int, default=None, help="max records returned, newest first (1..1000; default 10)")
    rc.add_argument("--all", action="store_true", help="return every matching record (no cap); cannot be combined with --limit")
    rc.add_argument("--format", choices=["json", "table"], default="json")
    rc.add_argument("--out", default=None, help="write the full JSON here; the screen then shows the header only")
    sub.add_parser("corpus", help="the searchable population as counts only (recordings, origins, chunks, vectors, stale index)")
    j = sub.add_parser("job", help="DAILY job: inventory delta, ingest new recordings, optional ASR, incremental embed, report")
    j.add_argument("--mode", choices=["dummy", "live"], required=True, help="dummy = offline fixtures in a separate data dir")
    j.add_argument("--dry-run", action="store_true", help="write nothing, download nothing; print what it would do")
    j.add_argument("--max-videos", type=int, default=0, help="bounded video downloads (default 0: not needed with a native transcript)")
    cap = j.add_mutually_exclusive_group()
    cap.add_argument("--latest", type=int, default=None, help="max records extracted: the N most recent of the list (1..100; default 10)")
    cap.add_argument("--all", action="store_true", help="no cap: every listed recording (deliberate backfill)")
    j.add_argument("--asr", action="store_true", help="local ASR, only for verified-missing native transcripts")
    j.add_argument("--no-embed", action="store_true")
    j.add_argument("--data-dir", default=None, help="default: MEETING_LOCAL_DATA_DIR (live) or <it>/dummy_job (dummy)")
    j.add_argument("--simulate-new", action="store_true", help="dummy only: a second fixture batch 'appears the next day'")
    j.add_argument("--simulate-many", action="store_true", help="dummy only: adds a 25-recording fixture list (for --latest rehearsals)")
    j.add_argument("--retry-failed", action="store_true")
    j.add_argument("--max-wait-minutes", type=float, default=10.0, help="patient backoff budget per video")
    sub.add_parser("ingest-fixture", help="OFFLINE: index fixtures/transcripts (idempotent)")
    return ap


def _minilm():
    from .rag.embedding import get_embedder
    return get_embedder("minilm")


def _job(a, pilot) -> int:
    """`job`: exit 0 ok, 1 partial, 2 configuration problem, 3 another run in progress (ingestion/job.py)."""
    from pathlib import Path
    from .ingestion import job
    if a.max_videos < 0:
        print("--max-videos must be >= 0", file=sys.stderr)
        return job.EXIT_CONFIG
    try:
        job.validate_latest(a.latest)
    except ValueError as exc:
        print(f"--latest: {exc}", file=sys.stderr)
        return job.EXIT_CONFIG
    if a.mode == "dummy":
        from .rag.embedding import HashEmbedder
        data_dir = Path(a.data_dir) if a.data_dir else config.DATA_DIR / "dummy_job"
        days = (1, 2) if a.simulate_new else (1,)
        if a.simulate_many:
            days += (3,)
        client, org, asr, factory, index_name = FixtureGateway(days=days), "fixture-org", None, HashEmbedder, "hash-dummy"
    else:
        if a.simulate_new or a.simulate_many:
            print("--simulate-new / --simulate-many are only for --mode dummy", file=sys.stderr)
            return job.EXIT_CONFIG
        data_dir = Path(a.data_dir) if a.data_dir else config.DATA_DIR
        problem = None if a.dry_run else config.synced_problem(data_dir)
        if problem:
            print(problem, file=sys.stderr)
            return job.EXIT_CONFIG
        try:
            org = config.gateway_env()["MEETING_ORG_ID"]
        except config.ConfigError as exc:
            print(str(exc), file=sys.stderr)
            return job.EXIT_CONFIG
        from .ingestion.patience import Patience
        client, index_name = _client(), "minilm"
        asr = None
        if a.asr:
            from .ingestion.asr import LocalTranscriber
            asr = LocalTranscriber(pilot.asr_model)
        factory = _minilm
    patience = None
    if a.mode == "live":
        patience = Patience(max_total_wait_s=a.max_wait_minutes * 60)
    record = job.run_job(client, data_dir, pilot, org, mode=a.mode, dry_run=a.dry_run, max_videos=a.max_videos,
                         latest=a.latest, all_records=a.all, asr=asr, embed=not a.no_embed, embedder_factory=factory, index_name=index_name,
                         patience=patience, retry_failed=a.retry_failed)
    _print(record)
    return record["exit_code"]


def _corpus_overview(m):
    """Counts for `corpus`: every existing vector index under DATA_DIR/index (one per embedding model)."""
    from .rag import corpus
    from .rag.vector_index import LocalVectorIndex
    folder = config.DATA_DIR / "index"
    indexes = {p.stem: LocalVectorIndex(p) for p in sorted(folder.glob("*.sqlite"))} if folder.is_dir() else {}
    try:
        return corpus.overview(m.conn, indexes)
    finally:
        for index in indexes.values():
            index.close()


def _records(a, m, pilot, client=None, now=None) -> int:
    """`records`: exit 0 ok, 1 gateway failure, 2 bad parameters or configuration. `client`/`now` are test hooks."""
    from pathlib import Path
    from .core.errors import GatewayError
    from .ingestion import records
    if a.out:
        problem = config.synced_problem(a.out)
        if problem:
            print(problem, file=sys.stderr)
            return 2
    transcript = True if a.has_transcript else False if a.no_transcript else None
    try:
        if a.source == "gateway" and client is None:
            client = _client()
        result = records.list_records(m.conn, a.source, a.date, a.since, a.until, a.last_days, transcript, a.limit,
                                      client, pilot, now, a.all)
    except (records.RecordsError, config.ConfigError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except GatewayError as exc:
        print(f"gateway request failed: {exc.code}", file=sys.stderr)
        return 1
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _print({**records.header(result), "out": a.out})
    elif a.format == "table":
        print(records.format_table(result))
    else:
        _print(result)
    return 0


def _print(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    pilot = config.load_pilot()
    if a.cmd in ("inventory", "report", "index"):      # they read/write meeting-derived rows: check before the DB file exists
        problem = config.synced_problem(config.DATA_DIR, config.DB_PATH)
        if problem:
            print(problem, file=sys.stderr)
            return 2
    if a.cmd == "job":
        return _job(a, pilot)
    m = Manifest()
    if a.cmd == "doctor":
        out = {"env_present": config.env_presence(), "gateway_mapping_unknown": pilot.unknown_mappings(),
               "private_dir_problem": config.private_dir_problem(), "db": str(m.db_path)}
        if a.live:
            c = _client()
            out["oauth_token"] = bool(c.token())
            out["meetings_http"] = 200 if c.get_meetings() is not None else None
            out["recordings_http"] = 200 if c.get_inventory() is not None else None
        _print(out)
    elif a.cmd == "inventory":
        env = config.gateway_env()
        _, rows, summary = inventory.run(_client(), m, pilot, env["MEETING_ORG_ID"], a.limit, a.snapshot)
        _print(summary)
    elif a.cmd == "report":
        _print(batch.report(m, pilot, a.snapshot, with_idempotency=a.verify_idempotency))
    elif a.cmd == "ingest":
        problem = None if a.dry_run else config.synced_problem(config.DATA_DIR, m.db_path)
        if problem:                                # transcripts and media must not land in a synced folder
            print(problem, file=sys.stderr)
            return 2
        from .ingestion.asr import LocalTranscriber
        from .ingestion.patience import Patience
        if a.retry_until_minutes > 0 and not a.dry_run:
            _print(batch.ingest_watch(_client(), m, pilot, a.snapshot, a.retry_until_minutes,
                                      a.retry_interval_minutes * 60,
                                      Patience(max_total_wait_s=a.max_wait_minutes * 60), retry_failed=a.retry_failed,
                                      chunk_kib=a.chunk_kib, pacing_seconds=a.pacing_seconds))
            return 0
        _print(batch.ingest(_client(), m, pilot, a.snapshot, a.max_videos, a.dry_run,
                            asr=None if a.dry_run else LocalTranscriber(pilot.asr_model), retry_failed=a.retry_failed,
                            smallest_first=a.smallest_first, needs_asr_only=a.needs_asr,
                            chunk_kib=a.chunk_kib, pacing_seconds=a.pacing_seconds))
    elif a.cmd == "queue":
        from .ingestion import jobqueue
        jobqueue.ensure_schema(m.conn)
        if a.queue_cmd == "enqueue":
            _, rows = batch._cohort(m, a.snapshot)
            types = ("transcript", "video") if a.type == "both" else (a.type,)
            ids = {jobqueue.enqueue(m.conn, r["recording_id"], t) for r in rows for t in types}
            _print({"snapshot": a.snapshot, "recordings": len(rows), "jobs": len(ids), **jobqueue.status_counts(m.conn)})
        elif a.queue_cmd == "work":
            problem = config.synced_problem(config.DATA_DIR, m.db_path)
            if problem:
                print(problem, file=sys.stderr)
                return 2
            handlers = jobqueue.default_handlers(_client(), m, pilot)
            _print(jobqueue.run_worker(m.conn, handlers, a.max_jobs, wait=a.wait))
        else:
            _print(jobqueue.status_counts(m.conn))
    elif a.cmd == "revoke":
        from .ops import revoke
        if bool(a.recording_id) == a.denied:
            print("Give exactly one of --recording-id or --denied", file=sys.stderr)
            return 2
        from .rag.vector_index import LocalVectorIndex
        index = LocalVectorIndex(config.DATA_DIR / "index" / "minilm.sqlite")      # vectors only; no embedding model needed
        if a.denied:
            _print(revoke.revoke_denied(m, index, a.erase, a.confirm))
        else:
            _print(revoke.revoke_recording(m, index, a.recording_id, erase=a.erase, confirm=a.confirm))
    elif a.cmd == "recheck-sources":
        _print(inventory.recheck_sources(_client(), m, pilot))
    elif a.cmd == "transcribe":
        problem = config.synced_problem(config.DATA_DIR, m.db_path)
        if problem:
            print(problem, file=sys.stderr)
            return 2
        from .ingestion.asr import LocalTranscriber
        _print(batch.transcribe(m, pilot, a.snapshot, LocalTranscriber(pilot.asr_model)))
    elif a.cmd == "index":
        if a.from_jsonl:
            from .rag import export
            _print(export.build_index_from_jsonl(m, a.from_jsonl))
        else:
            _print(batch.reindex(m, pilot, a.snapshot))
    elif a.cmd == "export":
        problem = config.synced_problem(a.out)
        if problem:
            print(problem, file=sys.stderr)
            return 2
        from .rag import export
        _print(export.export_chunks_jsonl(m, a.out, config.gateway_env()["MEETING_ORG_ID"]))
    elif a.cmd in ("export-transcripts", "eval-template"):
        from .evaluation import labeling
        target = a.out_dir if a.cmd == "export-transcripts" else a.out
        target = target or str(config.DATA_DIR / "silver" / ("transcripts" if a.cmd == "export-transcripts" else "labeling")
                               / ("" if a.cmd == "export-transcripts" else "my_queries.json"))
        problem = config.synced_problem(target)            # these files contain real meeting text
        if problem:
            print(problem, file=sys.stderr)
            return 2
        _print(labeling.export_transcripts(m, target) if a.cmd == "export-transcripts"
               else labeling.write_template(m, target))
    elif a.cmd == "summarize":
        problem = config.synced_problem(config.DATA_DIR, m.db_path)            # the summary is meeting-derived text
        if problem:
            print(problem, file=sys.stderr)
            return 2
        import os
        from .llm import summarize
        if bool(a.recording_id) == bool(a.all):
            print("Give exactly one of --recording-id or --all", file=sys.stderr)
            return 2
        if a.all:
            ids = [r[0] for r in m.conn.execute("SELECT recording_id FROM transcripts WHERE is_current=1 ORDER BY recording_id")]
        else:
            ids = [r[0] for r in m.conn.execute("SELECT recording_id FROM transcripts WHERE is_current=1 AND "
                                                "(recording_id=? OR recording_id LIKE ?)", (a.recording_id, "%" + a.recording_id))]
            if len(ids) != 1:
                print(f"Expected exactly one recording with a transcript, found {len(ids)}", file=sys.stderr)
                return 2
        model = a.model or os.getenv("MEETING_LLM_MODEL") or summarize.DEFAULT_MODEL
        llm = summarize.LocalLLM(model, os.getenv("MEETING_LLM_URL", summarize.DEFAULT_URL))
        out_dir = config.DATA_DIR / "silver" / "summaries"
        out_dir.mkdir(parents=True, exist_ok=True)
        report = []
        for rid in ids:
            res = summarize.summarize_recording(m, rid, llm, model, a.force)
            path = out_dir / f"{rid[-8:]}.summary.txt"
            path.write_text(res["summary"] + "\n", encoding="utf-8")
            g = res["grounding"]
            report.append({"recording": "..." + rid[-8:], "cached": res["cached"], "llm_calls": res["llm_calls"],
                           "claims_checked": g["claims_checked"], "unsupported_count": g["unsupported_count"], "file": str(path)})
        _print(report)
    elif a.cmd == "purge":
        from .ops import purge
        m.close()                                         # release the database file before deleting it (Windows)
        try:
            _print(purge.purge(config.DATA_DIR, a.confirm_delete, a.include_other))
        except purge.PurgeRefused as exc:
            print(str(exc), file=sys.stderr)
            return 2
    elif a.cmd == "eval-add":
        from .evaluation import labeling
        target = a.file or str(config.DATA_DIR / "silver" / "labeling" / "my_queries.json")
        problem = config.synced_problem(target, m.db_path)          # the file receives phrases copied from real transcripts
        if problem:
            print(problem, file=sys.stderr)
            return 2
        pairs = [tuple(x.split("|", 1)) for x in a.relevant]
        if any(len(x) != 2 for x in pairs):
            print('--relevant must look like "A|exact words"', file=sys.stderr)
            return 2
        _print(labeling.add_query(m, target, a.query, pairs, a.abstain))
    elif a.cmd == "eval":
        from .evaluation import retrieval_eval
        from .rag.routing import RoutingError
        answer_fn = None
        if a.route and (a.mode != "hybrid" or a.route_top_k < 1):
            print("--route needs --mode hybrid and --route-top-k >= 1", file=sys.stderr)
            return 2
        route_k = a.route_top_k if a.route else None
        if a.mode == "hybrid":
            from .rag import evidence
            embedder, index = _dense_checked(m, a.model, a.chunker)
            reranker = _reranker() if a.rerank else None
            extra = {} if route_k is None else {"route_top_k": route_k}
            answer_fn = lambda question, k: evidence.answer(m.conn, index, embedder, question, top_k=k, reranker=reranker, **extra)  # noqa: E731
        try:
            _print(retrieval_eval.run(m.conn, a.queries, a.report, answer_fn=answer_fn, recording_k=a.recording_k,
                                      video_k=route_k))
        except RoutingError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    elif a.cmd == "embed":
        problem = config.synced_problem(config.DATA_DIR, m.db_path)           # vectors are derived from real meeting text
        if problem:
            print(problem, file=sys.stderr)
            return 2
        from .rag import indexing
        embedder, index = _dense(a.model)
        _print(indexing.build_index(m, embedder, index, target_tokens=a.target_tokens, chunk_strategy=a.chunker))
    elif a.cmd == "corpus":
        _print(_corpus_overview(m))
    elif a.cmd == "search":
        grouped_flags = a.recording_id or a.exclude_recording_id or a.origin or a.snapshot_label
        if grouped_flags and a.group_by != "recording":
            print("Filters (--recording-id, --exclude-recording-id, --origin, --snapshot-label) need --group-by recording",
                  file=sys.stderr)
            return 2
        from .rag.routing import RoutingError
        if a.route and (a.mode != "hybrid" or a.route_top_k < 1):
            print("--route needs --mode hybrid and --route-top-k >= 1", file=sys.stderr)
            return 2
        extra = {"route_top_k": a.route_top_k} if a.route else {}
        if a.group_by == "recording":
            from .rag import corpus
            embedder, index = _dense_checked(m, a.model, a.chunker) if a.mode == "hybrid" else (None, None)
            flt = corpus.CorpusFilters(tuple(a.recording_id), tuple(a.exclude_recording_id), a.origin, a.snapshot_label)
            try:
                _print(corpus.search_corpus(m.conn, index, embedder, a.question, a.mode, a.top_k or pilot.top_k, flt,
                                            **extra))
            except (corpus.CorpusError, RoutingError) as exc:
                print(str(exc), file=sys.stderr)
                return 2
        elif a.mode == "hybrid":
            from .rag import evidence
            embedder, index = _dense_checked(m, a.model, a.chunker)
            try:
                _print(evidence.answer(m.conn, index, embedder, a.question, top_k=a.top_k or pilot.top_k,
                                       reranker=_reranker() if a.rerank else None, **extra))
            except RoutingError as exc:
                print(str(exc), file=sys.stderr)
                return 2
        else:
            _print(rag.answer(m.conn, a.question, a.top_k or pilot.top_k))
    elif a.cmd == "query":
        from .rag import query_engine
        if a.out:
            problem = config.synced_problem(a.out)                  # the file holds meeting excerpts
            if problem:
                print(problem, file=sys.stderr)
                return 2
        embedder, index = _dense_checked(m, a.model) if a.mode == "hybrid" else (None, None)
        try:
            result = query_engine.run_query(m.conn, index, embedder, a.question, a.mode, a.top, a.per_video, a.since,
                                            a.until, a.last_days, a.latest)
        except query_engine.QueryError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if a.out:
            from pathlib import Path
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            _print({**query_engine.header(result), "out": a.out})
        elif a.format == "table":
            print(query_engine.format_table(result))
        else:
            _print(result)
    elif a.cmd == "records":
        return _records(a, m, pilot)
    elif a.cmd == "ingest-fixture":
        _print(ingest_fixture(m, FixtureSource(), pilot.chunk_words, pilot.overlap_words))
    return 0


if __name__ == "__main__":
    sys.exit(main())
