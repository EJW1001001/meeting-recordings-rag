# Meeting Recordings RAG

A local-first proof of concept that turns meeting recordings into searchable, cited knowledge: it ingests recordings, gets a transcript (native first, local speech-to-text as fallback), indexes it and answers questions with evidence.

> Portfolio version of a project built during an internship. Company documents, data, credentials and third-party code are not included, and internal names were replaced. All fixtures are synthetic. It was not run in production.

## What it does

```mermaid
flowchart LR
  A[Recordings API<br/>OAuth client credentials] --> B[Ingestion<br/>resumable ranged downloads]
  B --> C{Native transcript?}
  C -- yes --> E[Chunking<br/>token aware]
  C -- no --> D[Local Whisper] --> E
  E --> F[(SQLite + FTS5)]
  E --> G[(Vector index<br/>MiniLM)]
  F --> H[Hybrid search<br/>evidence thresholds]
  G --> H
  H --> I[Search API / CLI]
  H --> J[Local LLM<br/>summaries and short answers]
```

- **Ingestion:** inventory snapshots, 4 MiB ranged downloads that resume, integrity checks, quarantine, idempotent re-runs, a daily job with a lock and run records.
- **Retrieval:** token-aware chunks (200 tokens), BM25 (SQLite FTS5) plus dense vectors, neighbour chunks, per-video diversification for cross-meeting questions, and "found / partial / not found" evidence statuses.
- **LLM:** optional and local only (Ollama), with a grounding check on summaries.
- **Safety:** no secrets in files or logs, loopback-only services, refusal to write content into cloud-synced folders unless explicitly allowed.
- **Visual lab:** an optional web UI to try the pipeline and compare experiments.

## Stack

Python 3.12, FastAPI, SQLite (FTS5), sentence-transformers (MiniLM), faster-whisper, imageio-ffmpeg, Ollama, pytest. Pinecone is an optional adapter, intended for synthetic data.

## Results

Small corpus (13 videos, 327 chunks), questions labelled by one person, so treat the numbers as exploratory.

| Measure | Result |
|---|---|
| Hybrid recall@5 / MRR on a held-out question set | 0.86 / 0.75 |
| False certainty on that set | 0.07 |
| Cross-meeting coverage@10, before and after per-video diversification (20 questions) | 0.69 to 0.84 |
| Per-video summary vectors on top of that | no gain, rejected |

## Run

```powershell
python -m pip install -r requirements.txt
python -m pytest -q                      # offline tests, synthetic fixtures
$env:PYTHONPATH = "src"
python -m meeting_rag.cli --help
python apps/run_search_api.py            # /health and /search on 127.0.0.1:8020
python -m visual_lab                     # optional UI on 127.0.0.1:8030
```

Using a live recordings API needs these environment variables (in a `.env` file that is never committed): `MEETING_GATEWAY_URL`, `OAUTH_DOMAIN`, `OAUTH_AUDIENCE`, `OAUTH_CLIENT_ID`, `OAUTH_CLIENT_SECRET`, `MEETING_ORG_ID`, `MEETING_LOCAL_DATA_DIR`. Embedding and speech models are downloaded on first use.

## Layout

| Folder | Content |
|---|---|
| `src/meeting_rag/` | `core`, `connectors`, `storage`, `ingestion`, `rag`, `evaluation`, `llm`, `ops`, `asr_lab`, CLI and API |
| `sql/` | Database schema |
| `config/` | Limits, chunking policy and API field mapping |
| `scripts/` | Evaluation and retrieval experiments |
| `visual_lab/` | Optional demo UI |
| `fixtures/`, `tests/` | Synthetic data and tests |

## Limitations

English only, one tenant, no timestamps in native transcripts, cloud storage is a stub, evidence thresholds are provisional.
