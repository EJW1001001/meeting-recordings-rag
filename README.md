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

Requires Python 3.12+. Commands for Linux/macOS (bash); on Windows PowerShell use
`.venv\Scripts\activate` and `$env:PYTHONPATH = "src"`.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt   # or requirements.lock for the exact tested versions
python -m pytest -q                         # offline tests, synthetic fixtures, no credentials needed
export PYTHONPATH=src
python -m meeting_rag.cli --help
python apps/run_search_api.py               # /health and /search on 127.0.0.1:8020
python -m visual_lab                        # optional UI on 127.0.0.1:8030
```

Configuration comes from environment variables or a `.env` file that is never committed.
Copy [`.env.example`](.env.example) to `.env` and fill in only what you use. A live
recordings API needs `MEETING_GATEWAY_URL`, `OAUTH_DOMAIN`, `OAUTH_AUDIENCE`,
`OAUTH_CLIENT_ID`, `OAUTH_CLIENT_SECRET` and `MEETING_ORG_ID`; keep
`MEETING_LOCAL_DATA_DIR` outside cloud-synced folders. Embedding and speech models are
downloaded on first use. Caps and policies (download limits, chunking, API field
mapping) live in `config/pilot.yaml`.

### Plugging in your recordings platform

The pipeline only talks to the `RecordingProvider` protocol in
[`src/meeting_rag/connectors/base.py`](src/meeting_rag/connectors/base.py): list recordings, list meetings
(titles), fetch a native transcript, download a byte range of the video. Two adapters ship with it:
`media_gateway` (a generic HTTP API behind an OAuth 2.0 client-credentials token from any identity provider)
and `fixture` (offline, synthetic). If your platform's JSON uses other field names, change `gateway_mapping` in
`config/pilot.yaml`; if its API is different, write a small adapter with the same four methods.

## Layout

| Folder | Content |
|---|---|
| `src/meeting_rag/` | `core`, `connectors`, `storage`, `ingestion`, `rag`, `evaluation`, `llm`, `ops`, `asr_lab`, CLI and API |
| `sql/` | Database schema |
| `config/` | Limits, chunking policy and API field mapping |
| `scripts/` | Evaluation and retrieval experiments |
| `visual_lab/` | Optional demo UI |
| `fixtures/`, `tests/` | Synthetic data and tests |

## Docker and Cloud Run

The image serves the search API with hybrid search (BM25 + MiniLM) over the synthetic fixtures. It holds no real data
and it does not start without `MEETING_API_KEY`.

```bash
docker build -t meeting-rag .
docker run --rm -p 8080:8080 -e MEETING_API_KEY=change-me meeting-rag
curl http://127.0.0.1:8080/health
curl -H "Authorization: Bearer change-me" -H "Content-Type: application/json" \
     -d '{"question": "who has to authorise a price reduction", "mode": "hybrid"}' http://127.0.0.1:8080/search
```

Cloud Run builds from the same Dockerfile. Keep the key in Secret Manager (here as a secret named `meeting-api-key`):

```bash
gcloud run deploy meeting-rag --source . --region us-central1 --max-instances 1 --memory 1Gi \
  --allow-unauthenticated --set-secrets MEETING_API_KEY=meeting-api-key:latest
```

The database is rebuilt into the image on every build; anything written at run time is lost when the instance stops.

To ask a deployed API from the visual lab, put `LAB_API_URL` and `LAB_API_KEY` in `.env` and pick "My API" next to the
question box. With it selected, the transcript of each processed file (never the media) and any pasted text are sent to
`POST /transcripts`, which chunks and embeds them. The demo stores them inside the instance, so they are lost when it
stops; run with `--max-instances 1`. The API reranks results with a cross-encoder before the local model writes the answer.

## Limitations

English only, one tenant, no timestamps in native transcripts, cloud storage is a stub, evidence thresholds are provisional.
