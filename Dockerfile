# Demo image of the search API (hybrid search, synthetic fixtures only), ready for Cloud Run.
# Hybrid search: MiniLM (CPU) and the vector index are baked in at build time, nothing is downloaded at start.
# No speech or LLM models. Give it 1 GiB of memory on Cloud Run (about 400 MB used in a local test).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src PORT=8080 \
    HF_HOME=/app/models MEETING_EMBEDDER=minilm MEETING_INDEX_PATH=/app/.private_data/index/minilm.sqlite MEETING_RERANKER=1
WORKDIR /app

# only what hybrid search needs, at the tested versions of requirements.lock; CPU-only torch (much smaller)
COPY requirements.lock ./
RUN pip install --no-cache-dir -c requirements.lock torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -c requirements.lock sentence-transformers requests python-dotenv pyyaml numpy fastapi uvicorn

COPY src ./src
COPY apps/run_search_api.py ./apps/
COPY config ./config
COPY sql ./sql
COPY fixtures/transcripts ./fixtures/transcripts

# build the demo database and vectors from the synthetic transcripts, then drop root
RUN python -m meeting_rag.cli ingest-fixture \
    && python -m meeting_rag.cli embed --model minilm \
    && python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')" \
    && useradd --create-home app && chown -R app /app/.private_data
USER app
ENV HF_HUB_OFFLINE=1

# refuses to start without a key: every route except /health then needs "Authorization: Bearer <key>"
CMD ["sh", "-c", ": \"${MEETING_API_KEY:?set MEETING_API_KEY}\"; exec uvicorn run_search_api:build_app --factory --app-dir apps --host 0.0.0.0 --port \"$PORT\""]
