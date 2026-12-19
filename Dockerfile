# Demo image of the search API (keyword mode, synthetic fixtures only), ready for Cloud Run.
# No embedding, speech or LLM models inside: that keeps the image small enough for a free tier.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src PORT=8080
WORKDIR /app

# only what keyword search needs, at the tested versions of requirements.lock
COPY requirements.lock ./
RUN pip install --no-cache-dir -c requirements.lock requests python-dotenv pyyaml numpy fastapi uvicorn

COPY src ./src
COPY apps/run_search_api.py ./apps/
COPY config ./config
COPY sql ./sql
COPY fixtures/transcripts ./fixtures/transcripts

# build the demo database from the synthetic transcripts, then drop root
RUN python -m meeting_rag.cli ingest-fixture \
    && useradd --create-home app && chown -R app /app/.private_data
USER app

# refuses to start without a key: every route except /health then needs "Authorization: Bearer <key>"
CMD ["sh", "-c", ": \"${MEETING_API_KEY:?set MEETING_API_KEY}\"; exec uvicorn run_search_api:build_app --factory --app-dir apps --host 0.0.0.0 --port \"$PORT\""]
