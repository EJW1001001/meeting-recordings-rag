"""Platform Video Knowledge Base POC - Meeting batch-to-RAG pilot.

Layers (a layer only imports the ones listed before it; enforced by tests/test_architecture.py, see docs/architecture.md):
core -> connectors, storage -> rag -> evaluation, llm, ops -> ingestion -> cli / api.  asr_lab/ is a self-contained plug-in.
"""
