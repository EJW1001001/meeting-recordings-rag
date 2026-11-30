import pytest


@pytest.fixture(autouse=True)
def _no_synced_folder_opt_in(monkeypatch):
    """The owner's .env may allow a synced data folder; the tests check the default (refuse it)."""
    monkeypatch.delenv("MEETING_ALLOW_SYNCED_DIR", raising=False)
