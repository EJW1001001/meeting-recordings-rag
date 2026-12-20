"""The optional "My API" path of the Ask box: address rules, key handling, errors. No network."""
import pytest
import requests
from fastapi import HTTPException

from visual_lab import remote


class Reply:
    def __init__(self, status=200, body=None):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


@pytest.mark.parametrize("url,ok", [("https://x.run.app/", True), ("http://127.0.0.1:8020", True),
                                    ("http://x.run.app", False), ("ftp://x", False), ("", False)])
def test_only_https_or_loopback(monkeypatch, url, ok):
    monkeypatch.setenv("LAB_API_URL", url)
    assert bool(remote.base_url()) is ok


def test_sends_key_without_following_redirects(monkeypatch):
    seen = {}

    def post(self, url, **kw):
        seen.update(kw, url=url)
        return Reply(body={"status": "PARTIAL", "evidence": []})

    monkeypatch.setenv("LAB_API_URL", "https://x.run.app")
    monkeypatch.setenv("LAB_API_KEY", "k")
    monkeypatch.setattr(requests.Session, "post", post)
    assert remote.search("q", 3, "hybrid")["status"] == "PARTIAL"
    assert seen["url"] == "https://x.run.app/search" and seen["headers"] == {"Authorization": "Bearer k"}
    assert seen["allow_redirects"] is False and seen["json"] == {"question": "q", "top_k": 3, "mode": "hybrid"}


@pytest.mark.parametrize("status", [401, 302, 500])
def test_api_errors_become_502_without_the_key(monkeypatch, status):
    monkeypatch.setenv("LAB_API_URL", "https://x.run.app")
    monkeypatch.setenv("LAB_API_KEY", "secret-value")
    monkeypatch.setattr(requests.Session, "post", lambda self, url, **kw: Reply(status))
    with pytest.raises(HTTPException) as e:
        remote.search("q", 3, "hybrid")
    assert e.value.status_code == 502 and "secret-value" not in e.value.detail
