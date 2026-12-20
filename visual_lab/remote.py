"""Optional: let the Ask box query a deployed search API (apps/run_search_api.py) instead of the lab's own stores.

Set LAB_API_URL (https, or http on loopback) and LAB_API_KEY. Both stay on this server: the browser never sees the key.
The API answers from ITS OWN data; files uploaded to the lab are not sent to it."""
import os
from urllib.parse import urlsplit

import requests
from fastapi import HTTPException

TIMEOUT_S = 90                                  # a scaled-to-zero instance has to start and load the model
LOOPBACK = ("127.0.0.1", "localhost")


def base_url() -> str:
    """The configured address, or "" when unset or unsafe (the key must not travel in clear text)."""
    url = (os.getenv("LAB_API_URL") or "").strip().rstrip("/")
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.hostname or parts.scheme == "http" and parts.hostname in LOOPBACK:
        return url
    return ""


def search(question: str, top_k: int, mode: str) -> dict:
    url = base_url()
    if not url:
        raise HTTPException(503, "LAB_API_URL is not set (https, or http on this computer)")
    key = os.getenv("LAB_API_KEY") or ""
    try:
        with requests.Session() as session:
            r = session.post(f"{url}/search", json={"question": question, "top_k": top_k, "mode": mode},
                             headers={"Authorization": f"Bearer {key}"} if key else {},
                             timeout=TIMEOUT_S, allow_redirects=False)     # never resend the key elsewhere
        if r.status_code == 401:
            raise HTTPException(502, "The API rejected the key: check LAB_API_KEY in .env")
        if r.status_code != 200:
            raise HTTPException(502, f"The API answered HTTP {r.status_code}")
        return r.json()
    except (requests.RequestException, ValueError):
        raise HTTPException(502, "Could not reach the API") from None
