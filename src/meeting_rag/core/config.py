"""Pilot settings. Secrets and endpoints come ONLY from environment variables (.env, never committed);
caps and policies come from config/pilot.yaml. Everything is validated up front (fail fast)."""
import os
import re
from dataclasses import dataclass, fields
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]          # project root (platform-video-knowledge-poc)
load_dotenv(ROOT / ".env")

MIB = 1024 * 1024
MAX_RANGE_BYTES = 4 * MIB                            # gateway hard limit per video request
UNKNOWN = "UNKNOWN"
MAX_PACING_SECONDS = 15


def validate_transfer(chunk_kib, pacing_seconds):
    """`ingest --chunk-kib` (1..4096, the 4 MiB hard cap stays) and `--pacing-seconds` (0..15). Returns the pair."""
    if isinstance(chunk_kib, bool) or not isinstance(chunk_kib, int) or not 1 <= chunk_kib <= MAX_RANGE_BYTES // 1024:
        raise ValueError("chunk_kib must be an integer between 1 and 4096")
    if isinstance(pacing_seconds, bool) or not isinstance(pacing_seconds, (int, float))             or not 0 <= pacing_seconds <= MAX_PACING_SECONDS:
        raise ValueError("pacing_seconds must be a number between 0 and 15")
    return chunk_kib, pacing_seconds

DATA_DIR = Path(os.getenv("MEETING_LOCAL_DATA_DIR") or os.getenv("PRIVATE_DATA_DIR") or ROOT / ".private_data")  # empty = default
DB_PATH = Path(os.getenv("PILOT_DB_PATH") or DATA_DIR / "state" / "meeting_rag.sqlite")
SQL_DIR = ROOT / "sql"
FIXTURES_DIR = ROOT / "fixtures"
REPORTS_DIR = ROOT / "reports"

# pilot specification section 2.3 names. There is NO media key and NO per-recording allowlist (retired by WP3).
GATEWAY_ENV = ("MEETING_GATEWAY_URL", "OAUTH_DOMAIN", "OAUTH_AUDIENCE", "OAUTH_CLIENT_ID", "OAUTH_CLIENT_SECRET",
               "MEETING_ORG_ID")
_LEGACY = {"OAUTH_AUDIENCE": ("MEETING_AUTH_AUDIENCE",), "OAUTH_CLIENT_ID": ("MEETING_CLIENT_ID",),
           "OAUTH_CLIENT_SECRET": ("MEETING_CLIENT_SECRET",)}     # first-draft names, still accepted
SYNCED_FOLDER_MARKERS = ("onedrive", "dropbox", "google drive", "googledrive", "icloud")
SYNCED_FOLDER_NAMES = ("box", "mega", "pcloud", "pcloud drive", "sync", "tresorit")      # too short to match as a substring


class ConfigError(ValueError):
    """Invalid or missing configuration. Messages name variables, never their values."""


@dataclass(frozen=True)
class Pilot:
    inventory_limit: int
    selection: str
    mode: str
    max_single_video_mib: int
    max_total_download_mib: int
    download_request_mib: int
    size_probe_bytes: int
    network_buffer_kib: int
    parallel_downloads: int
    retry_limit: int
    native_transcript_first: bool
    asr_if_native_unavailable: bool
    asr_model: str
    asr_device: str
    asr_compute_type: str
    chunk_words: int
    overlap_words: int
    top_k: int
    retrieval: str
    external_llm_enabled: bool
    transcript_missing_http: object   # HTTP status that means 'no native transcript'; UNKNOWN until observed
    gateway_mapping: dict

    @property
    def download_request_bytes(self) -> int:
        return self.download_request_mib * MIB

    def unknown_mappings(self) -> list:
        return [k for k, v in self.gateway_mapping.items() if v in (None, "", UNKNOWN)]


def load_pilot(path: Path = ROOT / "config" / "pilot.yaml") -> Pilot:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    values = dict(raw.get("pilot") or {}, gateway_mapping=raw.get("gateway_mapping") or {})
    missing = [f.name for f in fields(Pilot) if f.name not in values]
    if missing:
        raise ConfigError(f"pilot.yaml is missing: {', '.join(missing)}")
    pilot = Pilot(**{f.name: values[f.name] for f in fields(Pilot)})
    _validate(pilot)
    return pilot


def _validate(p: Pilot) -> None:
    if not 0 < p.download_request_bytes <= MAX_RANGE_BYTES:
        raise ConfigError("download_request_mib must be between 1 and 4 (WP2 hard limit)")
    if not 1 <= p.size_probe_bytes <= p.download_request_bytes:
        raise ConfigError("size_probe_bytes must be between 1 and the range limit")
    if not 0 <= p.overlap_words < p.chunk_words:
        raise ConfigError("overlap_words must be >= 0 and smaller than chunk_words")
    if p.parallel_downloads != 1:
        raise ConfigError("parallel_downloads must stay 1 in the pilot")
    if not 1 <= p.top_k <= 20:
        raise ConfigError("top_k must be between 1 and 20")
    if p.inventory_limit < 1 or p.retry_limit < 0:
        raise ConfigError("inventory_limit must be >= 1 and retry_limit >= 0")
    if p.max_single_video_mib > p.max_total_download_mib:
        raise ConfigError("max_single_video_mib cannot exceed max_total_download_mib")
    if p.external_llm_enabled:
        raise ConfigError("external_llm_enabled must stay false (no third-party content transfer)")
    if p.mode != "approved_only":
        raise ConfigError("mode must be approved_only")


def _env(name: str) -> str:
    for candidate in (name, *_LEGACY.get(name, ())):
        if os.getenv(candidate):
            return os.environ[candidate]
    if name == "OAUTH_DOMAIN" and os.getenv("MEETING_AUTH_TOKEN_URL"):     # first-draft: full token URL
        from urllib.parse import urlparse
        return urlparse(os.environ["MEETING_AUTH_TOKEN_URL"]).netloc
    return ""


def gateway_env() -> dict:
    """Gateway settings from the environment. Raises ConfigError naming the missing variables."""
    values = {n: _env(n) for n in GATEWAY_ENV}
    missing = [n for n, v in values.items() if not v]
    if missing:
        raise ConfigError(f"Missing environment variables: {', '.join(missing)}")
    if not values["MEETING_GATEWAY_URL"].lower().startswith("https://"):
        raise ConfigError("MEETING_GATEWAY_URL must use https (the JWT would travel in clear text)")
    if not re.fullmatch(r"[A-Za-z0-9.-]+", values["OAUTH_DOMAIN"]):
        raise ConfigError("OAUTH_DOMAIN must be a bare host name (no scheme, path or spaces)")
    return values


def env_presence() -> dict:
    """Which gateway variables are set (True/False) - safe to print."""
    return {n: bool(_env(n)) for n in GATEWAY_ENV}


def synced_problem(*paths) -> str | None:
    """First problem among the given paths (data dir, database, output files): real meeting content must not be
    written inside a cloud-synced folder."""
    for p in paths:
        problem = private_dir_problem(Path(p))
        if problem:
            return problem
    return None


def private_dir_problem(path: Path = DATA_DIR) -> str | None:
    """Real meeting media/transcripts must not live in a cloud-synced or shared folder."""
    if os.getenv("MEETING_ALLOW_SYNCED_DIR") == "1":   # explicit opt-in by the owner: the folder is uploaded to the cloud
        return None
    lowered = str(Path(path).resolve()).lower()
    parts = [p.lower() for p in Path(path).resolve().parts]
    hit = next((m for m in SYNCED_FOLDER_MARKERS if m in lowered), None) or next(
        (m for m in SYNCED_FOLDER_NAMES if any(p == m or p.startswith(m + " ") or p.startswith(m + " - ") for p in parts)), None)
    if hit:
        return (f"the data dir is inside a synced folder ({hit}); set MEETING_LOCAL_DATA_DIR to a local, "
                "encrypted, non-synced path before any live media or transcript ingest")
    return None
