"""Live OSINT threat feed synchronization (OpenPhish + Tranco Top 100k)."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import zipfile
import requests

from src.config import PROJECT_ROOT
from src.security.url_safety import normalize_url, parse_url_parts
from src.storage.database import Database

FEEDS_DIR = PROJECT_ROOT / "data" / "feeds"
OPENPHISH_URL = "https://openphish.com/feed.txt"
TRANCO_ZIP_URL = "https://tranco-list.eu/top-1m.csv.zip"


def download_stream(url: str, dest: Path, timeout: int = 30) -> Path:
    """Download a remote file atomically using chunked streaming."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "PhishGuardML/1.0"}) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(65536):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)
    return dest


def fetch_openphish() -> list[str]:
    dest = FEEDS_DIR / "openphish_feed.txt"
    FEEDS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        resp = requests.get(OPENPHISH_URL, timeout=20, headers={"User-Agent": "PhishGuardML/1.0"})
        resp.raise_for_status()
        dest.write_text(resp.text, encoding="utf-8")
    except Exception:
        if not dest.exists():
            return []
    return [
        ln.strip()
        for ln in dest.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip().startswith("http")
    ]


def fetch_tranco(max_rows: int = 100000) -> list[tuple[str, str]]:
    zip_path = download_stream(TRANCO_ZIP_URL, FEEDS_DIR / "tranco_top1m.csv.zip", timeout=60)
    entries: list[tuple[str, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", errors="ignore"))
            for i, row in enumerate(reader):
                if i >= max_rows:
                    break
                if len(row) >= 2:
                    entries.append((row[1].strip().lower(), row[0].strip()))
    return entries


def sync_feeds_to_db(db: Database | None = None) -> dict[str, int]:
    """Populate SQLite threat_feed_cache with live OpenPhish & Tranco Top 100k."""
    database = db or Database()
    openphish_urls = fetch_openphish()
    phish_url_entries = [(normalize_url(u), "openphish_active") for u in openphish_urls]
    phish_dom_entries = list({
        (parse_url_parts(u).registered_domain, "openphish_host")
        for u in openphish_urls
        if parse_url_parts(u).registered_domain
    })
    tranco_entries = fetch_tranco(max_rows=100000)

    n_urls = database.replace_feed_entries("openphish", "url", phish_url_entries)
    n_doms = database.replace_feed_entries("openphish", "domain", phish_dom_entries)
    n_tranco = database.replace_feed_entries("tranco", "domain", tranco_entries)
    return {"openphish_urls": n_urls, "openphish_domains": n_doms, "tranco_domains": n_tranco}
