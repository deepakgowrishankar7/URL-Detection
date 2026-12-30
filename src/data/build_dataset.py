"""Data curation, bias-mitigation, and domain-grouped splitting pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import random
import re
import zipfile
import pandas as pd
import requests

from src.config import PROJECT_ROOT
from src.security.url_safety import normalize_url, parse_url_parts
from src.storage.database import Database


RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEEDS_DIR = PROJECT_ROOT / "data" / "feeds"

OPENPHISH_URL = "https://openphish.com/feed.txt"
TRANCO_ZIP_URL = "https://tranco-list.eu/top-1m.csv.zip"
HF_MITAKE_URL = "https://huggingface.co/datasets/Mitake/PhishingURLsANDBenignURLs/resolve/main/PhishBenignDataset.csv"
HF_EALVARADOB_URL = "https://huggingface.co/datasets/ealvaradob/phishing-dataset/resolve/main/urls.json"
HF_PIROCHETO_TRAIN = "https://huggingface.co/datasets/pirocheto/phishing-url/resolve/main/data/train.parquet"
HF_PIROCHETO_TEST = "https://huggingface.co/datasets/pirocheto/phishing-url/resolve/main/data/test.parquet"
COMMON_CRAWL_CDX = "https://index.commoncrawl.org/CC-MAIN-2026-51-index"

# Diverse legitimate seed domains queried in Common Crawl CDX for realistic deep benign URLs
CC_BENIGN_SEEDS = [
    "github.com", "stackoverflow.com", "docs.python.org", "wikipedia.org",
    "developer.mozilla.org", "learn.microsoft.com", "support.google.com",
    "aws.amazon.com", "cloud.google.com", "medium.com", "bbc.com", "reuters.com",
    "nytimes.com", "pypi.org", "npmjs.com", "apache.org", "mit.edu", "stanford.edu",
    "nptel.ac.in", "iitb.ac.in", "rbi.org.in", "incometax.gov.in", "sbi.co.in",
    "hdfcbank.com", "icicibank.com", "paypal.com", "stripe.com", "razorpay.com",
    "shopify.com", "dropbox.com", "adobe.com", "atlassian.com", "zoom.us",
    "coursera.org", "edx.org", "kaggle.com", "huggingface.co", "arxiv.org",
    "who.int", "nasa.gov", "europa.eu", "gov.uk", "flipkart.com", "amazon.in",
]

HARD_NEGATIVE_BENIGN_URLS = [
    "https://accounts.google.com/v3/signin/identifier?continue=https%3A%2F%2Fmail.google.com%2Fmail%2F&service=mail&flowName=GlifWebSignIn",
    "https://login.microsoftonline.com/common/oauth2/v2.0/authorize?client_id=4345a7b9-9a63-4910-a426-35363201d503&response_type=code&redirect_uri=https%3A%2F%2Fwww.office.com%2Flandingv2",
    "https://www.paypal.com/signin?returnUri=https%3A%2F%2Fwww.paypal.com%2Fmyaccount%2Fsummary",
    "https://retail.onlinesbi.sbi/retail/login.htm",
    "https://netbanking.hdfcbank.com/netbanking/",
    "https://infinity.icicibank.com/corp/AuthenticationController?FORMSGROUP_ID__=AuthenticationFG",
    "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit?usp=sharing",
    "https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py",
    "https://huggingface.co/datasets/semihGuner2002/PhishingURLsDataset/tree/main/data",
    "https://www.amazon.in/gp/css/order-history?ref_=nav_orders_first",
    "https://paytm.com/recharge-bill-payment/electricity-bill-payment",
    "https://www.incometax.gov.in/iec/foportal/",
    "https://myaadhaar.uidai.gov.in/",
    "https://bit.ly/3xExampleShort",
    "https://lnkd.in/d8kExample",
    "https://raw.githubusercontent.com/plotly/plotly.js/master/package.json",
    "https://console.aws.amazon.com/s3/buckets?region=ap-south-1",
    "https://dashboard.stripe.com/login?redirect=%2Fpayments",
    "https://auth.docker.com/u/login/identifier?state=hKFo2SB",
    "https://appleid.apple.com/auth/authorize?client_id=com.apple.account&response_type=code",
]


def _download_file(url: str, dest: Path, timeout: int = 30) -> Path:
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
    lines = [ln.strip() for ln in dest.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().startswith("http")]
    return lines


def fetch_tranco(max_rows: int = 100000) -> list[tuple[str, str]]:
    zip_path = _download_file(TRANCO_ZIP_URL, FEEDS_DIR / "tranco_top1m.csv.zip", timeout=60)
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


def load_hf_mitake(max_rows: int = 100000, seed: int = 42) -> pd.DataFrame:
    csv_path = _download_file(HF_MITAKE_URL, RAW_DIR / "hf_mitake.csv", timeout=45)
    df = pd.read_csv(csv_path)
    out = pd.DataFrame({
        "url": df["url"].astype(str),
        "y": (df["label"].astype(int) == 1).astype(int),
        "source": "hf_mitake",
    })
    if len(out) > max_rows:
        half = max_rows // 2
        b = out[out["y"] == 0].sample(n=min(half, int((out["y"] == 0).sum())), random_state=seed)
        p = out[out["y"] == 1].sample(n=min(half, int((out["y"] == 1).sum())), random_state=seed)
        out = pd.concat([b, p], ignore_index=True)
    return out


def load_hf_ealvaradob(max_rows: int = 100000, seed: int = 42) -> pd.DataFrame:
    json_path = _download_file(HF_EALVARADOB_URL, RAW_DIR / "hf_ealvaradob_urls.json", timeout=45)
    df = pd.read_json(json_path)
    out = pd.DataFrame({
        "url": df["text"].astype(str),
        "y": (df["label"].astype(int) == 1).astype(int),
        "source": "hf_ealvaradob",
    })
    if len(out) > max_rows:
        half = max_rows // 2
        b = out[out["y"] == 0].sample(n=min(half, int((out["y"] == 0).sum())), random_state=seed)
        p = out[out["y"] == 1].sample(n=min(half, int((out["y"] == 1).sum())), random_state=seed)
        out = pd.concat([b, p], ignore_index=True)
    return out


def load_hf_pirocheto() -> pd.DataFrame:
    tr_path = _download_file(HF_PIROCHETO_TRAIN, RAW_DIR / "hf_pirocheto_train.parquet", timeout=30)
    te_path = _download_file(HF_PIROCHETO_TEST, RAW_DIR / "hf_pirocheto_test.parquet", timeout=30)
    df = pd.concat([pd.read_parquet(tr_path), pd.read_parquet(te_path)], ignore_index=True)
    out = pd.DataFrame({
        "url": df["url"].astype(str),
        "y": (df["status"].astype(str).str.lower().str.strip() == "phishing").astype(int),
        "source": "hf_pirocheto",
    })
    return out


def fetch_live_benign_2026(max_urls: int = 400) -> list[str]:
    """Harvest real, deep-path 2026 HTTPS benign URLs from public Wikipedia/RSS/Sitemap feeds."""
    cache_file = RAW_DIR / "live_benign_2026.txt"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if cache_file.exists() and cache_file.stat().st_size > 2000:
        return [ln.strip() for ln in cache_file.read_text(encoding="utf-8").splitlines() if ln.strip()][:max_urls]

    urls: list[str] = []

    # 1. Wikipedia API random articles (diverse multi-topic deep HTTPS paths)
    for _ in range(3):
        try:
            r = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={"action": "query", "list": "random", "rnnamespace": 0, "rnlimit": 50, "format": "json"},
                timeout=8,
                headers={"User-Agent": "PhishGuardML/1.0"},
            )
            if r.status_code == 200:
                for item in r.json().get("query", {}).get("random", []):
                    title = item.get("title", "").replace(" ", "_")
                    if title:
                        urls.append(f"https://en.wikipedia.org/wiki/{title}")
        except Exception:
            pass

    # 2. Public XML RSS / Atom / Sitemap feeds across tech, news, docs, and open-source
    feed_sources = [
        "https://pypi.org/rss/updates.xml",
        "https://github.blog/feed/",
        "https://blog.python.org/feeds/posts/default",
        "https://feeds.bbci.co.uk/news/technology/rss.xml",
        "https://hnrss.org/frontpage",
        "https://stackoverflow.blog/feed/",
        "https://scikit-learn.org/stable/sitemap.xml",
        "https://flask.palletsprojects.com/en/stable/sitemap.xml",
        "https://docs.python.org/3/sitemap.xml",
    ]
    loc_re = re.compile(r"<(?:loc|link)>([^<\s]+)</(?:loc|link)>", re.IGNORECASE)
    href_re = re.compile(r'<link[^>]+href=["\'](https://[^"\']+)["\']', re.IGNORECASE)

    def _fetch_feed(feed_url: str) -> list[str]:
        found: list[str] = []
        try:
            resp = requests.get(feed_url, timeout=8, headers={"User-Agent": "PhishGuardML/1.0"})
            if resp.status_code != 200:
                return []
            text = resp.text[:400000]
            for cand in loc_re.findall(text) + href_re.findall(text):
                if cand.startswith("https://") and len(cand) <= 220:
                    found.append(cand.strip())
        except Exception:
            return []
        return found[:55]

    with ThreadPoolExecutor(max_workers=6) as pool:
        for batch in pool.map(_fetch_feed, feed_sources):
            urls.extend(batch)

    deduped = list(dict.fromkeys(urls))[:max_urls]
    if deduped:
        cache_file.write_text("\n".join(deduped), encoding="utf-8")
    return deduped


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


def build_curated_dataset(
    max_total_rows: int = 80000,
    max_per_domain: int = 12,
    seed: int = 42,
) -> dict:
    """
    Assemble a balanced, representation-matched, domain-disjoint dataset:
    - train.parquet
    - val.parquet
    - test_grouped.parquet (unseen registered domains)
    - test_blind_2026.parquet (cross-source live 2026 OpenPhish + CommonCrawl + Hard Negatives)
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    frames: list[pd.DataFrame] = []
    for loader in (load_hf_mitake, load_hf_ealvaradob, load_hf_pirocheto):
        try:
            frames.append(loader())
        except Exception as exc:
            print(f"[warn] dataset loader {loader.__name__} failed: {exc}")

    if not frames:
        raise RuntimeError("No base dataset could be loaded.")

    raw_df = pd.concat(frames, ignore_index=True)
    raw_df["url"] = raw_df["url"].astype(str).str.strip()
    raw_df = raw_df[raw_df["url"].str.len().between(10, 400)].copy()

    # Parse and canonicalize
    normalized_urls: list[str] = []
    reg_domains: list[str] = []
    has_deep_path: list[bool] = []
    is_https_list: list[bool] = []

    for u in raw_df["url"]:
        parts = parse_url_parts(u)
        normalized_urls.append(parts.normalized_url)
        reg_domains.append(parts.registered_domain or parts.hostname)
        has_deep_path.append(len(parts.path.strip("/")) > 0 or len(parts.query) > 0)
        is_https_list.append(parts.scheme == "https")

    raw_df["normalized_url"] = normalized_urls
    raw_df["registered_domain"] = reg_domains
    raw_df["has_deep_path"] = has_deep_path
    raw_df["is_https"] = is_https_list
    raw_df = raw_df[raw_df["registered_domain"].str.len() > 2].copy()

    # Deduplicate exact normalized URLs (drop conflicting labels if any)
    raw_df = raw_df.drop_duplicates(subset=["normalized_url"]).copy()

    # Mitigate homepage-string shortcut bias:
    # Cap bare root benign URLs (e.g. PhiUSIIL https://www.domain/) so benign URLs match deep-path distribution.
    benign_df = raw_df[raw_df["y"] == 0].copy()
    phish_df = raw_df[raw_df["y"] == 1].copy()

    benign_deep = benign_df[benign_df["has_deep_path"]]
    benign_bare = benign_df[~benign_df["has_deep_path"]]
    phish_bare_ratio = float((~phish_df["has_deep_path"]).mean()) if len(phish_df) else 0.15

    # Match bare-homepage ratio in benign to realistic web + phishing distribution (~20% max)
    target_bare_benign = min(len(benign_bare), int(len(benign_deep) * max(phish_bare_ratio, 0.20) / 0.80))
    if target_bare_benign > 0 and len(benign_bare) > target_bare_benign:
        benign_bare = benign_bare.sample(n=target_bare_benign, random_state=seed)
    benign_balanced = pd.concat([benign_deep, benign_bare], ignore_index=True)

    # Cap per-domain concentration so single mega-domains do not dominate
    benign_balanced = benign_balanced.sample(frac=1.0, random_state=seed).groupby("registered_domain", group_keys=False).head(max_per_domain)
    phish_balanced = phish_df.sample(frac=1.0, random_state=seed).groupby("registered_domain", group_keys=False).head(max_per_domain)

    # Target 50/50 class balance up to max_total_rows
    half = min(max_total_rows // 2, len(benign_balanced), len(phish_balanced))
    benign_sample = benign_balanced.sample(n=half, random_state=seed)
    phish_sample = phish_balanced.sample(n=half, random_state=seed)

    # Add 2026 live benign deep-path URLs & Hard Negatives (partition domains cleanly between main & blind)
    cc_urls = fetch_live_benign_2026(max_urls=450)
    cc_rows = []
    for u in cc_urls:
        p = parse_url_parts(u)
        if p.registered_domain:
            cc_rows.append({
                "url": u,
                "y": 0,
                "source": "live_benign_2026",
                "normalized_url": p.normalized_url,
                "registered_domain": p.registered_domain,
                "has_deep_path": len(p.path.strip("/")) > 0 or len(p.query) > 0,
                "is_https": p.scheme == "https",
            })
    cc_df = pd.DataFrame(cc_rows).drop_duplicates(subset=["normalized_url"]) if cc_rows else pd.DataFrame(columns=benign_sample.columns)

    # Build 2026 blind cross-source holdout: OpenPhish live URLs + CC 2026 + Hard Negatives
    openphish_urls = fetch_openphish()
    op_rows = []
    for u in openphish_urls:
        p = parse_url_parts(u)
        if p.registered_domain:
            op_rows.append({
                "url": u,
                "y": 1,
                "source": "openphish_2026",
                "normalized_url": p.normalized_url,
                "registered_domain": p.registered_domain,
                "has_deep_path": len(p.path.strip("/")) > 0 or len(p.query) > 0,
                "is_https": p.scheme == "https",
            })
    op_df = pd.DataFrame(op_rows).drop_duplicates(subset=["normalized_url"]) if op_rows else pd.DataFrame(columns=phish_sample.columns)

    # Hold out OpenPhish domains completely from train/val/test_grouped
    blind_phish_domains = set(op_df["registered_domain"].unique()) if len(op_df) else set()
    # Partition CC domains cleanly: 60% into train/val/test, 40% into blind 2026 holdout
    cc_domains = sorted(cc_df["registered_domain"].unique()) if len(cc_df) else []
    rng.shuffle(cc_domains)
    split_idx = int(len(cc_domains) * 0.6)
    cc_train_domains = set(cc_domains[:split_idx])
    cc_blind_domains = set(cc_domains[split_idx:])

    hard_neg_rows = []
    for u in HARD_NEGATIVE_BENIGN_URLS:
        p = parse_url_parts(u)
        hard_neg_rows.append({
            "url": u,
            "y": 0,
            "source": "hard_negative",
            "normalized_url": p.normalized_url,
            "registered_domain": p.registered_domain,
            "has_deep_path": True,
            "is_https": p.scheme == "https",
        })
    hard_df = pd.DataFrame(hard_neg_rows)

    main_df = pd.concat([
        benign_sample,
        phish_sample,
        cc_df[cc_df["registered_domain"].isin(cc_train_domains)] if len(cc_df) else cc_df,
        hard_df.iloc[:10],
    ], ignore_index=True)

    # Remove any URLs whose registered_domain collides with blind OpenPhish or blind CC holdout
    reserved_blind_domains = blind_phish_domains | cc_blind_domains
    main_df = main_df[~main_df["registered_domain"].isin(reserved_blind_domains)].copy()
    main_df = main_df.drop_duplicates(subset=["normalized_url"]).reset_index(drop=True)

    # Domain-grouped 64% train / 16% val / 20% test split
    unique_domains = main_df["registered_domain"].unique().tolist()
    domain_y = main_df.groupby("registered_domain")["y"].mean().round().astype(int).to_dict()
    pos_doms = [d for d in unique_domains if domain_y[d] == 1]
    neg_doms = [d for d in unique_domains if domain_y[d] == 0]
    rng.shuffle(pos_doms)
    rng.shuffle(neg_doms)

    def _split_domains(doms: list[str]) -> tuple[set[str], set[str], set[str]]:
        n = len(doms)
        n_train = int(n * 0.64)
        n_val = int(n * 0.16)
        return set(doms[:n_train]), set(doms[n_train:n_train + n_val]), set(doms[n_train + n_val:])

    p_tr, p_va, p_te = _split_domains(pos_doms)
    n_tr, n_va, n_te = _split_domains(neg_doms)
    train_doms = p_tr | n_tr
    val_doms = p_va | n_va
    test_doms = p_te | n_te

    # Assert zero domain leakage
    assert not (train_doms & val_doms)
    assert not (train_doms & test_doms)
    assert not (val_doms & test_doms)

    train_df = main_df[main_df["registered_domain"].isin(train_doms)].reset_index(drop=True)
    val_df = main_df[main_df["registered_domain"].isin(val_doms)].reset_index(drop=True)
    test_df = main_df[main_df["registered_domain"].isin(test_doms)].reset_index(drop=True)

    cc_blind_df = cc_df[cc_df["registered_domain"].isin(cc_blind_domains)] if len(cc_df) else cc_df
    blind_df = pd.concat([op_df, cc_blind_df, hard_df.iloc[10:]], ignore_index=True).drop_duplicates(subset=["normalized_url"]).reset_index(drop=True)

    train_df.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    val_df.to_parquet(PROCESSED_DIR / "val.parquet", index=False)
    test_df.to_parquet(PROCESSED_DIR / "test_grouped.parquet", index=False)
    blind_df.to_parquet(PROCESSED_DIR / "test_blind_2026.parquet", index=False)

    summary = {
        "train": _summarize_split(train_df),
        "val": _summarize_split(val_df),
        "test_grouped": _summarize_split(test_df),
        "test_blind_2026": _summarize_split(blind_df),
        "domain_overlap_check": {
            "train_val": len(train_doms & val_doms),
            "train_test": len(train_doms & test_doms),
            "val_test": len(val_doms & test_doms),
        },
    }
    (PROCESSED_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _summarize_split(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {"rows": 0}
    return {
        "rows": int(len(df)),
        "unique_domains": int(df["registered_domain"].nunique()),
        "phishing_rate": round(float(df["y"].mean()), 4),
        "https_rate_overall": round(float(df["is_https"].mean()), 4),
        "https_rate_phish": round(float(df.loc[df["y"] == 1, "is_https"].mean()) if (df["y"] == 1).any() else 0.0, 4),
        "https_rate_benign": round(float(df.loc[df["y"] == 0, "is_https"].mean()) if (df["y"] == 0).any() else 0.0, 4),
        "deep_path_rate_phish": round(float(df.loc[df["y"] == 1, "has_deep_path"].mean()) if (df["y"] == 1).any() else 0.0, 4),
        "deep_path_rate_benign": round(float(df.loc[df["y"] == 0, "has_deep_path"].mean()) if (df["y"] == 0).any() else 0.0, 4),
        "sources": df["source"].value_counts().to_dict(),
    }


if __name__ == "__main__":
    print("Syncing live feeds (OpenPhish + Tranco)...")
    feed_counts = sync_feeds_to_db()
    print("Feed sync:", feed_counts)
    print("Building curated multi-source dataset...")
    stats = build_curated_dataset()
    print(json.dumps(stats, indent=2))
