"""SQLite database repository for scan history, telemetry caching, feeds, and feedback."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from src.config import get_config, resolve_path


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_timestamp() -> float:
    return datetime.now(timezone.utc).timestamp()


class Database:
    """Lightweight SQLite persistence layer with WAL concurrency support."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            cfg = get_config()
            db_path = resolve_path(cfg["app"]["database_path"])
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    defanged_url TEXT NOT NULL,
                    url_hash TEXT NOT NULL,
                    registered_domain TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_tier TEXT NOT NULL,
                    label TEXT NOT NULL,
                    coverage_ratio REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    top_reason TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_scans_created ON scans(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_scans_tier ON scans(risk_tier);

                CREATE TABLE IF NOT EXISTS telemetry_cache (
                    cache_key TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    expires_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS threat_feed_cache (
                    indicator TEXT NOT NULL,
                    indicator_type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    meta_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (indicator, indicator_type, source)
                );
                CREATE INDEX IF NOT EXISTS idx_feed_indicator ON threat_feed_cache(indicator);

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_id INTEGER,
                    defanged_url TEXT NOT NULL,
                    predicted_tier TEXT NOT NULL,
                    predicted_score REAL NOT NULL,
                    analyst_label TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_scan(self, result: dict[str, Any]) -> int:
        url_hash = hashlib.sha256(result["normalized_url"].encode("utf-8", errors="ignore")).hexdigest()
        reasons = result.get("reasons", [])
        top_reason = reasons[0]["summary"] if reasons else "No high-risk indicator"
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scans (
                    created_at, defanged_url, url_hash, registered_domain,
                    mode, risk_score, risk_tier, label, coverage_ratio,
                    latency_ms, top_reason, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _utc_now_iso(),
                    result["defanged_url"],
                    url_hash,
                    result.get("registered_domain", ""),
                    result.get("mode", "fast"),
                    float(result["risk_score"]),
                    result["risk_tier"],
                    result["label"],
                    float(result.get("coverage_ratio", 1.0)),
                    float(result.get("latency_ms", 0.0)),
                    top_reason,
                    json.dumps(result),
                ),
            )
            return int(cur.lastrowid)

    def get_history(self, limit: int = 50, risk_tier: str | None = None) -> list[dict[str, Any]]:
        query = (
            "SELECT id, created_at, defanged_url, registered_domain, mode, risk_score, "
            "risk_tier, label, coverage_ratio, latency_ms, top_reason "
            "FROM scans"
        )
        params: list[Any] = []
        if risk_tier and risk_tier.lower() != "all":
            query += " WHERE lower(risk_tier) = ?"
            params.append(risk_tier.lower())
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_scan_detail(self, scan_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT payload_json FROM scans WHERE id = ?", (scan_id,)).fetchone()
            if row is None:
                return None
            return json.loads(row["payload_json"])

    def get_analytics_summary(self) -> dict[str, Any]:
        with self.connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
            tier_rows = conn.execute(
                "SELECT risk_tier, COUNT(*) AS cnt FROM scans GROUP BY risk_tier"
            ).fetchall()
            avg_row = conn.execute(
                "SELECT AVG(risk_score) AS avg_score, AVG(latency_ms) AS avg_latency FROM scans"
            ).fetchone()
            recent_rows = conn.execute(
                "SELECT id, created_at, risk_score, risk_tier, top_reason, payload_json "
                "FROM scans ORDER BY id DESC LIMIT 100"
            ).fetchall()
            fb_counts = conn.execute(
                "SELECT analyst_label, COUNT(*) AS cnt FROM feedback GROUP BY analyst_label"
            ).fetchall()

        tier_counts = {"Low": 0, "Moderate": 0, "High": 0, "Critical": 0}
        for row in tier_rows:
            tier_counts[row["risk_tier"]] = row["cnt"]

        tactic_counts: dict[str, int] = {}
        timeline: list[dict[str, Any]] = []
        for row in reversed(recent_rows):
            timeline.append({
                "id": row["id"],
                "created_at": row["created_at"],
                "risk_score": row["risk_score"],
                "risk_tier": row["risk_tier"],
            })
            payload = json.loads(row["payload_json"])
            for reason in payload.get("reasons", [])[:3]:
                if reason.get("direction") == "risk":
                    tag = reason.get("category", "Signal")
                    tactic_counts[tag] = tactic_counts.get(tag, 0) + 1

        return {
            "total_scans": total,
            "tier_counts": tier_counts,
            "avg_risk_score": round(float(avg_row["avg_score"] or 0.0), 2),
            "avg_latency_ms": round(float(avg_row["avg_latency"] or 0.0), 2),
            "tactic_counts": dict(sorted(tactic_counts.items(), key=lambda x: x[1], reverse=True)[:8]),
            "timeline": timeline,
            "feedback_counts": {r["analyst_label"]: r["cnt"] for r in fb_counts},
        }

    def save_feedback(
        self,
        scan_id: int | None,
        defanged_url: str,
        predicted_tier: str,
        predicted_score: float,
        analyst_label: str,
        notes: str = "",
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback (
                    scan_id, defanged_url, predicted_tier, predicted_score,
                    analyst_label, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scan_id,
                    defanged_url,
                    predicted_tier,
                    float(predicted_score),
                    analyst_label.lower(),
                    notes,
                    _utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def list_feedback(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def cache_get(self, cache_key: str) -> dict[str, Any] | None:
        now = _utc_timestamp()
        with self.connect() as conn:
            row = conn.execute(
                "SELECT payload_json, expires_at FROM telemetry_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) < now:
                conn.execute("DELETE FROM telemetry_cache WHERE cache_key = ?", (cache_key,))
                return None
            return json.loads(row["payload_json"])

    def cache_set(self, cache_key: str, category: str, payload: dict[str, Any], ttl_sec: int) -> None:
        expires_at = _utc_timestamp() + max(int(ttl_sec), 1)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO telemetry_cache (cache_key, category, payload_json, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    category = excluded.category,
                    payload_json = excluded.payload_json,
                    expires_at = excluded.expires_at
                """,
                (cache_key, category, json.dumps(payload), expires_at),
            )

    def replace_feed_entries(
        self,
        source: str,
        indicator_type: str,
        entries: list[tuple[str, str]],
    ) -> int:
        """Replace cached indicators for a given OSINT feed source."""
        now = _utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM threat_feed_cache WHERE source = ? AND indicator_type = ?",
                (source, indicator_type),
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO threat_feed_cache
                (indicator, indicator_type, source, meta_value, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(ind, indicator_type, source, meta, now) for ind, meta in entries],
            )
        return len(entries)

    def lookup_indicators(self, normalized_url: str, registered_domain: str) -> dict[str, Any]:
        """Look up exact URL or registered domain in threat feeds and Tranco ranking."""
        matches: list[dict[str, str]] = []
        tranco_rank: int | None = None
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT indicator, indicator_type, source, meta_value FROM threat_feed_cache WHERE indicator IN (?, ?)",
                (normalized_url, registered_domain),
            ).fetchall()
            for r in rows:
                if r["source"] == "tranco":
                    try:
                        rank = int(r["meta_value"])
                        tranco_rank = rank if tranco_rank is None else min(tranco_rank, rank)
                    except ValueError:
                        pass
                else:
                    matches.append({
                        "source": r["source"],
                        "indicator_type": r["indicator_type"],
                        "severity": r["meta_value"],
                    })
        return {"threat_matches": matches, "tranco_rank": tranco_rank}

    def feed_stats(self) -> dict[str, int]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT source, COUNT(*) AS cnt FROM threat_feed_cache GROUP BY source"
            ).fetchall()
            return {r["source"]: int(r["cnt"]) for r in rows}
