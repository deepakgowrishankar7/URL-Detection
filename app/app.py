"""Flask application factory and REST API endpoints for PhishGuard ML."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import re
import threading
from typing import Any

from flask import Flask, Response, jsonify, render_template, request
from plotly.offline import get_plotlyjs

from src.config import get_config
from src.data.build_dataset import sync_feeds_to_db
from src.models.predictor import Predictor, load_metrics
from src.services.scanner import ScanOrchestrator
from src.storage.database import Database


_KNOWN_URL_HEADERS = {"url", "urls", "link", "links", "domain", "domains", "website", "websites", "homepage", "site", "uri", "href"}
_CSV_URL_LIKE_RE = re.compile(r"^(?:hxxps?://|https?://|www\.)|(?:^[a-z0-9-]+(?:\.[a-z0-9-]+)+\.[a-z]{2,}(?:/.*)?$)", re.IGNORECASE)


def _detect_csv_url_column(fieldnames: list[str], rows: list[dict[str, Any]]) -> str | None:
    """Find explicit URL/Website header or auto-detect the column containing URL/domain values."""
    for col in fieldnames:
        if col.strip().lower() in _KNOWN_URL_HEADERS:
            return col

    best_col: str | None = None
    best_hits = 0
    sample = rows[:20]
    for col in fieldnames:
        hits = 0
        for row in sample:
            val = str(row.get(col, "")).strip()
            if val and "@" not in val and _CSV_URL_LIKE_RE.search(val):
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_col = col
    return best_col if best_hits > 0 else None


def create_app(
    db_path: str | Path | None = None,
    predictor: Predictor | None = None,
) -> Flask:
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    cfg = get_config()
    app.config["MAX_CONTENT_LENGTH"] = int(cfg["app"]["max_upload_bytes"])
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.jinja_env.auto_reload = True

    db = Database(db_path=db_path)
    orchestrator = ScanOrchestrator(db=db, predictor=predictor)

    # Auto-seed OpenPhish + Tranco feeds in background on fresh cloud deployments
    if db_path is None and predictor is None and not db.feed_stats():
        def _bg_sync() -> None:
            try:
                sync_feeds_to_db(db=db)
            except Exception:
                pass

        threading.Thread(target=_bg_sync, daemon=True).start()

    @app.route("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/assets/plotly.min.js")
    def plotly_js() -> Response:
        return Response(
            get_plotlyjs(),
            mimetype="application/javascript",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/v1/health")
    def health() -> Response:
        metrics = load_metrics()
        feed_stats = db.feed_stats()
        model_ready = True
        champion = metrics.get("champion_model", "Not trained")
        try:
            champion = orchestrator.predictor.champion_name
        except FileNotFoundError:
            model_ready = False

        return jsonify({
            "status": "ok" if model_ready else "model_missing",
            "model_ready": model_ready,
            "champion_model": champion,
            "feed_stats": feed_stats,
        })

    @app.post("/api/v1/scan")
    def scan_url() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True) or {}
        raw_url = str(payload.get("url", "")).strip()
        mode = str(payload.get("mode", "deep")).strip().lower()
        if not raw_url:
            return jsonify({"error": "Please provide a 'url' field to scan."}), 400
        try:
            result = orchestrator.scan_single(raw_url, mode=mode, save=True)
            return jsonify(result)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/v1/batch")
    def scan_batch() -> tuple[Response, int] | Response:
        mode = "fast"
        urls: list[str] = []

        detected_col: str | None = None
        if request.files.get("file"):
            uploaded = request.files["file"]
            mode = str(request.form.get("mode", "fast")).strip().lower()
            raw_text = uploaded.read().decode("utf-8", errors="ignore")
            filename = (uploaded.filename or "").lower()
            if filename.endswith(".csv"):
                reader = csv.DictReader(io.StringIO(raw_text))
                if reader.fieldnames:
                    rows = list(reader)
                    detected_col = _detect_csv_url_column(list(reader.fieldnames), rows)
                    if detected_col is None:
                        cols_preview = ", ".join(reader.fieldnames[:6])
                        return jsonify({
                            "error": f"No URL or Website column found in CSV (columns: {cols_preview})."
                        }), 400
                    urls = [str(row.get(detected_col, "")).strip() for row in rows if row.get(detected_col)]
            else:
                urls = [ln.strip() for ln in raw_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        else:
            payload = request.get_json(silent=True) or {}
            mode = str(payload.get("mode", "fast")).strip().lower()
            raw_urls = payload.get("urls", [])
            if isinstance(raw_urls, str):
                urls = [ln.strip() for ln in raw_urls.splitlines() if ln.strip()]
            elif isinstance(raw_urls, list):
                urls = [str(u).strip() for u in raw_urls if str(u).strip()]

        if not urls:
            return jsonify({"error": "No valid URLs provided in batch request."}), 400

        try:
            result = orchestrator.scan_batch(urls, mode=mode, save=True)
            if detected_col:
                result["detected_column"] = detected_col
            return jsonify(result)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503

    @app.post("/api/v1/extract-text")
    def scan_text() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        mode = str(payload.get("mode", "deep")).strip().lower()
        if not text:
            return jsonify({"error": "Please paste email or SMS text containing URLs."}), 400
        try:
            result = orchestrator.scan_text(text, mode=mode)
            return jsonify(result)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503

    @app.post("/api/v1/scan-qr")
    def scan_qr() -> tuple[Response, int] | Response:
        uploaded = request.files.get("file") or request.files.get("image")
        if uploaded is None:
            return jsonify({"error": "Please upload a QR code image file."}), 400
        mode = str(request.form.get("mode", "deep")).strip().lower()
        try:
            result = orchestrator.scan_qr(uploaded.read(), mode=mode)
            status = 200 if result.get("qr_ok") else 400
            return jsonify(result), status
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503

    @app.get("/api/v1/history")
    def history() -> Response:
        limit = min(max(int(request.args.get("limit", 50)), 1), 200)
        tier = request.args.get("tier")
        return jsonify({"items": db.get_history(limit=limit, risk_tier=tier)})

    @app.get("/api/v1/scan/<int:scan_id>")
    def scan_detail(scan_id: int) -> tuple[Response, int] | Response:
        detail = db.get_scan_detail(scan_id)
        if detail is None:
            return jsonify({"error": "Scan record not found."}), 404
        return jsonify(detail)

    @app.get("/api/v1/analytics")
    def analytics() -> Response:
        return jsonify(db.get_analytics_summary())

    @app.get("/api/v1/model-observatory")
    def model_observatory() -> Response:
        return jsonify(load_metrics())

    @app.route("/api/v1/feedback", methods=["GET", "POST"])
    def feedback() -> tuple[Response, int] | Response:
        if request.method == "GET":
            return jsonify({"items": db.list_feedback(limit=40)})
        payload = request.get_json(silent=True) or {}
        analyst_label = str(payload.get("analyst_label", "")).strip().lower()
        defanged_url = str(payload.get("defanged_url", "")).strip()
        if analyst_label not in {"benign", "phishing"} or not defanged_url:
            return jsonify({"error": "Require defanged_url and analyst_label ('benign' or 'phishing')."}), 400
        fb_id = db.save_feedback(
            scan_id=payload.get("scan_id"),
            defanged_url=defanged_url,
            predicted_tier=str(payload.get("predicted_tier", "")),
            predicted_score=float(payload.get("predicted_score", 0.0)),
            analyst_label=analyst_label,
            notes=str(payload.get("notes", "")).strip(),
        )
        return jsonify({"id": fb_id, "status": "saved"})

    @app.post("/api/v1/feeds/sync")
    def sync_feeds() -> tuple[Response, int] | Response:
        try:
            counts = sync_feeds_to_db(db=db)
            return jsonify({"status": "synced", **counts})
        except Exception as exc:
            return jsonify({"error": f"Feed sync failed: {exc}"}), 502

    @app.post("/api/v1/export-csv")
    def export_csv() -> Response:
        payload = request.get_json(silent=True) or {}
        rows: list[dict[str, Any]] = payload.get("results", [])
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["defanged_url", "registered_domain", "risk_score", "risk_tier", "label", "top_reason", "latency_ms"])
        for r in rows:
            reasons = r.get("reasons") or []
            top_r = reasons[0]["summary"] if reasons else ""
            writer.writerow([
                r.get("defanged_url", ""),
                r.get("registered_domain", ""),
                r.get("risk_score", ""),
                r.get("risk_tier", ""),
                r.get("label", ""),
                top_r,
                r.get("latency_ms", ""),
            ])
        return Response(
            out.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=phishguard_batch_report.csv"},
        )

    return app


if __name__ == "__main__":
    cfg = get_config()["app"]
    flask_app = create_app()
    flask_app.run(host=str(cfg["host"]), port=int(cfg["port"]), debug=False, threaded=True)
