"""Unified orchestration service for single, batch, text, and QR phishing scans."""

from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any

from src.config import get_config
from src.features.lexical import build_url_anatomy
from src.features.live_enrichment import enrich_url_live
from src.models.fusion import fuse_risk_and_explain
from src.models.predictor import Predictor, get_predictor
from src.security.url_safety import defang_url, extract_urls_from_text
from src.services.qr_scanner import decode_qr_urls
from src.storage.database import Database


class ScanOrchestrator:
    """Coordinates ML inference, SSRF-safe live enrichment, XAI, and persistence."""

    def __init__(self, db: Database | None = None, predictor: Predictor | None = None) -> None:
        self.db = db or Database()
        self._predictor = predictor

    @property
    def predictor(self) -> Predictor:
        if self._predictor is None:
            self._predictor = get_predictor()
        return self._predictor

    def scan_single(self, raw_url: str, mode: str = "deep", save: bool = True) -> dict[str, Any]:
        t0 = time.perf_counter()
        cleaned_mode = "deep" if str(mode).lower() == "deep" else "fast"

        pred = self.predictor.predict_single(raw_url)
        parts = pred["parts"]
        if not parts.hostname:
            raise ValueError("Invalid URL: missing hostname")

        live_telemetry = None
        if cleaned_mode == "deep":
            live_telemetry = enrich_url_live(parts.normalized_url, db=self.db)

        fused = fuse_risk_and_explain(
            ml_prob=pred["ml_probability"],
            shap_contribs=pred["shap_contribs"],
            lexical_features=pred["lexical_features"],
            lexical_meta=pred["lexical_meta"],
            live_telemetry=live_telemetry,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        result: dict[str, Any] = {
            "scan_id": None,
            "normalized_url": parts.normalized_url,
            "defanged_url": defang_url(parts.normalized_url),
            "registered_domain": parts.registered_domain,
            "mode": cleaned_mode,
            "champion_model": self.predictor.champion_name,
            "risk_score": fused["risk_score"],
            "risk_tier": fused["risk_tier"],
            "label": fused["label"],
            "ml_probability": fused["ml_probability"],
            "fused_probability": fused["fused_probability"],
            "coverage_ratio": fused["coverage_ratio"] if cleaned_mode == "deep" else 1.0,
            "latency_ms": latency_ms,
            "reasons": fused["reasons"],
            "url_anatomy": build_url_anatomy(parts.normalized_url),
            "top_ngrams": [{"token": tok, "weight": round(w, 3)} for tok, w in pred["top_ngrams"]],
            "lexical_features": pred["lexical_features"],
            "lexical_meta": pred["lexical_meta"],
            "telemetry": live_telemetry,
        }

        if save:
            result["scan_id"] = self.db.save_scan(result)
        return result

    def scan_batch(self, raw_urls: list[str], mode: str = "fast", save: bool = True) -> dict[str, Any]:
        max_urls = int(get_config()["app"]["max_batch_urls"])
        deduped: list[str] = []
        seen: set[str] = set()
        for item in raw_urls:
            u = (item or "").strip()
            if u and u not in seen:
                seen.add(u)
                deduped.append(u)
            if len(deduped) >= max_urls:
                break

        cleaned_mode = "deep" if str(mode).lower() == "deep" else "fast"
        results: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        def _worker(url_item: str) -> dict[str, Any]:
            return self.scan_single(url_item, mode=cleaned_mode, save=save)

        if cleaned_mode == "deep" and len(deduped) > 1:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [(u, pool.submit(_worker, u)) for u in deduped]
                for u, fut in futures:
                    try:
                        results.append(fut.result())
                    except Exception as exc:
                        errors.append({"url": defang_url(u), "error": str(exc)})
        else:
            for u in deduped:
                try:
                    results.append(_worker(u))
                except Exception as exc:
                    errors.append({"url": defang_url(u), "error": str(exc)})

        results.sort(key=lambda r: r["risk_score"], reverse=True)
        tier_counts = {"Low": 0, "Moderate": 0, "High": 0, "Critical": 0}
        for r in results:
            tier_counts[r["risk_tier"]] = tier_counts.get(r["risk_tier"], 0) + 1

        avg_score = round(sum(r["risk_score"] for r in results) / len(results), 1) if results else 0.0
        return {
            "total_submitted": len(deduped),
            "scanned_count": len(results),
            "error_count": len(errors),
            "avg_risk_score": avg_score,
            "tier_counts": tier_counts,
            "results": results,
            "errors": errors,
        }

    def scan_text(self, text: str, mode: str = "deep") -> dict[str, Any]:
        extracted = extract_urls_from_text(text)
        if not extracted:
            return {
                "extracted_urls": [],
                "total_submitted": 0,
                "scanned_count": 0,
                "error_count": 0,
                "avg_risk_score": 0.0,
                "tier_counts": {"Low": 0, "Moderate": 0, "High": 0, "Critical": 0},
                "results": [],
                "errors": [],
            }
        batch_res = self.scan_batch(extracted, mode=mode, save=True)
        batch_res["extracted_urls"] = [defang_url(u) for u in extracted]
        return batch_res

    def scan_qr(self, image_bytes: bytes, mode: str = "deep") -> dict[str, Any]:
        qr_res = decode_qr_urls(image_bytes)
        if not qr_res["ok"]:
            return {"qr_ok": False, "error": qr_res["error"], "decoded_texts": [], "results": []}
        if not qr_res["urls"]:
            return {
                "qr_ok": True,
                "error": "QR decoded successfully, but contains plain text rather than a URL.",
                "decoded_texts": qr_res["decoded_texts"],
                "results": [],
            }
        batch_res = self.scan_batch(qr_res["urls"], mode=mode, save=True)
        return {
            "qr_ok": True,
            "error": "",
            "decoded_texts": qr_res["decoded_texts"],
            **batch_res,
        }
