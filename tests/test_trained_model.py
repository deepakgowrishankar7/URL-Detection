"""End-to-end tests verifying the trained calibrated model bundle, SHAP explanations, and metrics."""

import json

from src.models.predictor import BUNDLE_PATH, METRICS_PATH, get_predictor
from src.services.scanner import ScanOrchestrator
from src.storage.database import Database


def test_artifacts_exist_and_metrics_complete():
    assert BUNDLE_PATH.exists(), "model_bundle.joblib missing"
    assert METRICS_PATH.exists(), "metrics.json missing"
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["champion_model"] in {"RandomForest", "HistGradientBoosting", "XGBoost", "LightGBM"}
    assert len(metrics["benchmarks"]) >= 5
    assert len(metrics["top_features"]) >= 10
    assert "ablation_https_audit" in metrics
    assert len(metrics["adversarial_robustness"]) >= 4


def test_trained_predictor_and_shap_explanations(tmp_path):
    orchestrator = ScanOrchestrator(db=Database(db_path=tmp_path / "verify.db"), predictor=get_predictor())

    safe_res = orchestrator.scan_single("https://docs.python.org/3/library/sqlite3.html", mode="fast", save=True)
    assert 0.0 <= safe_res["risk_score"] <= 100.0
    assert safe_res["risk_tier"] in {"Low", "Moderate"}
    assert len(safe_res["reasons"]) >= 1

    phish_res = orchestrator.scan_single("https://paypa1-security-update.xyz/signin/verify?session=9842", mode="fast", save=True)
    assert phish_res["risk_score"] >= 55.0
    assert phish_res["risk_tier"] in {"High", "Critical"}
    assert any("paypal" in r["summary"].lower() or "brand" in r["category"].lower() for r in phish_res["reasons"])

    homoglyph_res = orchestrator.scan_single("https://p\u0430ypal.com/account/login", mode="fast", save=True)
    assert homoglyph_res["risk_score"] >= 50.0
    assert any("homoglyph" in r["category"].lower() or "idn" in r["category"].lower() or "unicode" in r["summary"].lower() for r in homoglyph_res["reasons"])
