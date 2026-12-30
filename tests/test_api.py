"""Integration tests for Flask API, batch triage, text extraction, feedback, and DB persistence."""

import io
import json
import cv2
from PIL import Image
import pytest

from app.app import create_app
from src.features.lexical import FEATURE_ORDER, extract_lexical_features
from src.security.url_safety import parse_url_parts


class _StubPredictor:
    """Fast deterministic predictor stub so API tests do not depend on training run timing."""

    champion_name = "XGBoost-TestStub"

    def predict_single(self, raw_url: str) -> dict:
        parts = parse_url_parts(raw_url)
        feats, meta = extract_lexical_features(raw_url, parsed=parts)
        is_phish = (
            feats["brand_impersonation_score"] >= 0.8
            or feats["suspicious_keyword_count"] >= 2
            or feats["homoglyph_char_count"] > 0
            or feats["is_ip_literal"] > 0
        )
        prob = 0.91 if is_phish else 0.07
        shap_contribs = {
            "brand_impersonation_score": 1.6 if feats["brand_impersonation_score"] >= 0.8 else -0.1,
            "suspicious_keyword_count": 0.9 if feats["suspicious_keyword_count"] >= 2 else -0.2,
            "ngram_log_odds": 0.8 if is_phish else -0.8,
        }
        return {
            "parts": parts,
            "lexical_features": feats,
            "lexical_meta": meta,
            "ngram_probability": prob,
            "ml_probability": prob,
            "shap_contribs": shap_contribs,
            "top_ngrams": [("login", 0.52)] if is_phish else [("docs", -0.44)],
        }


@pytest.fixture()
def client(tmp_path):
    app = create_app(db_path=tmp_path / "test_phishguard.db", predictor=_StubPredictor())
    app.config["TESTING"] = True
    return app.test_client()


def test_health_and_scan_flow(client):
    h = client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.get_json()["model_ready"] is True

    # Fast mode scan of lookalike phishing URL
    resp = client.post("/api/v1/scan", json={"url": "https://paypa1-verify-login.xyz/auth", "mode": "fast"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["risk_tier"] in {"High", "Critical"}
    assert data["defanged_url"].startswith("hxxps://")
    assert len(data["url_anatomy"]) >= 2

    # SSRF target blocked safely in deep mode without crashing
    ssrf = client.post("/api/v1/scan", json={"url": "http://127.0.0.1:5000/admin", "mode": "deep"})
    assert ssrf.status_code == 200
    ssrf_data = ssrf.get_json()
    assert ssrf_data["telemetry"]["ssrf_blocked"] is True

    # History & analytics reflect saved scans
    hist = client.get("/api/v1/history").get_json()["items"]
    assert len(hist) == 2

    detail = client.get(f"/api/v1/scan/{data['scan_id']}")
    assert detail.status_code == 200

    analytics = client.get("/api/v1/analytics").get_json()
    assert analytics["total_scans"] == 2


def test_batch_and_text_extraction_and_feedback(client):
    batch = client.post(
        "/api/v1/batch",
        json={
            "mode": "fast",
            "urls": [
                "https://docs.python.org/3/library/sqlite3.html",
                "http://192.168.1.1/login-verify-kyc",
            ],
        },
    )
    assert batch.status_code == 200
    b_data = batch.get_json()
    assert b_data["scanned_count"] == 2

    txt = client.post(
        "/api/v1/extract-text",
        json={
            "mode": "fast",
            "text": "Alert: verify your bank at https://hdfc-kyc-update.xyz/login immediately!",
        },
    )
    assert txt.status_code == 200
    assert txt.get_json()["scanned_count"] == 1

    fb = client.post(
        "/api/v1/feedback",
        json={
            "defanged_url": "hxxps://docs[.]python[.]org/3/",
            "predicted_tier": "Low",
            "predicted_score": 7.0,
            "analyst_label": "benign",
            "notes": "Confirmed official docs",
        },
    )
    assert fb.status_code == 200
    assert len(client.get("/api/v1/feedback").get_json()["items"]) == 1


def test_csv_website_column_detection_and_invalid_csv(client):
    csv_with_website = "Index,Name,Website\n1,Acme,https://docs.python.org/3/\n2,Phish,https://paypa1-verify.xyz/login\n"
    resp = client.post(
        "/api/v1/batch",
        data={"file": (io.BytesIO(csv_with_website.encode("utf-8")), "customers.csv"), "mode": "fast"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["detected_column"] == "Website"
    assert data["scanned_count"] == 2

    csv_no_urls = "Index,First Name,Age\n1,Alice,30\n2,Bob,25\n"
    bad_resp = client.post(
        "/api/v1/batch",
        data={"file": (io.BytesIO(csv_no_urls.encode("utf-8")), "people.csv"), "mode": "fast"},
        content_type="multipart/form-data",
    )
    assert bad_resp.status_code == 400
    assert "No URL or Website column" in bad_resp.get_json()["error"]


def test_qr_upload_roundtrip_and_graceful_error(client):
    enc = cv2.QRCodeEncoder.create()
    mat = enc.encode("https://paypa1-verify-login.xyz/auth")
    bordered = cv2.copyMakeBorder(mat, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    upscaled = cv2.resize(bordered, (320, 320), interpolation=cv2.INTER_NEAREST)
    ok_png, png_buf = cv2.imencode(".png", upscaled)
    assert ok_png
    pos_resp = client.post(
        "/api/v1/scan-qr",
        data={"file": (io.BytesIO(png_buf.tobytes()), "quish.png"), "mode": "fast"},
        content_type="multipart/form-data",
    )
    assert pos_resp.status_code == 200
    pos_data = pos_resp.get_json()
    assert pos_data["qr_ok"] is True
    assert pos_data["scanned_count"] == 1
    assert pos_data["results"][0]["risk_tier"] in {"High", "Critical"}

    blank = Image.new("RGB", (100, 100), color="white")
    buf = io.BytesIO()
    blank.save(buf, format="PNG")
    buf.seek(0)
    resp = client.post(
        "/api/v1/scan-qr",
        data={"file": (buf, "blank.png"), "mode": "fast"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert resp.get_json()["qr_ok"] is False
