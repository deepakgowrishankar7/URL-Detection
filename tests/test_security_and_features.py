"""Unit tests for SSRF security, URL parsing/defanging, Layer 1 spoofing features, and QR decoding."""

import io
import cv2
import numpy as np
from PIL import Image

from src.features.lexical import build_url_anatomy, extract_lexical_features
from src.security.url_safety import (
    defang_url,
    extract_urls_from_text,
    is_ip_disallowed,
    normalize_url,
    parse_url_parts,
    validate_public_target,
)
from src.services.qr_scanner import decode_qr_urls


def test_ssrf_ip_blocks():
    assert is_ip_disallowed("127.0.0.1")
    assert is_ip_disallowed("10.0.0.5")
    assert is_ip_disallowed("172.16.12.1")
    assert is_ip_disallowed("192.168.1.100")
    assert is_ip_disallowed("169.254.169.254")
    assert is_ip_disallowed("::1")
    assert is_ip_disallowed("::ffff:127.0.0.1")
    assert is_ip_disallowed("100.64.0.1")
    assert not is_ip_disallowed("8.8.8.8")
    assert not is_ip_disallowed("1.1.1.1")


def test_ssrf_target_validation():
    for bad in [
        "http://127.0.0.1:8080/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost:5000/",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://192.168.0.1/login",
    ]:
        ok, reason, _ = validate_public_target(bad)
        assert not ok, f"Expected SSRF block for {bad}, got ok with {reason}"


def test_defang_and_refang():
    raw = "https://login.evil-paypal.xyz/verify?id=1"
    defanged = defang_url(raw)
    assert defanged.startswith("hxxps://")
    assert "[.]" in defanged
    assert normalize_url(defanged) == raw


def test_extract_urls_from_text():
    sms = (
        "URGENT: Your SBI KYC expired. Update at hxxps://sbi-kyc[.]verify-account[.]xyz/login "
        "or check https://www.sbi.co.in/web/personal-banking."
    )
    urls = extract_urls_from_text(sms)
    assert "https://sbi-kyc.verify-account.xyz/login" in urls
    assert "https://www.sbi.co.in/web/personal-banking" in urls


def test_homoglyph_and_brand_impersonation():
    # Cyrillic 'а' inside paypal
    cyrillic_paypal = "https://p\u0430ypal.com/signin"
    feats, meta = extract_lexical_features(cyrillic_paypal)
    assert feats["homoglyph_char_count"] >= 1
    assert feats["mixed_script_host"] == 1.0

    # Typosquatted brand domain vs official domain
    fake_feats, fake_meta = extract_lexical_features("https://paypa1-security-login.xyz/auth")
    assert fake_feats["brand_impersonation_score"] >= 0.8
    assert fake_meta["matched_brand"] == "paypal"

    real_feats, real_meta = extract_lexical_features("https://www.paypal.com/signin")
    assert real_feats["brand_impersonation_score"] == 0.0
    assert real_meta["is_official_brand_domain"] is True


def test_url_anatomy_segments():
    segs = build_url_anatomy("https://paypal.login.verify-user.xyz/webscr")
    roles = [s["role"] for s in segs]
    assert "Subdomain" in roles
    assert "Registered Domain (True Owner)" in roles
    sub_seg = [s for s in segs if s["role"] == "Subdomain"][0]
    assert sub_seg["status"] == "danger"


def test_domain_extraction_etld_plus_one():
    parts = parse_url_parts("https://secure.login.hdfcbank.co.in/netbanking")
    assert parts.registered_domain == "hdfcbank.co.in"
    assert parts.subdomain == "secure.login"


def test_qr_decoder_roundtrip():
    # Generate a real QR image via OpenCV QRCodeEncoder with quiet border and verify decode
    enc = cv2.QRCodeEncoder.create()
    mat = enc.encode("https://paypa1-verify.xyz/login")
    bordered = cv2.copyMakeBorder(mat, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    upscaled = cv2.resize(bordered, (320, 320), interpolation=cv2.INTER_NEAREST)
    ok_png, png_buf = cv2.imencode(".png", upscaled)
    assert ok_png
    pos_res = decode_qr_urls(png_buf.tobytes())
    assert pos_res["ok"] is True
    assert "https://paypa1-verify.xyz/login" in pos_res["urls"]

    # Verify graceful error on blank image without QR
    blank = Image.new("RGB", (120, 120), color="white")
    buf = io.BytesIO()
    blank.save(buf, format="PNG")
    res = decode_qr_urls(buf.getvalue())
    assert res["ok"] is False
    assert "No readable QR" in res["error"]
