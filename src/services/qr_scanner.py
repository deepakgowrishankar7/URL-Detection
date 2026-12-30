"""QR code ('Quishing') image decoder using OpenCV and Pillow."""

import io
import cv2
import numpy as np
from PIL import Image

from src.security.url_safety import extract_urls_from_text, normalize_url


def decode_qr_urls(image_bytes: bytes) -> dict:
    """
    Decode QR codes from uploaded image bytes and extract embedded URLs.

    Returns dict with decoded_texts and extracted_urls.
    """
    if not image_bytes:
        return {"ok": False, "error": "Empty image payload", "decoded_texts": [], "urls": []}

    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        return {"ok": False, "error": f"Invalid image file: {exc}", "decoded_texts": [], "urls": []}

    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    detector = cv2.QRCodeDetector()

    decoded_texts: list[str] = []
    try:
        ok, decoded_info, _, _ = detector.detectAndDecodeMulti(img_bgr)
        if ok and decoded_info:
            decoded_texts.extend([t.strip() for t in decoded_info if t and t.strip()])
    except Exception:
        pass

    if not decoded_texts:
        single_text, _, _ = detector.detectAndDecode(img_bgr)
        if single_text and single_text.strip():
            decoded_texts.append(single_text.strip())

    # Retry with upscaled grayscale + Otsu threshold for low-contrast / small QR images
    if not decoded_texts:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        scaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        _, thresh = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        single_text, _, _ = detector.detectAndDecode(thresh)
        if single_text and single_text.strip():
            decoded_texts.append(single_text.strip())

    urls: list[str] = []
    seen: set[str] = set()
    for text in decoded_texts:
        extracted = extract_urls_from_text(text)
        if not extracted and "." in text and " " not in text:
            extracted = [normalize_url(text)]
        for u in extracted:
            if u not in seen:
                seen.add(u)
                urls.append(u)

    if not decoded_texts:
        return {"ok": False, "error": "No readable QR code found in image", "decoded_texts": [], "urls": []}

    return {
        "ok": True,
        "error": "",
        "decoded_texts": decoded_texts,
        "urls": urls,
    }
