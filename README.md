---
title: PhishGuard ML
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# PhishGuard ML — Phishing URL Detection with Live Risk-Scoring Dashboard

A defense-in-depth Cybersecurity & Machine Learning system built on **Python 3.12**, **scikit-learn**, **XGBoost / LightGBM**, **SHAP**, **Flask**, **SQLite**, and **Plotly**.

---

## Key Differentiators (Why This Goes Beyond a Basic Classifier)

1. **Bias- & Leakage-Free Multi-Source Dataset:**
   - Combines **UCI PhiUSIIL**, **HuggingFace Full-URL Corpora**, **Live OpenPhish Feeds**, **December 2026 Common Crawl Deep Benign URLs**, and **Hard Negatives** (legitimate bank logins, OAuth redirects, cloud URLs).
   - Uses **domain-disjoint splitting (`eTLD+1`)** so zero registered domains leak across train, validation, and test sets, plus a blind **2026 Cross-Source Holdout**.
   - **HTTPS Shortcut Bias Eliminated:** Removes `is_https` from ML model inputs and strips `http(s)://www.` before Layer 2 n-gram extraction (verified with a formal ablation audit).
2. **Three-Layer Detection Engine:**
   - **Layer 1 (Zero-Network Lexical & Spoofing, `<15 ms`):** Entropy, obfuscated IPs, `@` credential tricks, Punycode/Unicode homoglyphs (`pаypal.com`), and fuzzy brand-impersonation scoring against global and Indian banking/UPI targets.
   - **Layer 2 (Subword Character N-Grams):** Protocol-agnostic TF-IDF (`3–5` char n-grams) out-of-fold log-odds branch catching typosquatting and DGA-style subdomains.
   - **Layer 3 (SSRF-Hardened Live Telemetry):** Async DNS (`dnspython`), RDAP domain registration age, X.509 SSL/TLS inspection (`cryptography`), safe multi-hop redirect unrolling, and SQLite-cached OpenPhish / Tranco Top 100k threat intel.
3. **Calibrated `0–100` Risk Score + Explainable AI (SHAP):**
   - `CalibratedClassifierCV` (isotonic scaling) maps model probabilities to calibrated tiers (**Low / Moderate / High / Critical**).
   - **SHAP TreeExplainer** + Layer 3 log-odds fusion translate predictions into plain-English **Evidence Chips** and an interactive **URL Anatomy Highlighter**.
4. **Security-by-Design Hardening:**
   - **SSRF & DNS-Rebinding Guard:** Resolves DNS first and blocks loopback (`127.0.0.0/8`, `::1`), RFC1918 private ranges, CGNAT, and cloud metadata (`169.254.169.254`) before opening sockets and on every redirect hop.
   - **Analyst Defanging:** Automatically outputs `hxxps://evil[.]com` in history logs, tables, and CSV exports.
5. **SOC Dashboard Extras:**
   - **SMS / Email Link Extractor** & **Batch CSV Triage** (up to 250 URLs + defanged CSV export).
   - **QR Code ("Quishing") Scanner** using OpenCV `QRCodeDetector`.
   - **Model Observatory & Live Analytics** powered by Plotly and SQLite.

---

## Architecture & Module Map (Guide / Report Reference)

| Folder / File | Role | Report Chapter Mapping |
| :--- | :--- | :--- |
| [src/data/build_dataset.py](src/data/build_dataset.py) | Multi-source curation, parity balancing, domain-disjoint splits | Dataset & Leakage Mitigation |
| [src/security/url_safety.py](src/security/url_safety.py) | Canonicalization, defanging, SSRF IP guard, text URL extractor | System Security Hardening |
| [src/features/lexical.py](src/features/lexical.py) | 37 Layer 1 features, Punycode/homoglyph, brand spoofing, URL anatomy | Feature Engineering (Layer 1) |
| [src/features/ngram.py](src/features/ngram.py) | Protocol-agnostic TF-IDF char n-gram OOF branch | Subword NLP (Layer 2) |
| [src/features/live_enrichment.py](src/features/live_enrichment.py) | SSRF-safe DNS, RDAP domain age, X.509 TLS, redirect tracer | Live Telemetry (Layer 3) |
| [src/models/train.py](src/models/train.py) | Multi-model benchmark, calibration, bias ablation, adversarial tests | Model Training & Evaluation |
| [src/models/predictor.py](src/models/predictor.py) | Artifact loader + SHAP TreeExplainer attribution | Explainable AI (XAI) |
| [src/models/fusion.py](src/models/fusion.py) | Calibrated log-odds fusion & plain-English reason chips | Risk Scoring & Calibration |
| [src/storage/database.py](src/storage/database.py) | SQLite WAL history, TTL cache, threat feed cache, feedback | Persistence & Caching |
| [src/services/qr_scanner.py](src/services/qr_scanner.py) | OpenCV QR code decoder for Quishing protection | QR Security Extension |
| [app/app.py](app/app.py) & [app/static/app.js](app/static/app.js) | Flask REST API & Plotly SOC dashboard | Deployment & Dashboard UI |

---

## Quickstart Commands

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Sync live OpenPhish & Tranco feeds + curate domain-disjoint dataset
python -m src.data.build_dataset

# 3. Train, benchmark, calibrate, and package SHAP bundle
python -m src.models.train

# 4. Run automated unit, security (SSRF), and API tests
pytest -v tests

# 5. Start the live risk-scoring dashboard
python run.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## Observed Benchmark & Ablation Summary

Evaluated on **15,841 unseen registered domains** (`test_grouped`, `0` domain overlap with train/val) and **482 cross-source 2026 URLs** (`test_blind_2026`: live OpenPhish 2026 + 2026 HTTPS benign URLs):

| Model | Test PR-AUC | Test ROC-AUC | Test Recall @ 1% FPR | Calibrated Brier | 2026 Blind PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CharNGram (Subword Only) | 0.9648 | 0.9619 | 65.33% | 0.0793 | 0.9423 |
| LogisticRegression | 0.9692 | 0.9686 | 68.61% | 0.0694 | 0.9757 |
| RandomForest | 0.9744 | 0.9739 | 75.50% | 0.0628 | 0.9717 |
| **HistGradientBoosting (Champion)** | **0.9748** | **0.9752** | **74.76%** | **0.0614** | **0.9815** |
| XGBoost | 0.9761 | 0.9754 | 75.13% | 0.0611 | 0.9782 |
| LightGBM | 0.9759 | 0.9756 | 75.03% | 0.0609 | 0.9789 |

**HTTPS Shortcut Bias Ablation (on `test_blind_2026`, where 75.7% of phishing URLs use HTTPS):**
- Including `is_https`: `F1 = 0.9336`, `Accuracy = 92.12%`, `ECE = 0.1039`, `False Negatives = 33`
- **Protocol-Agnostic (Deployed):** `F1 = 0.9521`, `Accuracy = 94.19%`, `ECE = 0.0845`, `False Negatives = 22` (**33% fewer missed phishing links**)

---

## Deploying Live from GitHub (100% Free, No Credit Card)

Because **PhishGuard ML** runs Python (`Flask`, `scikit-learn`, `SHAP`, `OpenCV`), it requires a Python web host rather than static GitHub Pages. This repository includes a lean `requirements-deploy.txt` (~73 MB runtime footprint), `render.yaml`, `Procfile`, `wsgi.py`, and pre-trained `artifacts/model_bundle.joblib` (`<1 MB`):

- **Recommended Free Host — Render.com (Native GitHub Auto-Deploy, No Credit Card):**
  1. Sign in to [Render](https://render.com) with your GitHub account.
  2. Click **New + → Blueprint** (or **New + → Web Service**) and select **`deepakgowrishankar7/URL-Detection`**.
  3. Render automatically installs `requirements-deploy.txt` and starts `gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT wsgi:app`.
  4. On first boot, the app initializes SQLite and syncs OpenPhish + Tranco threat feeds in the background. *(Note: Render's free tier sleeps after 15 min of inactivity and wakes up in ~50s on the first visit.)*


