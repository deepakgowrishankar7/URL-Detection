"""Inference bundle loader with calibrated predictions and fast per-URL SHAP explainability."""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import shap

from src.config import PROJECT_ROOT
from src.features.lexical import FEATURE_ORDER, extract_lexical_features
from src.security.url_safety import parse_url_parts

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

MODEL_FEATURES: list[str] = [f for f in FEATURE_ORDER if f != "is_https"]


def _prob_to_logit(p: float) -> float:
    p_c = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p_c / (1.0 - p_c))


class Predictor:
    """Loads calibrated Layer 1+2 ensemble and SHAP TreeExplainer for fast URL inference."""

    def __init__(self, bundle_path: Path = BUNDLE_PATH) -> None:
        self.bundle_path = bundle_path
        payload = joblib.load(bundle_path)
        self.ngram_branch = payload["ngram_branch"]
        self.base_estimator = payload["base_estimator"]
        self.calibrated_model = payload["calibrated_model"]
        self.feature_names: list[str] = payload["feature_names"]
        self.champion_name: str = payload["champion_name"]
        self.explainer = shap.TreeExplainer(self.base_estimator)

    def predict_single(self, raw_url: str) -> dict[str, Any]:
        parts = parse_url_parts(raw_url)
        lex_feats, lex_meta = extract_lexical_features(raw_url, parsed=parts)
        ngram_prob = float(self.ngram_branch.predict_proba_positive([parts.normalized_url])[0])
        ngram_logit = _prob_to_logit(ngram_prob)

        row_values = [float(lex_feats[name]) for name in MODEL_FEATURES] + [ngram_logit]
        X = np.asarray([row_values], dtype=np.float32)
        cal_prob = float(self.calibrated_model.predict_proba(X)[0, 1])

        shap_vals = self.explainer.shap_values(X)
        if isinstance(shap_vals, list):
            # Binary classifiers in some versions return [neg_class, pos_class]
            vec = np.asarray(shap_vals[1][0], dtype=np.float64)
        else:
            arr = np.asarray(shap_vals, dtype=np.float64)
            if arr.ndim == 3:
                vec = arr[0, :, 1]
            else:
                vec = arr[0]

        shap_contribs = {name: float(val) for name, val in zip(self.feature_names, vec)}
        top_ngrams = self.ngram_branch.top_ngram_tokens(parts.normalized_url, top_k=5)

        return {
            "parts": parts,
            "lexical_features": lex_feats,
            "lexical_meta": lex_meta,
            "ngram_probability": round(ngram_prob, 4),
            "ml_probability": cal_prob,
            "shap_contribs": shap_contribs,
            "top_ngrams": top_ngrams,
        }


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at {BUNDLE_PATH}. Run 'python -m src.models.train' first."
        )
    return Predictor(BUNDLE_PATH)


def load_metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
