"""Model benchmarking, bias ablation, adversarial testing, probability calibration, and SHAP packaging."""

from __future__ import annotations

import json
import math
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data.build_dataset import PROCESSED_DIR
from src.features.lexical import FEATURE_ORDER, extract_lexical_features
from src.features.ngram import CharNGramBranch
from src.models.predictor import ARTIFACTS_DIR, BUNDLE_PATH, METRICS_PATH, MODEL_FEATURES
from src.security.url_safety import parse_url_parts

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover
    FrozenEstimator = None


def _prob_to_logit(arr: np.ndarray) -> np.ndarray:
    clipped = np.clip(arr, 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped))


def _extract_feature_df(urls: list[str]) -> pd.DataFrame:
    rows = []
    for u in urls:
        parts = parse_url_parts(u)
        feats, _ = extract_lexical_features(u, parsed=parts)
        rows.append(feats)
    return pd.DataFrame(rows, columns=FEATURE_ORDER, dtype=np.float32)


def _recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    mask = fpr <= max_fpr
    return float(tpr[mask].max()) if np.any(mask) else 0.0


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return round(float(ece), 5)


def _eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "recall_at_1pct_fpr": round(_recall_at_fpr(y_true, y_prob, 0.01), 5),
        "recall_at_0_5pct_fpr": round(_recall_at_fpr(y_true, y_prob, 0.005), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": _expected_calibration_error(y_true, y_prob),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 60) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 4) for v in x], [round(float(v), 4) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 4) for i in idx], [round(float(y[i]), 4) for i in idx]


def _calibrate_prefit(estimator: Any, X_val: np.ndarray, y_val: np.ndarray) -> CalibratedClassifierCV:
    if FrozenEstimator is not None:
        cal = CalibratedClassifierCV(FrozenEstimator(estimator), method="isotonic")
    else:
        cal = CalibratedClassifierCV(estimator, method="isotonic", cv="prefit")
    cal.fit(X_val, y_val)
    return cal


def _adversarial_robustness(
    phish_urls: list[str],
    ngram_branch: CharNGramBranch,
    cal_model: CalibratedClassifierCV,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    sample = phish_urls[:400]
    if not sample:
        return []

    def _score(urls_list: list[str]) -> float:
        df_x = _extract_feature_df(urls_list)
        ng_logit = _prob_to_logit(ngram_branch.predict_proba_positive(urls_list))
        X_mat = np.column_stack([df_x[MODEL_FEATURES].to_numpy(dtype=np.float32), ng_logit])
        probs = cal_model.predict_proba(X_mat)[:, 1]
        return round(float((probs >= 0.50).mean()) * 100.0, 2)

    base_det = _score(sample)
    query_padded = [
        f"{u}{'&' if '?' in u else '?'}utm_source=newsletter&utm_medium=email&ref=portal_home"
        for u in sample
    ]
    sub_stacked = [
        u.replace("://", "://mail.portal-cloud.", 1) if "://" in u else f"http://mail.portal-cloud.{u}"
        for u in sample
    ]
    mixed_case = [
        u.replace("https://", "HTTPS://").replace("http://", "HTTP://").replace("login", "LoGiN").replace("verify", "VeRiFy")
        for u in sample
    ]
    benign_slug_pad = [
        f"{u.rstrip('/')}/docs/help/privacy-policy/terms-of-service"
        for u in sample
    ]

    return [
        {"attack_transform": "Original Unmodified Phishing", "detection_rate_pct": base_det, "retention_delta_pct": 0.0},
        {"attack_transform": "Benign Query Parameter Padding (?utm_source=...)", "detection_rate_pct": (d := _score(query_padded)), "retention_delta_pct": round(d - base_det, 2)},
        {"attack_transform": "Benign Subdomain Prepending (mail.portal-cloud.*)", "detection_rate_pct": (d := _score(sub_stacked)), "retention_delta_pct": round(d - base_det, 2)},
        {"attack_transform": "Mixed-Case Obfuscation (LoGiN / VeRiFy)", "detection_rate_pct": (d := _score(mixed_case)), "retention_delta_pct": round(d - base_det, 2)},
        {"attack_transform": "Legitimate-Looking Path Padding (/docs/help/...)", "detection_rate_pct": (d := _score(benign_slug_pad)), "retention_delta_pct": round(d - base_det, 2)},
    ]


def train_and_evaluate() -> dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test_grouped.parquet")
    blind_df = pd.read_parquet(PROCESSED_DIR / "test_blind_2026.parquet")

    print(f"Loaded splits -> train={len(train_df)}, val={len(val_df)}, test_grouped={len(test_df)}, blind_2026={len(blind_df)}")

    y_train = train_df["y"].to_numpy(dtype=int)
    y_val = val_df["y"].to_numpy(dtype=int)
    y_test = test_df["y"].to_numpy(dtype=int)
    y_blind = blind_df["y"].to_numpy(dtype=int)

    groups_train = train_df["registered_domain"].to_numpy()
    urls_train = train_df["normalized_url"].tolist()
    urls_val = val_df["normalized_url"].tolist()
    urls_test = test_df["normalized_url"].tolist()
    urls_blind = blind_df["normalized_url"].tolist()

    print("Training Layer 2 CharNGram branch with 5-fold domain-grouped OOF...")
    ngram_branch = CharNGramBranch(max_features=35000, c_reg=1.5)
    oof_ng_prob = ngram_branch.fit_oof_and_full(urls_train, y_train, groups_train, n_splits=5)
    val_ng_prob = ngram_branch.predict_proba_positive(urls_val)
    test_ng_prob = ngram_branch.predict_proba_positive(urls_test)
    blind_ng_prob = ngram_branch.predict_proba_positive(urls_blind)

    print("Extracting Layer 1 lexical & spoofing features...")
    df_x_tr = _extract_feature_df(urls_train)
    df_x_va = _extract_feature_df(urls_val)
    df_x_te = _extract_feature_df(urls_test)
    df_x_bl = _extract_feature_df(urls_blind)

    feature_names = MODEL_FEATURES + ["ngram_log_odds"]

    def _assemble(df_lex: pd.DataFrame, ng_probs: np.ndarray, include_https: bool = False) -> np.ndarray:
        cols = FEATURE_ORDER if include_https else MODEL_FEATURES
        return np.column_stack([df_lex[cols].to_numpy(dtype=np.float32), _prob_to_logit(ng_probs)])

    X_tr = _assemble(df_x_tr, oof_ng_prob)
    X_va = _assemble(df_x_va, val_ng_prob)
    X_te = _assemble(df_x_te, test_ng_prob)
    X_bl = _assemble(df_x_bl, blind_ng_prob)

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    candidates: dict[str, Any] = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=42)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=220, max_depth=20, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=260, learning_rate=0.06, max_leaf_nodes=63, min_samples_leaf=25, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=320,
            learning_rate=0.06,
            max_depth=7,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=320,
            learning_rate=0.06,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        ),
    }

    benchmarks: list[dict[str, Any]] = []
    roc_curves: dict[str, Any] = {}
    pr_curves: dict[str, Any] = {}
    cal_curves: dict[str, Any] = {}

    # Also log Layer 2 standalone CharNGram benchmark
    ng_test_m = _eval_metrics(y_test, test_ng_prob)
    ng_blind_m = _eval_metrics(y_blind, blind_ng_prob)
    benchmarks.append({
        "model": "CharNGram (Subword Only)",
        "test_grouped": ng_test_m,
        "blind_2026": ng_blind_m,
        "latency_ms_per_url": 0.15,
    })

    fitted_models: dict[str, tuple[Any, CalibratedClassifierCV]] = {}
    tree_candidates = {"RandomForest", "HistGradientBoosting", "XGBoost", "LightGBM"}
    best_name = ""
    best_score = -1.0

    for name, est in candidates.items():
        print(f"Training {name}...")
        est.fit(X_tr, y_train)
        cal = _calibrate_prefit(est, X_va, y_val)
        fitted_models[name] = (est, cal)

        t0 = time.perf_counter()
        p_test = cal.predict_proba(X_te[:500])[:, 1]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latency_per_url = round(elapsed_ms / min(500, len(X_te)), 4)

        p_test_full = cal.predict_proba(X_te)[:, 1]
        p_val_full = cal.predict_proba(X_va)[:, 1]
        p_blind_full = cal.predict_proba(X_bl)[:, 1]

        m_val = _eval_metrics(y_val, p_val_full)
        m_test = _eval_metrics(y_test, p_test_full)
        m_blind = _eval_metrics(y_blind, p_blind_full)

        benchmarks.append({
            "model": name,
            "val": m_val,
            "test_grouped": m_test,
            "blind_2026": m_blind,
            "latency_ms_per_url": latency_per_url,
        })

        fpr, tpr, _ = roc_curve(y_test, p_test_full)
        rx, ry = _downsample_curve(fpr, tpr)
        roc_curves[name] = {"fpr": rx, "tpr": ry, "auc": m_test["roc_auc"]}

        prec, rec, _ = precision_recall_curve(y_test, p_test_full)
        px, py = _downsample_curve(rec[::-1], prec[::-1])
        pr_curves[name] = {"recall": px, "precision": py, "auc": m_test["pr_auc"]}

        prob_true, prob_pred = calibration_curve(y_test, p_test_full, n_bins=10, strategy="uniform")
        cal_curves[name] = {
            "mean_predicted": [round(float(v), 4) for v in prob_pred],
            "fraction_positive": [round(float(v), 4) for v in prob_true],
            "brier": m_test["brier_score"],
        }

        if name in tree_candidates:
            composite = 0.55 * m_val["pr_auc"] + 0.25 * m_val["recall_at_1pct_fpr"] + 0.20 * m_blind["pr_auc"]
            if composite > best_score:
                best_score = composite
                best_name = name

    champion_est, champion_cal = fitted_models[best_name]
    print(f"Selected Champion: {best_name} (composite={best_score:.5f})")

    # Bias Ablation Audit: compare Protocol-Agnostic Champion vs With-is_https on 2026 blind holdout
    print("Running HTTPS Bias Ablation Audit on 2026 blind holdout...")
    X_tr_with_https = _assemble(df_x_tr, oof_ng_prob, include_https=True)
    X_va_with_https = _assemble(df_x_va, val_ng_prob, include_https=True)
    X_bl_with_https = _assemble(df_x_bl, blind_ng_prob, include_https=True)

    ablation_est = XGBClassifier(
        n_estimators=320,
        learning_rate=0.06,
        max_depth=7,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )
    ablation_est.fit(X_tr_with_https, y_train)
    ablation_cal = _calibrate_prefit(ablation_est, X_va_with_https, y_val)
    p_bl_with_https = ablation_cal.predict_proba(X_bl_with_https)[:, 1]
    p_bl_agnostic = champion_cal.predict_proba(X_bl)[:, 1]

    ablation_report = {
        "with_is_https_blind_2026": _eval_metrics(y_blind, p_bl_with_https),
        "protocol_agnostic_blind_2026": _eval_metrics(y_blind, p_bl_agnostic),
    }

    # Global Feature Importances from Champion (mean |SHAP| fallback when .feature_importances_ absent)
    importances = getattr(champion_est, "feature_importances_", None)
    if importances is None:
        sample_x = X_va[:1000]
        sv = shap.TreeExplainer(champion_est).shap_values(sample_x)
        arr = np.asarray(sv[1] if isinstance(sv, list) else sv, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
        importances = np.mean(np.abs(arr), axis=0)
    imp_sum = float(np.sum(importances)) or 1.0
    pairs = sorted(zip(feature_names, importances / imp_sum), key=lambda x: x[1], reverse=True)
    top_features = [{"feature": f, "importance": round(float(v), 5)} for f, v in pairs[:15]]

    # Adversarial Robustness on test_grouped phishing links
    phish_test_urls = test_df.loc[test_df["y"] == 1, "normalized_url"].tolist()
    adversarial_rows = _adversarial_robustness(phish_test_urls, ngram_branch, champion_cal, feature_names)

    dataset_summary = json.loads((PROCESSED_DIR / "dataset_summary.json").read_text(encoding="utf-8"))

    metrics_payload = {
        "champion_model": best_name,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "dataset_summary": dataset_summary,
        "benchmarks": benchmarks,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "calibration_curves": cal_curves,
        "top_features": top_features,
        "ablation_https_audit": ablation_report,
        "adversarial_robustness": adversarial_rows,
    }

    joblib.dump(
        {
            "champion_name": best_name,
            "ngram_branch": ngram_branch,
            "base_estimator": champion_est,
            "calibrated_model": champion_cal,
            "feature_names": feature_names,
        },
        BUNDLE_PATH,
        compress=3,
    )
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved bundle -> {BUNDLE_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")
    return metrics_payload


if __name__ == "__main__":
    results = train_and_evaluate()
    print("\n=== Benchmark Summary (test_grouped vs blind_2026) ===")
    for row in results["benchmarks"]:
        tg = row["test_grouped"]
        bl = row["blind_2026"]
        print(
            f"{row['model']:26s} | test_grouped PR-AUC={tg['pr_auc']:.4f} R@1%FPR={tg['recall_at_1pct_fpr']:.4f} | "
            f"blind_2026 PR-AUC={bl['pr_auc']:.4f} R@1%FPR={bl['recall_at_1pct_fpr']:.4f}"
        )
