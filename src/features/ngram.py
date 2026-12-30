"""Layer 2: Protocol-agnostic character n-gram subword URL risk branch."""

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold


_STRIP_SCHEME_WWW_RE = re.compile(r"^https?://(?:www\.)?", re.IGNORECASE)


def sanitize_url_for_ngrams(url: str) -> str:
    """
    Strip scheme (http/https) and leading 'www.' before char n-gram extraction
    so the subword model cannot cheat on HTTPS or homepage-string dataset artifacts.
    """
    cleaned = (url or "").strip().lower()
    return _STRIP_SCHEME_WWW_RE.sub("", cleaned)


class CharNGramBranch:
    """TF-IDF character n-gram model producing calibrated log-odds features for stacking."""

    def __init__(self, max_features: int = 35000, c_reg: float = 1.5) -> None:
        self.vectorizer = TfidfVectorizer(
            preprocessor=sanitize_url_for_ngrams,
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=4,
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.clf = LogisticRegression(
            C=c_reg,
            max_iter=600,
            solver="saga",
            class_weight="balanced",
            random_state=42,
        )

    def fit_oof_and_full(
        self,
        urls: list[str],
        y: np.ndarray,
        groups: np.ndarray,
        n_splits: int = 5,
    ) -> np.ndarray:
        """Generate domain-grouped out-of-fold probabilities, then fit on all training data."""
        oof_probs = np.zeros(len(urls), dtype=np.float64)
        sgkf = StratifiedGroupKFold(n_splits=n_splits)
        url_arr = np.asarray(urls)

        for train_idx, val_idx in sgkf.split(url_arr, y, groups):
            vec = TfidfVectorizer(
                preprocessor=sanitize_url_for_ngrams,
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=4,
                max_features=self.vectorizer.max_features,
                sublinear_tf=True,
                dtype=np.float32,
            )
            X_tr = vec.fit_transform(url_arr[train_idx])
            X_va = vec.transform(url_arr[val_idx])
            fold_clf = LogisticRegression(
                C=self.clf.C,
                max_iter=600,
                solver="saga",
                class_weight="balanced",
                random_state=42,
            )
            fold_clf.fit(X_tr, y[train_idx])
            oof_probs[val_idx] = fold_clf.predict_proba(X_va)[:, 1]

        X_full = self.vectorizer.fit_transform(urls)
        self.clf.fit(X_full, y)
        return oof_probs

    def predict_proba_positive(self, urls: list[str]) -> np.ndarray:
        """Return positive-class probabilities for a batch of URLs."""
        X = self.vectorizer.transform(urls)
        return self.clf.predict_proba(X)[:, 1]

    def top_ngram_tokens(self, url: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Return highest-weight contributing n-grams for explainability chips."""
        X = self.vectorizer.transform([url])
        if X.nnz == 0:
            return []
        feature_names = self.vectorizer.get_feature_names_out()
        coefs = self.clf.coef_[0]
        indices = X.indices
        data = X.data
        contribs = [(str(feature_names[idx]).strip(), float(val * coefs[idx])) for idx, val in zip(indices, data)]
        contribs = [c for c in contribs if len(c[0]) >= 3]
        contribs.sort(key=lambda x: abs(x[1]), reverse=True)
        return contribs[:top_k]
