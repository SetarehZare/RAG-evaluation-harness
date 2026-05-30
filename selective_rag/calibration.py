"""Trained confidence calibrator.

Fuses heterogeneous confidence signals (retrieval max-score, score margin,
verbalized confidence, self-consistency agreement, ...) into a single calibrated
P(answer is correct). Uses sklearn's CalibratedClassifierCV so the calibration map
is fit with internal cross-validation rather than on the training predictions
directly, which keeps it from overfitting.

Isotonic calibration needs a few hundred labeled examples to behave; below that,
pass ``method="sigmoid"`` (Platt scaling).
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Suggested feature order for X; the calibrator itself is agnostic to column meaning.
DEFAULT_FEATURES = (
    "retrieval_max_score",
    "retrieval_score_margin",
    "retrieval_top_k_mean",
    "verbalized_confidence",
    "self_consistency_agreement",
)


class ConfidenceCalibrator:
    def __init__(self, method: str = "isotonic", cv: int = 5) -> None:
        if method not in {"isotonic", "sigmoid"}:
            raise ValueError("method must be 'isotonic' or 'sigmoid'")
        base = Pipeline(
            [
                ("scale", StandardScaler()),
                ("lr", LogisticRegression(max_iter=1000)),
            ]
        )
        self._model = CalibratedClassifierCV(estimator=base, method=method, cv=cv)
        self._method = method
        self._fitted = False

    def fit(
        self, X: NDArray[np.float64], y: NDArray[np.bool_] | NDArray[np.int_]
    ) -> "ConfidenceCalibrator":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(int)
        if X.ndim != 2:
            raise ValueError("X must be 2-D (n_samples, n_features)")
        if len(np.unique(y)) < 2:
            raise ValueError("y must contain both correct and incorrect labels")
        if self._method == "isotonic" and len(y) < 200:
            logger.warning(
                "isotonic calibration with %d samples may overfit; "
                "consider method='sigmoid'",
                len(y),
            )
        self._model.fit(X, y)
        self._fitted = True
        return self

    def predict_confidence(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if not self._fitted:
            raise RuntimeError("calibrator is not fitted")
        X = np.asarray(X, dtype=np.float64)
        return self._model.predict_proba(X)[:, 1]
