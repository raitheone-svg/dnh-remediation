"""
Harm-risk estimator rhat(x, a) (manuscript Sec. III-C).

A calibrated probabilistic classifier that scores the probability an agent
action is harmful given incident context. Calibration (not the classifier's raw
confidence) is what the RCPS guarantee relies on, so we expose well-behaved
probability outputs and keep preprocessing leakage-safe: the scaler is fit on
the training split ONLY and applied to calibration/test.

Deliberately simple and dependency-light (gradient-boosted trees with a
logistic-regression fallback) so the estimator's *quality* is not the object of
study; the guarantee must hold even for a mediocre estimator, at the cost of
lower autonomy.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


@dataclass
class HarmEstimator:
    model: object
    scaler: StandardScaler
    kind: str

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        p = self.model.predict_proba(Xs)[:, 1]
        return np.clip(p, 0.0, 1.0)


def train_estimator(
    X_train: np.ndarray,
    y_train: np.ndarray,
    kind: str = "gbdt",
    seed: int = 0,
) -> HarmEstimator:
    """Fit rhat on the training split. `y_train` is the harmful-action indicator.

    Scaler is fit on training data only (prevents leakage into calibration/test).
    """
    scaler = StandardScaler().fit(X_train)
    Xs = scaler.transform(X_train)

    y = np.asarray(y_train).astype(int)
    # Guard against degenerate single-class training folds.
    if len(np.unique(y)) < 2:
        model = _ConstantProba(float(y.mean()))
        return HarmEstimator(model=model, scaler=scaler, kind="constant")

    if kind == "gbdt":
        model = GradientBoostingClassifier(random_state=seed, n_estimators=150,
                                           max_depth=3, learning_rate=0.08)
    elif kind == "logreg":
        model = LogisticRegression(max_iter=1000, C=1.0)
    else:
        raise ValueError(f"unknown estimator kind: {kind}")
    model.fit(Xs, y)
    return HarmEstimator(model=model, scaler=scaler, kind=kind)


class _ConstantProba:
    """Fallback that returns a constant positive-class probability."""

    def __init__(self, p: float):
        self.p = float(np.clip(p, 1e-3, 1 - 1e-3))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])
