"""Metric helpers used by the notebooks and the public API.

The competition metric is ROC-AUC.  Most fusion in this project happens in
rank space because model outputs live on very different scales.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Return ROC-AUC after basic shape and finite-value validation."""
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_score.shape}")
    if y_true.size == 0:
        raise ValueError("empty arrays")
    if not np.isfinite(y_score).all():
        raise ValueError("y_score contains NaN or inf")
    return float(roc_auc_score(y_true, y_score))


def rank_pct(values: np.ndarray) -> np.ndarray:
    """Map values to midpoint ranks in (0, 1), matching the notebook logic.

    Using ``rank - 0.5`` keeps every value strictly inside the open unit
    interval, which avoids infinities after logit/probit transforms.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("empty array")
    if not np.isfinite(values).all():
        raise ValueError("values contain NaN or inf")
    return (rankdata(values, method="average") - 0.5) / values.size


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of the two rank-percentile vectors.

    This is the same quantity used by the V13 gate (``rank_correlation`` in
    ``metrics_v13.json``); it measures how similarly two predictors order rows.
    """
    ra = rank_pct(a)
    rb = rank_pct(b)
    if ra.shape != rb.shape:
        raise ValueError(f"shape mismatch: {ra.shape} vs {rb.shape}")
    return float(np.corrcoef(ra, rb)[0, 1])
