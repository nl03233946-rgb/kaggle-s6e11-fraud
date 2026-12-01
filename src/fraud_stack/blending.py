"""Rank-space blending, nested weight selection, gating, and zero-risk parking.

The functions here are deliberately small and dependency-light so they can be
unit-tested without the competition data.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .metrics import rank_pct, roc_auc


def rank_blend(
    arrays: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Return a weighted average of rank-percentile vectors.

    Parameters
    ----------
    arrays:
        One or more prediction vectors of equal length.
    weights:
        Optional non-negative weights.  They are normalized to sum to one.
        ``None`` means equal weights.
    """
    if not arrays:
        raise ValueError("at least one array is required")
    ranked = [rank_pct(a) for a in arrays]
    n = ranked[0].size
    if any(r.size != n for r in ranked):
        raise ValueError("all arrays must have the same length")

    if weights is None:
        w = np.ones(len(ranked), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.size != len(ranked):
            raise ValueError(f"expected {len(ranked)} weights, got {w.size}")
        if not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("weights must be finite and non-negative")
    if w.sum() <= 0:
        raise ValueError("weights must sum to a positive value")
    w = w / w.sum()
    return np.sum([wi * r for wi, r in zip(w, ranked)], axis=0)


def nested_weight_search(
    base_oof: np.ndarray,
    new_oof: np.ndarray,
    y_true: np.ndarray,
    weights: Sequence[float] | None = None,
    n_splits: int = 5,
    seed: int = 777,
) -> dict:
    """Select a blend weight with a nested (meta-fold) procedure.

    ``weights`` is the weight on the **base** prediction (for this project,
    V11).  Thus ``1.0`` means base-only and ``0.0`` means new-only, matching
    the convention in ``metrics_v13.json``.

    For each meta-fold, the best weight is chosen on the meta-train rows and
    applied to the held-out rows.  The reported ``nested_auc`` is computed on
    the concatenated held-out predictions.  ``best_weight_full`` is the best
    weight on all OOF rows and is reported for diagnostics only.
    """
    base = rank_pct(base_oof)
    new = rank_pct(new_oof)
    y_true = np.asarray(y_true).astype(int).ravel()
    if base.shape != new.shape or base.shape != y_true.shape:
        raise ValueError("base_oof, new_oof and y_true must have the same shape")

    if weights is None:
        weights = np.linspace(0.0, 1.0, 21)
    weights = np.asarray(weights, dtype=np.float64).ravel()
    if weights.size < 2:
        raise ValueError("need at least two candidate weights")
    if not np.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
        raise ValueError("weights must lie in [0, 1]")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    nested_pred = np.zeros(base.size, dtype=np.float64)
    fold_weights: list[float] = []

    for train_idx, valid_idx in skf.split(base.reshape(-1, 1), y_true):
        train_scores = [
            roc_auc(y_true[train_idx], w * base[train_idx] + (1.0 - w) * new[train_idx])
            for w in weights
        ]
        best_w = float(weights[int(np.argmax(train_scores))])
        fold_weights.append(best_w)
        nested_pred[valid_idx] = best_w * base[valid_idx] + (1.0 - best_w) * new[valid_idx]

    full_scores = [roc_auc(y_true, w * base + (1.0 - w) * new) for w in weights]
    best_weight_full = float(weights[int(np.argmax(full_scores))])

    return {
        "nested_auc": float(roc_auc(y_true, nested_pred)),
        "best_weight_full": best_weight_full,
        "fold_weights": fold_weights,
        "base_auc": float(roc_auc(y_true, base)),
        "new_auc": float(roc_auc(y_true, new)),
    }


def evaluate_gate(
    new_auc: float,
    base_auc: float,
    rank_corr: float,
    nested_auc: float,
    min_new_auc: float = 0.9500,
    max_corr: float = 0.995,
    min_gain: float = 0.00002,
) -> dict:
    """Evaluate whether a new model is allowed to replace the safe baseline.

    The gate is intentionally strict: a new model must be strong on its own,
    sufficiently decorrelated, and improve the nested blend by a margin.
    """
    reasons: list[str] = []
    if new_auc < min_new_auc:
        reasons.append(f"new AUC {new_auc:.6f} < {min_new_auc:.6f}")
    if rank_corr > max_corr:
        reasons.append(f"rank correlation {rank_corr:.6f} > {max_corr:.6f}")
    if nested_auc <= base_auc + min_gain:
        reasons.append(
            f"nested gain {nested_auc - base_auc:+.8f} <= {min_gain:.8f}"
        )
    return {
        "passed": not reasons,
        "reasons": reasons,
        "new_auc": float(new_auc),
        "base_auc": float(base_auc),
        "rank_correlation": float(rank_corr),
        "nested_auc": float(nested_auc),
        "nested_gain": float(nested_auc - base_auc),
    }


def park_zero_risk(scores: np.ndarray, mask: np.ndarray, offset: float = 2.0) -> np.ndarray:
    """Push masked rows below every unmasked row, then re-rank.

    This mirrors the "zero-risk parking" used by public S6E11 notebooks for
    deterministic zero-fraud zones.  It is included as an auditable baseline,
    not as a recommendation: on a strong model the OOF gain is tiny and a
    single missed fraud can cost more than the gain.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    mask = np.asarray(mask, dtype=bool).ravel()
    if scores.shape != mask.shape:
        raise ValueError("scores and mask must have the same shape")
    ranked = rank_pct(scores).copy()
    ranked[mask] -= float(offset)
    return rank_pct(ranked)
