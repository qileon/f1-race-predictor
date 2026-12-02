"""Rank metrics for one race.

Every function takes `pred_pos` and `true_pos`: the predicted and the actual
finishing position of each driver (1 = best), as aligned 1-D sequences. Predicted
positions must already be unique (ties broken); see eval.runner.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _prepare(pred_pos, true_pos) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred_pos, dtype=float)
    true = np.asarray(true_pos, dtype=float)
    if pred.ndim != 1 or pred.shape != true.shape:
        raise ValueError(f"expected two 1-D sequences of equal length, got {pred.shape} and {true.shape}")
    return pred, true


def spearman(pred_pos, true_pos) -> float:
    """Spearman rank correlation; NaN if either side is constant."""
    pred, true = _prepare(pred_pos, true_pos)
    if len(pred) < 2 or np.ptp(pred) == 0 or np.ptp(true) == 0:
        return float("nan")
    return float(stats.spearmanr(pred, true).statistic)


def kendall(pred_pos, true_pos) -> float:
    """Kendall tau; NaN if either side is constant."""
    pred, true = _prepare(pred_pos, true_pos)
    if len(pred) < 2 or np.ptp(pred) == 0 or np.ptp(true) == 0:
        return float("nan")
    return float(stats.kendalltau(pred, true).statistic)


def mean_abs_position_error(pred_pos, true_pos) -> float:
    pred, true = _prepare(pred_pos, true_pos)
    return float(np.mean(np.abs(pred - true)))


def ndcg(pred_pos, true_pos, k: int = 10) -> float:
    """NDCG@k where a driver's relevance is n - true_pos + 1 (winner = n)."""
    pred, true = _prepare(pred_pos, true_pos)
    n = len(true)
    relevance = n - true + 1
    discounts = 1.0 / np.log2(np.arange(2, min(k, n) + 2))
    predicted_order = np.argsort(pred, kind="stable")
    gains = relevance[predicted_order][:k]
    ideal = np.sort(relevance)[::-1][:k]
    return float(np.sum(gains * discounts[: len(gains)]) / np.sum(ideal * discounts[: len(ideal)]))


def winner_hit(pred_pos, true_pos) -> bool:
    """True if the driver predicted to win is the actual winner."""
    pred, true = _prepare(pred_pos, true_pos)
    return bool(np.argmin(pred) == np.argmin(true))


def podium_overlap(pred_pos, true_pos) -> int:
    """How many of the actual top three are in the predicted top three (0 to 3)."""
    pred, true = _prepare(pred_pos, true_pos)
    return int(np.sum((pred <= 3) & (true <= 3)))
