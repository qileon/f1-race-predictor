"""A Plackett-Luce model of the finishing order, fitted by maximum likelihood and simulated.

Every driver has a strength (a utility), a linear function of his pre-race features.
The finishing order is the order of strength plus independent Gumbel noise, which is
exactly a Plackett-Luce model: the chance that a driver is the best of the drivers
still in the running is `exp(utility) / sum(exp(utility))` over them.

Because it is a probability model, simulating many races from it gives the chance
of a win, a podium and a top-10 finish, and the spread of the finishing position.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Points of the current scoring system (no fastest-lap point, no sprints).
POINTS = np.array([25, 18, 15, 12, 10, 8, 6, 4, 2, 1], dtype=float)


def _race_loglik(weights: np.ndarray, x: np.ndarray, position: np.ndarray) -> tuple[float, np.ndarray]:
    """Log-likelihood of one finishing order and its gradient with respect to the weights."""
    order = np.argsort(position, kind="stable")
    x = x[order]
    utility = x @ weights
    utility = utility - utility.max()
    e = np.exp(utility)
    # tail sums over the drivers who finished at or behind each place
    tail = np.cumsum(e[::-1])[::-1]
    weighted = np.cumsum((e[:, None] * x)[::-1], axis=0)[::-1]
    loglik = float(np.sum(utility - np.log(tail)))
    gradient = np.sum(x - weighted / tail[:, None], axis=0)
    return loglik, gradient


def fit_weights(
    features: Sequence[np.ndarray],
    positions: Sequence[np.ndarray],
    ridge: float,
) -> np.ndarray:
    """Weights that maximise the Plackett-Luce likelihood of the finishing orders.

    `features[i]` is the (drivers x columns) matrix of race `i` and `positions[i]`
    the finishing position of each driver (1 = winner, all different). A ridge
    penalty of `ridge / 2 * |w|^2` keeps the weights small. Races of one driver
    say nothing about strength and are skipped.
    """
    races = [(np.asarray(x, dtype=float), np.asarray(p)) for x, p in zip(features, positions) if len(p) > 1]
    if not races:
        raise ValueError("no race with at least two drivers to fit")
    n_columns = races[0][0].shape[1]

    def objective(weights: np.ndarray) -> tuple[float, np.ndarray]:
        total, gradient = 0.0, np.zeros(n_columns)
        for x, position in races:
            loglik, grad = _race_loglik(weights, x, position)
            total += loglik
            gradient += grad
        return -total + 0.5 * ridge * weights @ weights, -gradient + ridge * weights

    result = minimize(objective, np.zeros(n_columns), jac=True, method="L-BFGS-B")
    return result.x


# A weak penalty on the log of the stage scales keeps a stage nobody can predict from drifting to zero.
SCALE_RIDGE = 0.01


def fit_staged(
    features: Sequence[np.ndarray],
    positions: Sequence[np.ndarray],
    ridge: float,
    stages: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Weights and a sharpness per stage of the finishing order.

    The same model as `fit_weights`, except that the k-th place is chosen with the
    utilities multiplied by `scales[min(k, stages - 1)]`. The first stage has the
    scale 1, which fixes the size of the weights; the others are free, so the model
    can learn that the front of the order follows the strengths closely while the
    back, full of retirements, is much closer to random.
    """
    races = [(np.asarray(x, dtype=float), np.asarray(p)) for x, p in zip(features, positions) if len(p) > 1]
    if not races:
        raise ValueError("no race with at least two drivers to fit")
    n_races, n_max, n_columns = len(races), max(len(p) for _, p in races), races[0][0].shape[1]

    x = np.zeros((n_races, n_max, n_columns))
    valid = np.zeros((n_races, n_max), dtype=bool)
    for index, (features_of_race, position) in enumerate(races):
        order = np.argsort(position, kind="stable")
        x[index, : len(order)] = features_of_race[order]
        valid[index, : len(order)] = True

    stage_of = np.minimum(np.arange(n_max), stages - 1)
    behind = np.arange(n_max)[None, :] >= np.arange(n_max)[:, None]  # behind[k, j]: j is not ahead of place k
    in_play = behind[None, :, :] & valid[:, None, :]

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        weights, log_scale = params[:n_columns], np.concatenate([[0.0], params[n_columns:]])
        scale_of_stage = np.exp(log_scale)
        scale = scale_of_stage[stage_of]
        utility = x @ weights

        logits = np.where(in_play, scale[None, :, None] * utility[:, None, :], -np.inf)
        peak = logits.max(axis=2, keepdims=True)
        peak = np.where(np.isfinite(peak), peak, 0.0)
        weight = np.exp(logits - peak)
        total = weight.sum(axis=2, keepdims=True)
        share = weight / np.where(total > 0, total, 1.0)
        log_total = peak[..., 0] + np.log(np.where(total[..., 0] > 0, total[..., 0], 1.0))

        loglik = np.sum(valid * (scale[None, :] * utility - log_total))

        d_utility = valid * scale[None, :] - np.einsum("k,rkj->rj", scale, share)
        d_weights = np.einsum("rj,rjd->d", d_utility, x)
        expected_utility = np.einsum("rkj,rj->rk", share, utility)
        d_scale = np.sum(valid * (utility - expected_utility), axis=0)  # per place
        d_stage = np.zeros(stages)
        np.add.at(d_stage, stage_of, d_scale)
        d_log_scale = (d_stage * scale_of_stage)[1:]

        value = -loglik + 0.5 * ridge * weights @ weights + 0.5 * SCALE_RIDGE * log_scale @ log_scale
        gradient = np.concatenate(
            [-d_weights + ridge * weights, -d_log_scale + SCALE_RIDGE * log_scale[1:]]
        )
        return value, gradient

    start = np.zeros(n_columns + stages - 1)
    result = minimize(objective, start, jac=True, method="L-BFGS-B")
    weights = result.x[:n_columns]
    scales = np.exp(np.concatenate([[0.0], result.x[n_columns:]]))
    return weights, scales


def simulate_positions(
    utility: np.ndarray,
    simulations: int,
    seed: int = 0,
    stage_scales: Sequence[float] | None = None,
) -> np.ndarray:
    """Finishing positions (1 = winner) of `simulations` races, shape (simulations, drivers).

    With `stage_scales`, the k-th place is drawn with the utilities multiplied by
    `stage_scales[min(k, len - 1)]` (k from 0): a large scale makes that place
    follow the strengths closely, a small one makes it nearly random.
    """
    utility = np.asarray(utility, dtype=float)
    rng = np.random.default_rng(seed)
    if stage_scales is not None:
        return _simulate_staged(utility, simulations, rng, np.asarray(stage_scales, dtype=float))
    noisy = utility + rng.gumbel(size=(simulations, len(utility)))
    order = np.argsort(-noisy, axis=1, kind="stable")
    positions = np.empty_like(order)
    rows = np.arange(simulations)[:, None]
    positions[rows, order] = np.arange(1, len(utility) + 1)
    return positions


def _simulate_staged(
    utility: np.ndarray, simulations: int, rng: np.random.Generator, scales: np.ndarray
) -> np.ndarray:
    """Draw the places one after another from the drivers still in the running."""
    n = len(utility)
    positions = np.empty((simulations, n), dtype=int)
    remaining = np.ones((simulations, n), dtype=bool)
    rows = np.arange(simulations)
    for place in range(n):
        scale = scales[min(place, len(scales) - 1)]
        score = scale * utility + rng.gumbel(size=(simulations, n))
        score[~remaining] = -np.inf
        chosen = np.argmax(score, axis=1)
        positions[rows, chosen] = place + 1
        remaining[rows, chosen] = False
    return positions


def summarize_positions(positions: np.ndarray) -> pd.DataFrame:
    """Probabilities and finishing statistics of every driver from simulated positions."""
    positions = np.asarray(positions)
    points = np.zeros(positions.max() + 1)
    points[1 : 1 + len(POINTS)] = POINTS[: len(points) - 1]
    return pd.DataFrame(
        {
            "p_win": (positions == 1).mean(axis=0),
            "p_podium": (positions <= 3).mean(axis=0),
            "p_top10": (positions <= 10).mean(axis=0),
            "expected_finish": positions.mean(axis=0),
            "finish_sd": positions.std(axis=0),
            "expected_points": points[positions].mean(axis=0),
        }
    )
