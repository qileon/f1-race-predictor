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


def simulate_positions(utility: np.ndarray, simulations: int, seed: int = 0) -> np.ndarray:
    """Finishing positions (1 = winner) of `simulations` races, shape (simulations, drivers)."""
    utility = np.asarray(utility, dtype=float)
    rng = np.random.default_rng(seed)
    noisy = utility + rng.gumbel(size=(simulations, len(utility)))
    order = np.argsort(-noisy, axis=1, kind="stable")
    positions = np.empty_like(order)
    rows = np.arange(simulations)[:, None]
    positions[rows, order] = np.arange(1, len(utility) + 1)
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
