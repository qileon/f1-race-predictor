import numpy as np
import pandas as pd
import pytest

from f1predictor.models.plackett_luce import fit_weights, simulate_positions, summarize_positions


def simulated_races(weights, races=300, drivers=10, seed=0):
    """Races whose finishing order follows a Plackett-Luce model with the given weights."""
    rng = np.random.default_rng(seed)
    weights = np.asarray(weights, dtype=float)
    features, positions = [], []
    for _ in range(races):
        x = rng.normal(size=(drivers, len(weights)))
        noisy = x @ weights + rng.gumbel(size=drivers)
        order = np.argsort(-noisy)
        position = np.empty(drivers, dtype=int)
        position[order] = np.arange(1, drivers + 1)
        features.append(x)
        positions.append(position)
    return features, positions


def test_fit_recovers_the_weights_of_a_simulated_world():
    truth = [1.0, -0.5, 0.0]
    features, positions = simulated_races(truth)

    fitted = fit_weights(features, positions, ridge=0.1)

    assert fitted == pytest.approx(truth, abs=0.2)


def test_a_strong_ridge_shrinks_the_weights_towards_zero():
    features, positions = simulated_races([1.0, -0.5])

    weak = fit_weights(features, positions, ridge=0.1)
    strong = fit_weights(features, positions, ridge=1e5)

    assert np.abs(strong).max() < 0.05
    assert np.abs(strong).max() < np.abs(weak).max()


def test_fit_ignores_races_with_one_driver():
    features, positions = simulated_races([1.0])
    features.append(np.array([[0.3]]))
    positions.append(np.array([1]))

    assert fit_weights(features, positions, ridge=0.1).shape == (1,)


def test_simulated_positions_are_permutations_and_reproducible():
    utility = np.array([1.0, 0.5, 0.0, -1.0])

    first = simulate_positions(utility, simulations=200, seed=3)
    again = simulate_positions(utility, simulations=200, seed=3)

    assert first.shape == (200, 4)
    assert (np.sort(first, axis=1) == np.arange(1, 5)).all()
    assert (first == again).all()


def test_probabilities_sum_to_one_three_and_ten():
    utility = np.linspace(2, -2, 20)
    summary = summarize_positions(simulate_positions(utility, simulations=2000, seed=0))

    assert summary["p_win"].sum() == pytest.approx(1.0)
    assert summary["p_podium"].sum() == pytest.approx(3.0)
    assert summary["p_top10"].sum() == pytest.approx(10.0)


def test_a_stronger_driver_has_better_probabilities_and_finish():
    summary = summarize_positions(simulate_positions(np.array([2.0, 0.0, -2.0]), simulations=4000, seed=1))

    assert summary["p_win"].is_monotonic_decreasing
    assert summary["expected_finish"].is_monotonic_increasing
    assert summary.loc[0, "p_win"] > 0.7


def test_equal_drivers_share_the_win_equally():
    summary = summarize_positions(simulate_positions(np.zeros(4), simulations=20000, seed=2))

    assert summary["p_win"].tolist() == pytest.approx([0.25] * 4, abs=0.02)


def test_win_probability_matches_the_plackett_luce_formula():
    utility = np.array([1.0, 0.0, -1.0])
    summary = summarize_positions(simulate_positions(utility, simulations=40000, seed=4))

    expected = np.exp(utility) / np.exp(utility).sum()
    assert summary["p_win"].to_numpy() == pytest.approx(expected, abs=0.01)


def test_expected_points_follow_the_scoring_system():
    positions = np.array([[1, 2, 3], [1, 3, 2]])

    summary = summarize_positions(positions)

    assert summary["expected_points"].tolist() == pytest.approx([25.0, 16.5, 16.5])
    assert summary["finish_sd"].tolist() == pytest.approx([0.0, 0.5, 0.5])
    assert isinstance(summary, pd.DataFrame)
