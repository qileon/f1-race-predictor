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


def staged_races(weights, scales, races=400, drivers=12, seed=0):
    """Races where the k-th place is chosen with a sharpness of scales[min(k, len - 1)]."""
    rng = np.random.default_rng(seed)
    weights = np.asarray(weights, dtype=float)
    features, positions = [], []
    for _ in range(races):
        x = rng.normal(size=(drivers, len(weights)))
        position = simulate_positions(x @ weights, 1, seed=int(rng.integers(1 << 30)), stage_scales=scales)[0]
        features.append(x)
        positions.append(position)
    return features, positions


def test_staged_fit_recovers_how_much_less_predictable_the_back_is():
    from f1predictor.models.plackett_luce import fit_staged

    truth_scales = [1.0, 0.5, 0.25]
    features, positions = staged_races([1.5, -0.7], truth_scales)

    weights, scales = fit_staged(features, positions, ridge=0.1, stages=3)

    assert weights == pytest.approx([1.5, -0.7], abs=0.3)
    assert scales == pytest.approx(truth_scales, abs=0.15)
    assert scales[0] == 1.0


def test_staged_fit_with_one_stage_matches_the_plain_fit():
    from f1predictor.models.plackett_luce import fit_staged

    features, positions = simulated_races([1.0, -0.5])

    weights, scales = fit_staged(features, positions, ridge=0.1, stages=1)

    assert weights == pytest.approx(fit_weights(features, positions, ridge=0.1), abs=1e-3)
    assert scales.tolist() == [1.0]


def test_sharp_early_stages_make_the_winner_certain_and_the_rest_random():
    utility = np.array([2.0, 1.0, 0.0, -1.0])
    positions = simulate_positions(utility, simulations=4000, seed=0, stage_scales=[8.0, 0.0])
    summary = summarize_positions(positions)

    assert summary.loc[0, "p_win"] > 0.99
    assert summary["expected_finish"].iloc[1:].tolist() == pytest.approx([3.0] * 3, abs=0.1)
    assert (np.sort(positions, axis=1) == np.arange(1, 5)).all()
