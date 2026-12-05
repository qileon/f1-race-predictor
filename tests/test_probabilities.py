import numpy as np
import pandas as pd
import pytest

from f1predictor.eval.probabilities import (
    EVENTS,
    brier,
    evaluate_probabilities,
    grid_rate_probabilities,
    log_loss,
    reliability,
    uniform_probabilities,
)
from f1predictor.eval.splits import iter_races


def test_log_loss_and_brier_of_known_forecasts():
    p = np.array([0.8, 0.2])
    y = np.array([1, 0])

    assert log_loss(p, y) == pytest.approx(-np.log(0.8))
    assert brier(p, y) == pytest.approx(0.04)


def test_log_loss_is_finite_for_a_forecast_of_zero_that_happens():
    assert np.isfinite(log_loss(np.array([0.0]), np.array([1])))


def test_a_perfect_forecast_scores_zero_brier():
    assert brier(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0


def test_reliability_groups_forecasts_into_bins():
    p = np.array([0.02, 0.04, 0.55, 0.57, 0.95])
    y = np.array([0, 1, 1, 0, 1])

    table = reliability(p, y, edges=[0.0, 0.1, 0.5, 1.0])

    assert table["count"].tolist() == [2, 0, 3]
    assert table.loc[0, "mean_forecast"] == pytest.approx(0.03)
    assert table.loc[0, "observed"] == pytest.approx(0.5)
    assert table.loc[2, "observed"] == pytest.approx(2 / 3)
    assert np.isnan(table.loc[1, "observed"])


def test_events_are_win_podium_and_top_ten():
    finish = pd.Series([1, 2, 3, 4, 10, 11])
    flags = {name: rule(finish).tolist() for name, rule in EVENTS.items()}

    assert flags["win"] == [True, False, False, False, False, False]
    assert flags["podium"] == [True, True, True, False, False, False]
    assert flags["top10"] == [True, True, True, True, True, False]


def make_history(build_table, races=10, drivers=6):
    rows = []
    for round_ in range(1, races + 1):
        rows.append((2023, round_, [(f"d{i}", i + 1, i + 1, 0) for i in range(drivers)]))
    return build_table(rows)


def test_uniform_forecast_gives_every_driver_the_same_chance(build_table):
    table = make_history(build_table, races=1)
    race = next(iter_races(table, [2023]))[1]

    result = uniform_probabilities(None, race)

    assert result["p_win"].tolist() == pytest.approx([1 / 6] * 6)
    assert result["p_podium"].sum() == pytest.approx(3.0)
    assert result["p_top10"].sum() == pytest.approx(6.0)  # a field of six: everyone is in the top ten


def test_grid_rates_follow_how_often_each_grid_slot_won(build_table):
    table = make_history(build_table, races=10)
    history, race, _ = list(iter_races(table, [2023]))[-1]

    result = grid_rate_probabilities(history, race)

    by_grid = result.set_index(race["grid_position"]).sort_index()
    assert by_grid["p_win"].idxmax() == 1
    assert by_grid["p_win"].is_monotonic_decreasing
    assert result["p_win"].sum() == pytest.approx(1.0)
    assert result["p_podium"].sum() == pytest.approx(3.0)


def test_evaluation_has_one_row_per_driver_and_race_with_outcomes(build_table):
    table = make_history(build_table, races=4)

    rows = evaluate_probabilities(table, uniform_probabilities, [2023])

    assert len(rows) == 4 * 6
    assert {"season", "round", "driver_id", "p_win", "win", "podium", "top10"} <= set(rows.columns)
    assert rows.groupby("round")["win"].sum().tolist() == [1, 1, 1, 1]
    assert rows.groupby("round")["podium"].sum().tolist() == [3, 3, 3, 3]
