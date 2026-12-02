import pandas as pd
import pytest

from f1predictor.eval.baselines import championship_order, grid_order, previous_race_order
from f1predictor.eval.splits import history_before, pre_race_view

BASELINES = [grid_order, championship_order, previous_race_order]


def split(table, season, round_):
    """(history, race) for one race of `table`, as a predictor would receive them."""
    history = history_before(table, season, round_)
    rows = table[(table["season"] == season) & (table["round"] == round_)]
    return history, pre_race_view(rows)


def scores(series):
    return series.to_dict()


@pytest.fixture
def table(build_table):
    return build_table(
        [
            # 2023: d_c dominates
            (2023, 1, [("d_a", 2, 2, 18), ("d_b", 3, 3, 15), ("d_c", 1, 1, 25)]),
            (2023, 2, [("d_a", 2, 2, 18), ("d_b", 3, 3, 15), ("d_c", 1, 1, 25)]),
            # 2024: d_a leads after two races
            (2024, 1, [("d_a", 1, 1, 25), ("d_b", 2, 2, 18), ("d_c", 3, 3, 15)]),
            (2024, 2, [("d_a", 2, 1, 25), ("d_b", 3, 3, 15), ("d_c", 1, 2, 18)]),
            (2024, 3, [("d_a", 1, 1, 25), ("d_b", 3, 2, 18), ("d_c", 2, 3, 15)]),
        ]
    )


def test_grid_order_scores_equal_grid_position(table):
    history, race = split(table, 2024, 3)
    assert scores(grid_order(history, race)) == {
        i: float(g) for i, g in zip(race.index, race["grid_position"])
    }


def test_championship_order_uses_current_season_points(table):
    history, race = split(table, 2024, 3)
    result = championship_order(history, race)
    by_driver = dict(zip(race["driver_id"], result))
    # 2024 totals after two races: d_a 50, d_b 33, d_c 33 (2023 totals must not leak in)
    assert by_driver == {"d_a": -50.0, "d_b": -33.0, "d_c": -33.0}


def test_championship_round_one_falls_back_to_previous_season(table):  # Review Focus 2
    history, race = split(table, 2024, 1)
    by_driver = dict(zip(race["driver_id"], championship_order(history, race)))
    assert by_driver == {"d_a": -36.0, "d_b": -30.0, "d_c": -50.0}  # 2023 totals


def test_championship_first_ever_race_ties_everyone(table):  # Review Focus 2
    history, race = split(table, 2023, 1)
    assert history.empty
    assert set(championship_order(history, race)) == {0.0}


def test_previous_race_order_uses_each_drivers_most_recent_race(build_table):
    table = build_table(
        [
            (2024, 1, [("d_a", 1, 2, 18), ("d_b", 2, 1, 25), ("d_c", 3, 3, 15)]),
            (2024, 2, [("d_a", 1, 1, 25), ("d_b", 2, 2, 18)]),  # d_c skipped this race
            (2024, 3, [("d_a", 1, 1, 25), ("d_b", 2, 2, 18), ("d_c", 3, 3, 15)]),
        ]
    )
    history, race = split(table, 2024, 3)
    by_driver = dict(zip(race["driver_id"], previous_race_order(history, race)))
    assert by_driver == {"d_a": 1.0, "d_b": 2.0, "d_c": 3.0}  # d_c from round 1


def test_previous_race_order_unseen_driver_ranked_last(build_table):  # Review Focus 4
    table = build_table(
        [
            (2024, 1, [("d_a", 1, 1, 25), ("d_b", 2, 2, 18)]),
            (2024, 2, [("d_a", 1, 1, 25), ("d_b", 2, 2, 18), ("d_new", 3, 3, 15)]),
        ]
    )
    history, race = split(table, 2024, 2)
    by_driver = dict(zip(race["driver_id"], previous_race_order(history, race)))
    assert by_driver["d_new"] == 4.0  # field size 3 + 1
    assert by_driver["d_new"] > max(by_driver["d_a"], by_driver["d_b"])


@pytest.mark.parametrize("baseline", BASELINES)
def test_baselines_handle_field_size_change_without_error(build_table, baseline):  # Review Focus 4
    table = build_table(
        [
            (2024, 1, [("d_a", 1, 1, 25), ("d_b", 2, 2, 18), ("d_gone", 3, 3, 15)]),
            (2024, 2, [("d_a", 1, 1, 25), ("d_b", 2, 3, 15), ("d_new", 3, 2, 18), ("d_x", 4, 4, 12)]),
        ]
    )
    history, race = split(table, 2024, 2)

    result = baseline(history, race)

    assert result.index.equals(race.index)
    assert not result.isna().any()
    assert result.dtype == "float64"


@pytest.mark.parametrize("baseline", BASELINES)
def test_baselines_work_with_empty_history(table, baseline):
    history, race = split(table, 2023, 1)
    result = baseline(history, race)
    assert result.index.equals(race.index)
    assert not result.isna().any()
