import math

import pytest

from f1predictor.eval.baselines import championship_order
from f1predictor.eval.splits import history_before, pre_race_view
from f1predictor.features import FEATURE_GROUPS, form


def car(driver, team, grid, finish, points=0, status="Finished"):
    return {
        "driver_id": driver,
        "constructor_id": team,
        "grid_position": grid,
        "finish_position": finish,
        "points": points,
        "status": status,
    }


def features_for(table, season, round_):
    rows = table[(table["season"] == season) & (table["round"] == round_)]
    race = pre_race_view(rows)
    return race, form.compute(history_before(table, season, round_), race)


def value(features, race, driver, column):
    return features.loc[race.index[race["driver_id"] == driver][0], column]


@pytest.fixture
def table(build_table):
    return build_table(
        [
            (2024, 1, [car("d_a", "red", 2, 1, 25), car("d_b", "red", 3, 3, 15), car("d_c", "blue", 1, 2, 18)]),
            (2024, 2, [car("d_a", "red", 2, 3, 15), car("d_b", "red", 1, 5, 10), car("d_c", "blue", 3, 1, 25)]),
            (2024, 3, [car("d_a", "red", 1, 5, 0, "Engine"), car("d_b", "red", 2, 2, 18),
                       car("d_c", "blue", 3, 3, 15)]),
            (2024, 4, [car("d_a", "red", 1, 1), car("d_b", "red", 2, 2), car("d_c", "blue", 3, 3)]),
        ]
    )


def test_columns_and_dtype(table):
    race, features = features_for(table, 2024, 4)
    assert list(features.columns) == form.COLUMNS
    assert features.index.equals(race.index)
    assert (features.dtypes == "float64").all()


def test_driver_and_team_form(table):
    race, f = features_for(table, 2024, 4)

    assert value(f, race, "d_a", "driver_avg_finish_5") == pytest.approx(3.0)
    assert value(f, race, "d_a", "driver_avg_gain_5") == pytest.approx(-4 / 3)
    assert value(f, race, "d_a", "driver_dnf_rate_10") == pytest.approx(1 / 3)
    # red weekends averaged over both cars: 2.0, 4.0, 3.5
    assert value(f, race, "d_a", "team_avg_finish_5") == pytest.approx(9.5 / 3)
    assert value(f, race, "d_a", "team_avg_gain_5") == pytest.approx(-4 / 3)
    assert value(f, race, "d_a", "team_dnf_rate_10") == pytest.approx(1 / 6)
    # teammates share the team numbers but not the driver numbers
    assert value(f, race, "d_b", "team_avg_finish_5") == pytest.approx(9.5 / 3)
    assert value(f, race, "d_b", "driver_avg_finish_5") == pytest.approx(10 / 3)


def test_window_drops_the_oldest_start(build_table):
    finishes = [20, 1, 1, 1, 1, 1]
    table = build_table(
        [(2024, i + 1, [car("d_a", "red", 1, finish)]) for i, finish in enumerate(finishes)]
        + [(2024, 7, [car("d_a", "red", 1, 1)])]
    )
    race, f = features_for(table, 2024, 7)
    assert value(f, race, "d_a", "driver_avg_finish_5") == pytest.approx(1.0)


def test_rookie_and_new_team_have_nan_form(build_table):  # Review Focus 1
    table = build_table(
        [
            (2024, 1, [car("d_a", "red", 1, 1, 25)]),
            (2024, 2, [car("d_a", "red", 1, 1), car("d_new", "green", 2, 2)]),
        ]
    )
    race, f = features_for(table, 2024, 2)
    for column in form.COLUMNS[:6]:
        assert math.isnan(value(f, race, "d_new", column)), column
    assert value(f, race, "d_new", "points_before_race") == 0.0


def test_team_form_uses_the_current_constructor(build_table):  # Review Focus 4
    table = build_table(
        [
            (2024, 1, [car("d_x", "blue", 5, 10), car("d_z", "blue", 6, 5), car("d_y", "red", 1, 2)]),
            (2024, 2, [car("d_x", "blue", 5, 10), car("d_z", "blue", 6, 5), car("d_y", "red", 1, 2)]),
            (2024, 3, [car("d_x", "red", 2, 1), car("d_y", "red", 1, 2), car("d_z", "blue", 6, 5)]),
            (2024, 4, [car("d_x", "red", 2, 1), car("d_y", "red", 1, 2), car("d_z", "blue", 6, 5)]),
        ]
    )
    race, f = features_for(table, 2024, 4)
    # red weekends: round 1 -> 2.0, round 2 -> 2.0, round 3 -> (1 + 2) / 2
    assert value(f, race, "d_x", "team_avg_finish_5") == pytest.approx(11 / 6)
    # his own form still spans both teams: finishes 10, 10, 1
    assert value(f, race, "d_x", "driver_avg_finish_5") == pytest.approx(7.0)


def test_points_and_rank_match_the_championship_baseline(table):
    race, f = features_for(table, 2024, 4)
    history = history_before(table, 2024, 4)

    expected_points = -championship_order(history, race)
    assert f["points_before_race"].tolist() == expected_points.tolist()
    # totals: d_a 40, d_b 43, d_c 58
    assert [value(f, race, d, "championship_rank") for d in ("d_a", "d_b", "d_c")] == [3.0, 2.0, 1.0]


def test_form_is_registered():
    assert FEATURE_GROUPS["form"] is form
