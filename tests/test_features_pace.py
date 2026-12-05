import math

import pytest

from f1predictor.eval.splits import history_before, pre_race_view
from f1predictor.features import FEATURE_GROUPS, pace


def car(driver, team, time, grid=1, finish=1):
    return {
        "driver_id": driver,
        "constructor_id": team,
        "qualifying_time": time,
        "grid_position": grid,
        "finish_position": finish,
    }


def features_for(table, season, round_):
    rows = table[(table["season"] == season) & (table["round"] == round_)]
    race = pre_race_view(rows)
    return race, pace.compute(history_before(table, season, round_), race)


def value(features, race, driver, column):
    return features.loc[race.index[race["driver_id"] == driver][0], column]


def test_columns_and_dtype(build_table):
    table = build_table([(2024, 1, [car("d_a", "red", 90.0)]), (2024, 2, [car("d_a", "red", 90.0)])])
    race, features = features_for(table, 2024, 2)
    assert list(features.columns) == pace.COLUMNS
    assert features.index.equals(race.index)
    assert (features.dtypes == "float64").all()


def test_gap_to_pole_is_a_percentage_of_the_pole_time(build_table):
    table = build_table(
        [(2024, 1, [car("d_a", "red", 90.0), car("d_b", "red", 90.45), car("d_c", "blue", 91.8)])]
    )
    race, f = features_for(table, 2024, 1)

    assert value(f, race, "d_a", "quali_gap_pct") == pytest.approx(0.0)
    assert value(f, race, "d_b", "quali_gap_pct") == pytest.approx(0.5)
    assert value(f, race, "d_c", "quali_gap_pct") == pytest.approx(2.0)


def test_team_gap_is_the_quickest_car_of_the_team(build_table):
    table = build_table(
        [(2024, 1, [car("d_a", "red", 90.0), car("d_b", "red", 90.45), car("d_c", "blue", 91.8), car("d_d", "blue", 92.7)])]
    )
    race, f = features_for(table, 2024, 1)

    assert value(f, race, "d_b", "team_quali_gap_pct") == pytest.approx(0.0)
    assert value(f, race, "d_d", "team_quali_gap_pct") == pytest.approx(2.0)


def test_missing_time_gives_nan_for_the_driver_but_not_for_a_team_with_another_car(build_table):  # Review Focus 1
    table = build_table(
        [(2024, 1, [car("d_a", "red", 90.0), car("d_b", "red", None), car("d_c", "blue", None)])]
    )
    race, f = features_for(table, 2024, 1)

    assert math.isnan(value(f, race, "d_b", "quali_gap_pct"))
    assert value(f, race, "d_b", "team_quali_gap_pct") == pytest.approx(0.0)
    assert math.isnan(value(f, race, "d_c", "team_quali_gap_pct"))


def test_recent_gaps_of_the_driver_and_of_the_team(build_table):
    # d_a is on pole every time; d_b and d_c share blue, d_b is quicker
    table = build_table(
        [
            (2024, 1, [car("d_a", "red", 90.0), car("d_b", "blue", 90.45), car("d_c", "blue", 92.0)]),
            (2024, 2, [car("d_a", "red", 90.0), car("d_b", "blue", 91.35), car("d_c", "blue", 92.0)]),
            (2024, 3, [car("d_a", "red", 90.0), car("d_b", "blue", 90.9), car("d_c", "blue", 92.0)]),
            (2024, 4, [car("d_a", "red", 90.0), car("d_b", "blue", 90.5), car("d_c", "blue", 92.0)]),
        ]
    )
    race, f = features_for(table, 2024, 4)

    assert value(f, race, "d_a", "driver_quali_gap_5") == pytest.approx(0.0)
    assert value(f, race, "d_b", "driver_quali_gap_5") == pytest.approx(1.0)  # 0.5, 1.5, 1.0
    # blue weekends use the quickest car, which is d_b's gap
    assert value(f, race, "d_c", "team_quali_gap_5") == pytest.approx(1.0)
    # teammates share the team number but not the driver number
    assert value(f, race, "d_c", "driver_quali_gap_5") > 2.0


def test_window_drops_the_oldest_gap(build_table):
    races = [(2024, 1, [car("d_a", "red", 90.0), car("d_b", "blue", 99.0)])]
    races += [(2024, i, [car("d_a", "red", 90.0), car("d_b", "blue", 90.9)]) for i in range(2, 7)]
    races.append((2024, 7, [car("d_a", "red", 90.0), car("d_b", "blue", 90.9)]))
    race, f = features_for(build_table(races), 2024, 7)

    assert value(f, race, "d_b", "driver_quali_gap_5") == pytest.approx(1.0)
    assert value(f, race, "d_b", "team_quali_gap_5") == pytest.approx(1.0)


def test_rookie_and_new_team_have_nan_recent_gaps(build_table):  # Review Focus 1
    table = build_table(
        [
            (2024, 1, [car("d_a", "red", 90.0)]),
            (2024, 2, [car("d_a", "red", 90.0), car("d_new", "green", 91.0)]),
        ]
    )
    race, f = features_for(table, 2024, 2)

    assert math.isnan(value(f, race, "d_new", "driver_quali_gap_5"))
    assert math.isnan(value(f, race, "d_new", "team_quali_gap_5"))
    assert value(f, race, "d_new", "quali_gap_pct") == pytest.approx(100 * 1.0 / 90.0)


def test_team_gap_uses_the_current_constructor(build_table):  # Review Focus 4
    table = build_table(
        [
            (2024, 1, [car("d_p", "red", 90.0), car("d_x", "blue", 95.0)]),
            (2024, 2, [car("d_p", "red", 90.0), car("d_x", "blue", 95.0)]),
            (2024, 3, [car("d_p", "red", 90.0), car("d_x", "red", 90.9)]),
        ]
    )
    race, f = features_for(table, 2024, 3)

    # red weekends were always on pole through d_p: the team gap is 0, blue's 5.6% is not red's history
    assert value(f, race, "d_x", "team_quali_gap_5") == pytest.approx(0.0)
    assert value(f, race, "d_x", "driver_quali_gap_5") == pytest.approx(100 * 5.0 / 90.0)


def test_pace_is_registered():
    assert FEATURE_GROUPS["pace"] is pace
