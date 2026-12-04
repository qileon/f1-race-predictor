import math

import pytest

from f1predictor.eval.splits import history_before, pre_race_view
from f1predictor.features import FEATURE_GROUPS, track


def car(driver, team, grid, finish):
    return {
        "driver_id": driver,
        "constructor_id": team,
        "grid_position": grid,
        "finish_position": finish,
    }


MONZA = {"circuit_id": "monza"}
OTHER = {"circuit_id": "spa"}


def features_for(table, season, round_):
    rows = table[(table["season"] == season) & (table["round"] == round_)]
    race = pre_race_view(rows)
    return race, track.compute(history_before(table, season, round_), race)


def value(features, race, driver, column):
    return features.loc[race.index[race["driver_id"] == driver][0], column]


@pytest.fixture
def table(build_table):
    return build_table(
        [
            (2023, 1, [car("d_a", "red", 4, 2), car("d_b", "red", 1, 6)], MONZA),
            (2023, 2, [car("d_a", "red", 1, 1), car("d_b", "red", 2, 3)], OTHER),
            (2024, 1, [car("d_a", "red", 3, 4), car("d_b", "red", 2, 8)], MONZA),
            (2025, 1, [car("d_a", "red", 1, 1), car("d_b", "red", 2, 2), car("d_new", "blue", 3, 3)], MONZA),
        ]
    )


def test_columns_and_dtype(table):
    race, features = features_for(table, 2025, 1)
    assert list(features.columns) == track.COLUMNS
    assert features.index.equals(race.index)
    assert (features.dtypes == "float64").all()


def test_driver_history_at_this_circuit_only(table):
    race, f = features_for(table, 2025, 1)

    # monza finishes 2 and 4; the win at the other circuit does not count
    assert value(f, race, "d_a", "driver_circuit_avg_finish") == pytest.approx(3.0)
    # gains 4 - 2 = 2 and 3 - 4 = -1
    assert value(f, race, "d_a", "driver_circuit_avg_gain") == pytest.approx(0.5)
    assert value(f, race, "d_a", "driver_circuit_starts") == 2
    assert value(f, race, "d_b", "driver_circuit_avg_finish") == pytest.approx(7.0)
    assert value(f, race, "d_b", "driver_circuit_avg_gain") == pytest.approx(-5.5)


def test_first_visit_is_nan_with_zero_starts(table):  # Review Focus 1
    race, f = features_for(table, 2025, 1)

    assert math.isnan(value(f, race, "d_new", "driver_circuit_avg_finish"))
    assert math.isnan(value(f, race, "d_new", "driver_circuit_avg_gain"))
    assert value(f, race, "d_new", "driver_circuit_starts") == 0
    assert math.isnan(value(f, race, "d_new", "team_circuit_avg_finish"))


def test_first_race_of_the_table_has_no_circuit_history(table):
    race, f = features_for(table, 2023, 1)

    assert f[["driver_circuit_avg_finish", "driver_circuit_avg_gain", "team_circuit_avg_finish"]].isna().all().all()
    assert (f["driver_circuit_starts"] == 0).all()


def test_team_circuit_average_covers_all_cars_of_the_current_constructor(table):
    race, f = features_for(table, 2025, 1)

    # red weekends at monza: (2 + 6) / 2 = 4.0 and (4 + 8) / 2 = 6.0
    assert value(f, race, "d_a", "team_circuit_avg_finish") == pytest.approx(5.0)
    assert value(f, race, "d_b", "team_circuit_avg_finish") == pytest.approx(5.0)


def test_team_circuit_average_follows_the_current_constructor(build_table):  # Review Focus 4
    table = build_table(
        [
            (2023, 1, [car("d_x", "blue", 5, 10), car("d_y", "red", 1, 2)], MONZA),
            (2024, 1, [car("d_x", "red", 2, 3), car("d_y", "red", 1, 1)], MONZA),
            (2025, 1, [car("d_x", "red", 2, 1), car("d_y", "red", 1, 2)], MONZA),
        ]
    )
    race, f = features_for(table, 2025, 1)

    # red weekends: 2.0, then (3 + 1) / 2 = 2.0 -> blue's finish of 10 is not red's history
    assert value(f, race, "d_x", "team_circuit_avg_finish") == pytest.approx(2.0)
    # his own history spans both teams: finishes 10 and 3
    assert value(f, race, "d_x", "driver_circuit_avg_finish") == pytest.approx(6.5)


def test_track_is_registered():
    assert FEATURE_GROUPS["track"] is track
