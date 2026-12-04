import math

import pandas as pd
import pytest

from f1predictor.eval.splits import history_before, pre_race_view
from f1predictor.features import FEATURE_GROUPS, career


def car(driver, team, finish, grid=1, **extra):
    return {
        "driver_id": driver,
        "constructor_id": team,
        "grid_position": grid,
        "finish_position": finish,
    } | extra


def features_for(table, season, round_):
    rows = table[(table["season"] == season) & (table["round"] == round_)]
    race = pre_race_view(rows)
    return race, career.compute(history_before(table, season, round_), race)


def value(features, race, driver, column):
    return features.loc[race.index[race["driver_id"] == driver][0], column]


def solo_season(build_table, finishes, team="red", driver="d_a", extra_race=None):
    """One driver, one race per entry of `finishes`, then one more race (round len + 1)."""
    races = [(2024, i + 1, [car(driver, team, finish)]) for i, finish in enumerate(finishes)]
    races.append((2024, len(finishes) + 1, [car(driver, team, 1)]) if extra_race is None else extra_race)
    return build_table(races)


def test_columns_and_dtype(build_table):
    table = solo_season(build_table, [3, 2])
    race, features = features_for(table, 2024, 3)
    assert list(features.columns) == career.COLUMNS
    assert features.index.equals(race.index)
    assert (features.dtypes == "float64").all()


def test_age_is_measured_at_the_race_date(build_table):
    born = pd.Timestamp(1997, 9, 30)
    table = build_table(
        [
            (2024, 1, [car("d_a", "red", 1, driver_birth_date=born)]),
            (2024, 2, [car("d_a", "red", 1, driver_birth_date=born)], {"date": pd.Timestamp(2024, 3, 2)}),
        ]
    )
    race, f = features_for(table, 2024, 2)
    assert value(f, race, "d_a", "driver_age") == pytest.approx(26.42, abs=0.02)


def test_missing_birth_date_gives_nan_age(build_table):  # Review Focus 3
    table = build_table(
        [
            (2024, 1, [car("d_a", "red", 1, driver_birth_date=pd.NaT)]),
            (2024, 2, [car("d_a", "red", 1, driver_birth_date=pd.NaT)]),
        ]
    )
    race, f = features_for(table, 2024, 2)
    assert math.isnan(value(f, race, "d_a", "driver_age"))


def test_starts_and_rookie_flag(build_table):
    table = build_table(
        [
            (2024, 1, [car("d_a", "red", 1)]),
            (2024, 2, [car("d_a", "red", 1)]),
            (2024, 3, [car("d_a", "red", 1), car("d_new", "blue", 2)]),
        ]
    )
    race, f = features_for(table, 2024, 3)
    assert value(f, race, "d_a", "driver_starts") == 2
    assert value(f, race, "d_a", "is_rookie") == 0
    assert value(f, race, "d_new", "driver_starts") == 0
    assert value(f, race, "d_new", "is_rookie") == 1


def test_form_trend_is_negative_when_improving(build_table):
    table = solo_season(build_table, [10] * 7 + [4] * 3)
    race, f = features_for(table, 2024, 11)
    assert value(f, race, "d_a", "driver_form_trend") == pytest.approx(-6.0)


def test_form_trend_is_positive_when_declining(build_table):
    table = solo_season(build_table, [4] * 7 + [10] * 3)
    race, f = features_for(table, 2024, 11)
    assert value(f, race, "d_a", "driver_form_trend") == pytest.approx(6.0)


def test_form_trend_needs_at_least_six_starts(build_table):
    five = solo_season(build_table, [10, 10, 4, 4, 4])
    race, f = features_for(five, 2024, 6)
    assert math.isnan(value(f, race, "d_a", "driver_form_trend"))

    six = solo_season(build_table, [10, 10, 10, 4, 4, 4])
    race, f = features_for(six, 2024, 7)
    assert value(f, race, "d_a", "driver_form_trend") == pytest.approx(-6.0)


def test_beating_the_teammate_is_positive(build_table):
    table = build_table(
        [
            (2024, 1, [car("d_a", "red", 1), car("d_b", "red", 3)]),
            (2024, 2, [car("d_a", "red", 2), car("d_b", "red", 5)]),
            (2024, 3, [car("d_a", "red", 1), car("d_b", "red", 2)]),
        ]
    )
    race, f = features_for(table, 2024, 3)
    assert value(f, race, "d_a", "driver_vs_teammate_10") == pytest.approx(2.5)
    assert value(f, race, "d_b", "driver_vs_teammate_10") == pytest.approx(-2.5)


def test_teammate_comparison_uses_only_the_last_ten_shared_races(build_table):
    races = [(2024, 1, [car("d_a", "red", 20), car("d_b", "red", 1)])]
    races += [(2024, i, [car("d_a", "red", 2), car("d_b", "red", 3)]) for i in range(2, 12)]
    races.append((2024, 12, [car("d_a", "red", 1), car("d_b", "red", 2)]))
    race, f = features_for(build_table(races), 2024, 12)
    assert value(f, race, "d_a", "driver_vs_teammate_10") == pytest.approx(1.0)


def test_no_teammate_gives_nan(build_table):  # Review Focus 2
    table = build_table(
        [
            (2024, 1, [car("d_a", "red", 1), car("d_b", "red", 3), car("d_c", "blue", 2)]),
            (2024, 2, [car("d_a", "red", 1), car("d_c", "blue", 2)]),
            (2024, 3, [car("d_a", "red", 1), car("d_b", "red", 3), car("d_c", "blue", 2)]),
        ]
    )
    race, f = features_for(table, 2024, 3)
    # d_c never had a teammate; d_a's only shared race is round 1
    assert math.isnan(value(f, race, "d_c", "driver_vs_teammate_10"))
    assert value(f, race, "d_a", "driver_vs_teammate_10") == pytest.approx(2.0)


def test_races_with_team_resets_after_a_move(build_table):  # Review Focus 4
    teams = ["blue", "blue", "red", "red", "red"]
    table = build_table(
        [(2024, i + 1, [car("d_x", team, 5)]) for i, team in enumerate(teams)]
        + [(2024, 6, [car("d_x", "red", 5)]), (2024, 7, [car("d_x", "green", 5)])]
    )
    race, f = features_for(table, 2024, 6)
    assert value(f, race, "d_x", "races_with_team") == 3
    # moving to a new team: no earlier race together
    race, f = features_for(table, 2024, 7)
    assert value(f, race, "d_x", "races_with_team") == 0


def test_races_with_team_counts_only_the_latest_stint(build_table):
    teams = ["blue", "red", "blue"]
    table = build_table(
        [(2024, i + 1, [car("d_x", team, 5)]) for i, team in enumerate(teams)]
        + [(2024, 4, [car("d_x", "blue", 5)])]
    )
    race, f = features_for(table, 2024, 4)
    assert value(f, race, "d_x", "races_with_team") == 1


def test_new_driver_has_nan_trend_and_teammate_but_zero_experience(build_table):
    table = build_table(
        [
            (2024, 1, [car("d_a", "red", 1)]),
            (2024, 2, [car("d_a", "red", 1), car("d_new", "red", 2)]),
        ]
    )
    race, f = features_for(table, 2024, 2)
    assert math.isnan(value(f, race, "d_new", "driver_form_trend"))
    assert math.isnan(value(f, race, "d_new", "driver_vs_teammate_10"))
    assert value(f, race, "d_new", "races_with_team") == 0


def test_career_is_registered():
    assert FEATURE_GROUPS["career"] is career
