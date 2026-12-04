import math

import pandas as pd
import pytest

from f1predictor.eval.splits import history_before, pre_race_view
from f1predictor.features import (
    FEATURE_GROUPS,
    build_feature_table,
    build_features,
    feature_columns,
)
from f1predictor.features import current


@pytest.fixture
def race_and_history(build_table):
    table = build_table(
        [
            (
                2024,
                1,
                [
                    {"driver_id": "d_a", "constructor_id": "red", "grid_position": 3},
                    {"driver_id": "d_b", "constructor_id": "red", "grid_position": 5,
                     "qualifying_position": pd.NA},
                    {"driver_id": "d_c", "constructor_id": "blue", "grid_position": 1},
                ],
            )
        ]
    )
    return pre_race_view(table), history_before(table, 2024, 1)


def test_columns_and_dtype(race_and_history):
    race, history = race_and_history
    result = current.compute(history, race)
    assert list(result.columns) == current.COLUMNS
    assert result.index.equals(race.index)
    assert (result.dtypes == "float64").all()


def test_grid_vs_teammate(race_and_history):
    race, history = race_and_history
    values = current.compute(history, race)["grid_vs_teammate"].tolist()
    assert values[:2] == [-2.0, 2.0]  # red cars start 3rd and 5th
    assert math.isnan(values[2])  # alone in blue: no teammate (Review Focus 2)


def test_field_size_and_qualifying_pass_through(race_and_history):
    race, history = race_and_history
    result = current.compute(history, race)
    assert result["field_size"].tolist() == [3.0, 3.0, 3.0]
    assert result["grid_position"].tolist() == [3.0, 5.0, 1.0]
    assert result["qualifying_position"].iloc[0] == 3.0
    assert math.isnan(result["qualifying_position"].iloc[1])


def test_registry_lists_the_current_group():
    assert "current" in FEATURE_GROUPS
    assert feature_columns(["current"]) == current.COLUMNS


def test_build_features_has_the_requested_columns_in_order(race_and_history):
    race, history = race_and_history
    result = build_features(history, race, ["current"])
    assert list(result.columns) == feature_columns(["current"])
    assert result.index.equals(race.index)


def test_build_feature_table_equals_per_race_build_features(build_table):
    table = build_table(
        [
            (season, round_, [("d_a", 2, 1, 25), ("d_b", 1, 2, 18), ("d_c", 3, 3, 15)])
            for season in (2023, 2024)
            for round_ in (1, 2)
        ]
    )
    groups = list(FEATURE_GROUPS)

    full = build_feature_table(table, groups)

    assert full.index.equals(table.index)
    for (season, round_), rows in table.groupby(["season", "round"]):
        expected = build_features(
            history_before(table, season, round_), pre_race_view(rows), groups
        )
        pd.testing.assert_frame_equal(full.loc[rows.index], expected)


def test_build_feature_table_of_an_empty_table_is_empty(build_table):
    empty = build_table([(2024, 1, [("d_a", 1, 1, 25)])]).iloc[0:0]
    result = build_feature_table(empty, ["current"])
    assert result.empty
    assert list(result.columns) == feature_columns(["current"])
