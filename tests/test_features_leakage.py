"""No feature group may use the results of the race it describes or of later races."""

import numpy as np
import pandas as pd
import pytest

from f1predictor.eval.splits import history_before, pre_race_view
from f1predictor.features import FEATURE_GROUPS, build_features

TARGET = (2024, 2)
TEAMS = {"d_a": "red", "d_b": "red", "d_c": "blue", "d_d": "blue"}


@pytest.fixture
def table(build_table):
    rng = np.random.default_rng(1)
    races = []
    for season in (2022, 2023, 2024):
        for round_ in (1, 2, 3):
            grid = rng.permutation(4) + 1
            finish = rng.permutation(4) + 1
            rows = [
                {
                    "driver_id": d,
                    "constructor_id": TEAMS[d],
                    "grid_position": int(g),
                    "finish_position": int(f),
                    "points": int(30 - 7 * f),
                    "status": "Engine" if f == 4 else "Finished",
                }
                for d, g, f in zip(TEAMS, grid, finish)
            ]
            races.append((season, round_, rows, {"circuit_id": f"circuit_{round_ % 2}"}))
    return build_table(races)


def features_for(table, group, season, round_):
    rows = table[(table["season"] == season) & (table["round"] == round_)]
    return build_features(history_before(table, season, round_), pre_race_view(rows), [group])


@pytest.mark.parametrize("group", list(FEATURE_GROUPS))
def test_features_ignore_the_results_of_the_race_and_the_future(table, scramble_from, group):
    original = features_for(table, group, *TARGET)
    scrambled = features_for(scramble_from(table, *TARGET), group, *TARGET)
    pd.testing.assert_frame_equal(original, scrambled)
