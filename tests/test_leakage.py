"""Leakage checks: a predictor must not be able to see the race it predicts.

The method: scramble every result at or after the target race, run the predictor
through the evaluation iterator, and require identical predictions.
"""

import numpy as np
import pandas as pd
import pytest

from f1predictor.eval.baselines import championship_order, grid_order, previous_race_order
from f1predictor.eval.splits import iter_races

BASELINES = [grid_order, championship_order, previous_race_order]
TARGET = (2024, 2)
DRIVERS = ["d_a", "d_b", "d_c", "d_d"]


@pytest.fixture
def table(build_table):
    rng = np.random.default_rng(0)
    races = []
    for season in (2022, 2023, 2024):
        for round_ in (1, 2, 3):
            grid = rng.permutation(len(DRIVERS)) + 1
            finish = rng.permutation(len(DRIVERS)) + 1
            drivers = [
                (d, int(g), int(f), int(30 - 7 * f)) for d, g, f in zip(DRIVERS, grid, finish)
            ]
            races.append((season, round_, drivers))
    return build_table(races)


def scramble_from(table, season, round_):
    """Copy of the table with every result at or after (season, round) replaced by junk."""
    scrambled = table.copy()
    at_or_after = (scrambled["season"] > season) | (
        (scrambled["season"] == season) & (scrambled["round"] >= round_)
    )
    scrambled.loc[at_or_after, "finish_position"] = 99
    scrambled.loc[at_or_after, "points"] = 999.0
    scrambled.loc[at_or_after, "status"] = "scrambled"
    return scrambled


def predictions_for(table, predictor, season, round_):
    for history, race, _ in iter_races(table, [season]):
        if int(race["round"].iloc[0]) == round_:
            return predictor(history, race)
    raise AssertionError("race not found")


@pytest.mark.parametrize("baseline", BASELINES)
def test_baseline_ignores_results_of_the_race_and_the_future(table, baseline):
    original = predictions_for(table, baseline, *TARGET)
    scrambled = predictions_for(scramble_from(table, *TARGET), baseline, *TARGET)
    pd.testing.assert_series_equal(original, scrambled)


def test_the_check_can_actually_detect_a_leak(table):
    """Positive control: a predictor that peeks at the real result must fail the check."""

    def make_leaky(source):
        return lambda history, race: source.loc[race.index, "finish_position"].astype(float)

    scrambled = scramble_from(table, *TARGET)
    original = predictions_for(table, make_leaky(table), *TARGET)
    leaked = predictions_for(scrambled, make_leaky(scrambled), *TARGET)

    with pytest.raises(AssertionError):
        pd.testing.assert_series_equal(original, leaked)


@pytest.mark.parametrize("baseline", [championship_order, previous_race_order])
def test_baselines_do_respond_to_earlier_results(table, baseline):
    """Sanity: changing the *past* does change history-based predictions."""
    changed = table.copy()
    earlier = (changed["season"] == 2024) & (changed["round"] == 1)
    changed.loc[earlier, "points"] = changed.loc[earlier, "points"].iloc[::-1].to_numpy()
    changed.loc[earlier, "finish_position"] = (
        changed.loc[earlier, "finish_position"].iloc[::-1].to_numpy()
    )

    original = predictions_for(table, baseline, *TARGET)
    different = predictions_for(changed, baseline, *TARGET)

    assert not original.equals(different)
