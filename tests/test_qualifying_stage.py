import numpy as np
import pandas as pd
import pytest

from f1predictor.data.practice import PRACTICE_COLUMNS
from f1predictor.eval.probabilities import evaluate_probabilities
from f1predictor.eval.splits import iter_races
from f1predictor.features import build_features
from f1predictor.models.probability import PlackettLucePredictor

DRIVERS = ["d_a", "d_b", "d_c", "d_d", "d_e", "d_f"]
FAST = {"simulations": 500}


def steady_races(season, rounds):
    """Six cars that qualify and finish in the same order in every round."""
    return [
        (season, round_, [{"driver_id": d, "grid_position": i + 1, "finish_position": i + 1} for i, d in enumerate(DRIVERS)])
        for round_ in range(1, rounds + 1)
    ]


def test_the_qualifying_stage_hides_what_qualifying_decides(build_table):
    table = build_table(steady_races(2024, 3))
    history, race, truth = next(iter_races(table, [2024], stage="qualifying"))
    assert race[["grid_position", "qualifying_position", "qualifying_time"]].isna().all().all()
    assert list(truth.columns) == ["driver_id", "qualifying_position"]
    assert sorted(truth["qualifying_position"]) == [1, 2, 3, 4, 5, 6]


def test_the_race_stage_is_unchanged(build_table):
    table = build_table(steady_races(2024, 2))
    _, race, truth = next(iter_races(table, [2024]))
    assert race["grid_position"].notna().all()
    assert "finish_position" in truth.columns


def test_practice_columns_reach_the_race_view_when_the_table_has_them(build_table):
    table = build_table(steady_races(2024, 2))
    for column in PRACTICE_COLUMNS:
        table[column] = 1.0
    for stage in ("race", "qualifying"):
        _, race, _ = next(iter_races(table, [2024], stage=stage))
        assert all(column in race.columns for column in PRACTICE_COLUMNS)


def test_the_practice_feature_group_passes_the_columns_through(build_table):
    table = build_table(steady_races(2024, 2))
    for column in PRACTICE_COLUMNS:
        table[column] = np.arange(len(table), dtype=float)
    history, race, _ = next(iter_races(table, [2024], stage="qualifying"))
    features = build_features(history, race, ["practice"])
    assert list(features.columns) == PRACTICE_COLUMNS
    assert features["fp_gap_pct"].tolist() == table[table["round"] == 1]["fp_gap_pct"].tolist()


def test_the_practice_feature_group_is_missing_values_without_practice(build_table):
    table = build_table(steady_races(2024, 2))
    history, race, _ = next(iter_races(table, [2024]))
    features = build_features(history, race, ["practice"])
    assert features.isna().all().all()


def test_a_qualifying_model_learns_the_qualifying_order_from_earlier_races(build_table):
    table = build_table(steady_races(2023, 8) + steady_races(2024, 2))
    predictor = PlackettLucePredictor(("pace",), ["driver_quali_gap_5"], target="qualifying_position", **FAST)
    history, race, _ = next(iter_races(table, [2024], stage="qualifying"))
    result = predictor(history, race)
    by_driver = result.set_index(race["driver_id"])
    assert by_driver["p_win"].idxmax() == "d_a"
    assert by_driver["p_win"].sum() == pytest.approx(1.0)


def test_evaluation_of_the_qualifying_stage_scores_the_qualifying_order(build_table):
    table = build_table(steady_races(2023, 8) + steady_races(2024, 2))
    predictor = PlackettLucePredictor(("pace",), ["driver_quali_gap_5"], target="qualifying_position", **FAST)
    rows = evaluate_probabilities(table, predictor, [2024], stage="qualifying")
    assert "qualifying_position" in rows.columns
    assert rows.loc[rows["qualifying_position"] == 1, "win"].all()
    assert rows["win"].sum() == 2  # one pole per race


def test_refitting_every_race_fits_once_per_race(build_table):
    table = build_table(steady_races(2023, 8) + steady_races(2024, 3))
    per_season = PlackettLucePredictor(("pace",), ["driver_quali_gap_5"], target="qualifying_position", **FAST)
    per_race = PlackettLucePredictor(
        ("pace",), ["driver_quali_gap_5"], target="qualifying_position", refit="race", **FAST
    )
    evaluate_probabilities(table, per_season, [2024], stage="qualifying")
    evaluate_probabilities(table, per_race, [2024], stage="qualifying")
    assert per_season.fit_count == 1
    assert per_race.fit_count == 3


def test_an_unknown_refit_rule_is_refused():
    with pytest.raises(ValueError, match="refit"):
        PlackettLucePredictor(("pace",), ["driver_quali_gap_5"], refit="daily")


def test_every_feature_group_can_be_built_before_qualifying(build_table):
    table = build_table(steady_races(2024, 3))
    history, race, _ = next(iter_races(table, [2024], stage="qualifying"))
    features = build_features(history, race, ["current", "form", "track", "career", "pace", "practice"])
    assert len(features) == len(race)
    assert features["grid_position"].isna().all()
