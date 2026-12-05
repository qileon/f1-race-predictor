import pandas as pd
import pytest

from f1predictor.eval.baselines import grid_order
from f1predictor.eval.runner import to_positions
from f1predictor.eval.splits import iter_races
from f1predictor.features import feature_columns
from f1predictor.models.ranker import DEFAULT_PARAMS, RankerPredictor

DRIVERS = ["d_a", "d_b", "d_c", "d_d", "d_e", "d_f"]

# small enough data that LightGBM may split on every row
FAST = {"n_estimators": 30, "min_child_samples": 1}


def car(driver, grid, finish):
    return {
        "driver_id": driver,
        "constructor_id": f"team_{driver}",
        "grid_position": grid,
        "finish_position": finish,
    }


def season_races(season, rounds, reverse=False):
    """`rounds` races of six cars. The grid rotates each round; finish equals grid, or reverses it."""
    races = []
    n = len(DRIVERS)
    for round_ in range(1, rounds + 1):
        rows = []
        for i, driver in enumerate(DRIVERS):
            grid = (i + round_) % n + 1
            finish = n + 1 - grid if reverse else grid
            rows.append(car(driver, grid, finish))
        races.append((season, round_, rows))
    return races


def predictions(table, predictor, seasons):
    out = {}
    for history, race, _ in iter_races(table, seasons):
        key = (int(race["season"].iloc[0]), int(race["round"].iloc[0]))
        out[key] = (race, predictor(history, race))
    return out


def test_grid_only_ranker_orders_like_the_grid(build_table):
    table = build_table(season_races(2023, 8) + season_races(2024, 3))
    predictor = RankerPredictor(("current",), ["grid_position"], params=FAST)

    for race, scores in predictions(table, predictor, [2024]).values():
        assert to_positions(scores, race).tolist() == to_positions(grid_order(None, race), race).tolist()


def test_ranker_learns_a_reversed_grid(build_table):
    table = build_table(season_races(2023, 8, reverse=True) + season_races(2024, 3, reverse=True))
    predictor = RankerPredictor(("current",), ["grid_position"], params=FAST)

    for race, scores in predictions(table, predictor, [2024]).values():
        expected = (len(race) + 1 - race["grid_position"]).tolist()
        assert to_positions(scores, race).tolist() == expected


def test_scores_align_with_the_race(build_table):
    table = build_table(season_races(2023, 4) + season_races(2024, 2))
    predictor = RankerPredictor(("current", "form"), params=FAST)

    for race, scores in predictions(table, predictor, [2024]).values():
        assert scores.index.equals(race.index)
        assert not scores.isna().any()


def test_refits_once_per_season(build_table):
    table = build_table(season_races(2023, 3) + season_races(2024, 3))
    predictor = RankerPredictor(("current",), params=FAST)

    predictions(table, predictor, [2023, 2024])

    # 2023 rounds 1-2 have fewer than two earlier races; round 3 fits, 2024 round 1 refits
    assert predictor.fit_count == 2


def test_empty_history_falls_back_to_the_grid(build_table):
    table = build_table(season_races(2023, 3))
    first = table[table["round"] == 1]
    race = first.drop(columns=["finish_position", "status", "points"])
    predictor = RankerPredictor(("current",), params=FAST)

    scores = predictor(table.iloc[0:0], race)

    assert scores.tolist() == race["grid_position"].astype("float64").tolist()
    assert predictor.fit_count == 0


def test_columns_default_to_every_column_of_the_groups():
    predictor = RankerPredictor(("current", "form"))
    assert predictor.columns == feature_columns(("current", "form"))


def test_unknown_column_is_rejected():
    with pytest.raises(ValueError, match="not_a_feature"):
        RankerPredictor(("current",), ["not_a_feature"])


def test_training_is_deterministic(build_table):
    table = build_table(season_races(2023, 6) + season_races(2024, 2))
    first = predictions(table, RankerPredictor(("current", "form"), params=FAST), [2024])
    second = predictions(table, RankerPredictor(("current", "form"), params=FAST), [2024])

    for key in first:
        pd.testing.assert_series_equal(first[key][1], second[key][1])


def test_prediction_ignores_results_of_the_race_and_the_future(build_table, scramble_from):  # Review Focus 5
    table = build_table(season_races(2023, 6) + season_races(2024, 4))
    groups = ("current", "form", "track", "career")
    target = (2024, 3)

    clean = predictions(table, RankerPredictor(groups, params=FAST), [2024])[target][1]
    scrambled_table = scramble_from(table, *target)
    scrambled = predictions(scrambled_table, RankerPredictor(groups, params=FAST), [2024])[target][1]

    pd.testing.assert_series_equal(clean, scrambled)


def test_default_params_are_fixed_and_single_threaded():
    assert DEFAULT_PARAMS["random_state"] == 0
    assert DEFAULT_PARAMS["n_jobs"] == 1
    assert DEFAULT_PARAMS["deterministic"] is True
