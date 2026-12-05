import pandas as pd
import pytest

from f1predictor.eval.runner import to_positions
from f1predictor.eval.splits import iter_races
from f1predictor.models.per_driver import PerDriverPredictor
from f1predictor.models.ranker import RankerPredictor

DRIVERS = ["d_a", "d_b", "d_c", "d_d", "d_e", "d_f"]
FAST = {"n_estimators": 30, "min_child_samples": 1}


def car(driver, grid, finish):
    return {
        "driver_id": driver,
        "constructor_id": f"team_{driver}",
        "grid_position": grid,
        "finish_position": finish,
    }


def season_races(season, rounds, extra=None):
    """`rounds` races of six cars, finish equal to grid, the grid rotating each round."""
    races = []
    n = len(DRIVERS)
    for round_ in range(1, rounds + 1):
        rows = []
        for i, driver in enumerate(DRIVERS):
            grid = (i + round_) % n + 1
            rows.append(car(driver, grid, grid))
        races.append((season, round_, rows + (extra or [])))
    return races


def shared_ranker():
    return RankerPredictor(("current",), ["grid_position"], params=FAST)


def last_race(table):
    *_, (history, race, _) = list(iter_races(table, [int(table["season"].max())]))
    return history, race


def test_driver_with_few_races_gets_the_shared_prediction(build_table):
    table = build_table(season_races(2023, 10) + season_races(2024, 1))
    history, race = last_race(table)

    per_driver = PerDriverPredictor(shared_ranker(), min_races=30)
    result = per_driver(history, race)

    expected = to_positions(shared_ranker()(history, race), race).astype("float64")
    pd.testing.assert_series_equal(result, expected, check_names=False)
    assert per_driver.own_drivers == set()


def test_driver_with_enough_races_gets_his_own_model(build_table):
    # d_a and the others raced 40 times with finish equal to grid; d_new is a rookie
    newcomer = [car("d_new", 7, 7)]
    table = build_table(season_races(2023, 40) + [(2024, 1, season_races(2024, 1)[0][2] + newcomer)])
    history, race = last_race(table)

    per_driver = PerDriverPredictor(shared_ranker(), min_races=30)
    result = per_driver(history, race)

    for driver in DRIVERS:
        index = race.index[race["driver_id"] == driver][0]
        assert abs(result[index] - race.loc[index, "grid_position"]) < 0.5, driver
    assert per_driver.own_drivers == set(DRIVERS)

    # the rookie falls back to the shared model's position
    shared_positions = to_positions(shared_ranker()(history, race), race)
    rookie = race.index[race["driver_id"] == "d_new"][0]
    assert result[rookie] == shared_positions[rookie]


def test_scores_align_with_the_race_and_have_no_nan(build_table):
    table = build_table(season_races(2023, 35) + season_races(2024, 2))
    history, race = last_race(table)

    result = PerDriverPredictor(shared_ranker(), min_races=30)(history, race)

    assert result.index.equals(race.index)
    assert not result.isna().any()


def test_per_driver_prediction_ignores_the_race_and_the_future(build_table, scramble_from):
    table = build_table(season_races(2023, 35) + season_races(2024, 4))
    target = (2024, 3)

    def predict(source):
        for history, race, _ in iter_races(source, [2024]):
            if (int(race["season"].iloc[0]), int(race["round"].iloc[0])) == target:
                return PerDriverPredictor(shared_ranker(), min_races=30)(history, race)

    pd.testing.assert_series_equal(predict(table), predict(scramble_from(table, *target)))


def test_refits_once_per_season(build_table):
    table = build_table(season_races(2023, 35) + season_races(2024, 3))
    per_driver = PerDriverPredictor(shared_ranker(), min_races=30)

    for history, race, _ in iter_races(table, [2024]):
        per_driver(history, race)

    assert per_driver.fit_count == 1


def test_min_races_must_be_at_least_two():
    with pytest.raises(ValueError, match="min_races"):
        PerDriverPredictor(shared_ranker(), min_races=1)
