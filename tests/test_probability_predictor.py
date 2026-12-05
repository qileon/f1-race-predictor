import pandas as pd
import pytest

from f1predictor.eval.splits import iter_races
from f1predictor.models.probability import PlackettLucePredictor

DRIVERS = ["d_a", "d_b", "d_c", "d_d", "d_e", "d_f"]
FAST = {"simulations": 500}


def season_races(season, rounds, reverse=False):
    """`rounds` races of six cars. The grid rotates each round; finish equals grid, or reverses it."""
    races = []
    n = len(DRIVERS)
    for round_ in range(1, rounds + 1):
        rows = []
        for i, driver in enumerate(DRIVERS):
            grid = (i + round_) % n + 1
            finish = n + 1 - grid if reverse else grid
            rows.append(
                {
                    "driver_id": driver,
                    "constructor_id": f"team_{driver}",
                    "grid_position": grid,
                    "finish_position": finish,
                }
            )
        races.append((season, round_, rows))
    return races


def probabilities(table, predictor, seasons):
    out = {}
    for history, race, _ in iter_races(table, seasons):
        out[(int(race["season"].iloc[0]), int(race["round"].iloc[0]))] = (race, predictor(history, race))
    return out


def test_probabilities_align_with_the_race_and_add_up(build_table):
    table = build_table(season_races(2023, 6) + season_races(2024, 2))
    predictor = PlackettLucePredictor(("current",), ["log_grid", "grid_position"], **FAST)

    for race, result in probabilities(table, predictor, [2024]).values():
        assert result.index.equals(race.index)
        assert result["p_win"].sum() == pytest.approx(1.0)
        assert result["p_podium"].sum() == pytest.approx(3.0)
        assert not result.isna().any().any()


def test_it_learns_that_the_front_of_the_grid_wins(build_table):
    table = build_table(season_races(2023, 12) + season_races(2024, 2))
    predictor = PlackettLucePredictor(("current",), ["log_grid", "grid_position"], **FAST)

    for race, result in probabilities(table, predictor, [2024]).values():
        by_grid = result.set_index(race["grid_position"]).sort_index()
        assert by_grid["p_win"].idxmax() == 1
        assert by_grid["p_win"].is_monotonic_decreasing


def test_it_learns_a_reversed_grid(build_table):
    table = build_table(season_races(2023, 12, reverse=True) + season_races(2024, 2, reverse=True))
    predictor = PlackettLucePredictor(("current",), ["log_grid", "grid_position"], **FAST)

    for race, result in probabilities(table, predictor, [2024]).values():
        by_grid = result.set_index(race["grid_position"]).sort_index()
        assert by_grid["p_win"].idxmax() == len(DRIVERS)


def test_results_of_the_race_and_later_never_change_a_prediction(build_table, scramble_from):
    table = build_table(season_races(2023, 8) + season_races(2024, 4))
    scrambled = scramble_from(table, 2024, 3)
    predictor = PlackettLucePredictor(("current", "form"), **FAST)
    other = PlackettLucePredictor(("current", "form"), **FAST)

    real = probabilities(table, predictor, [2024])[(2024, 3)][1]
    junk = probabilities(scrambled, other, [2024])[(2024, 3)][1]

    pd.testing.assert_frame_equal(real, junk)


def test_a_shared_feature_source_changes_nothing(build_table):
    from f1predictor.models.ranker import RankerPredictor

    table = build_table(season_races(2023, 6) + season_races(2024, 2))
    columns = ["log_grid", "grid_position", "driver_avg_finish_5"]
    alone = PlackettLucePredictor(("current", "form"), columns, **FAST)
    source = RankerPredictor(("current", "form"))
    shared = PlackettLucePredictor(("current", "form"), columns, feature_source=source, **FAST)

    for key, (_, result) in probabilities(table, alone, [2024]).items():
        pd.testing.assert_frame_equal(result, probabilities(table, shared, [2024])[key][1])


def test_refits_once_per_season(build_table):
    table = build_table(season_races(2023, 4) + season_races(2024, 3))
    predictor = PlackettLucePredictor(("current",), ["log_grid"], **FAST)

    probabilities(table, predictor, [2023, 2024])

    # 2023 rounds 1-2 have fewer than two earlier races; round 3 fits, 2024 round 1 refits
    assert predictor.fit_count == 2


def test_with_too_little_history_every_driver_is_equally_likely(build_table):
    table = build_table(season_races(2023, 2))
    predictor = PlackettLucePredictor(("current",), ["log_grid"], simulations=20000)

    _, result = probabilities(table, predictor, [2023])[(2023, 1)]

    assert result["p_win"].tolist() == pytest.approx([1 / 6] * 6, abs=0.01)


def test_unknown_columns_are_rejected():
    with pytest.raises(ValueError):
        PlackettLucePredictor(("current",), ["not_a_column"])
