import pandas as pd
import pytest

from f1predictor.eval.splits import history_before, iter_races, pre_race_view
from f1predictor.schema import PRE_RACE_COLUMNS, RACE_TABLE_COLUMNS, RACE_TABLE_DTYPES


def make_table(seasons=(2022, 2023, 2024), rounds=2, drivers=("d_a", "d_b", "d_c")):
    records = []
    for season in seasons:
        for round_ in range(1, rounds + 1):
            for i, driver in enumerate(drivers):
                records.append(
                    {
                        "season": season,
                        "round": round_,
                        "race_name": f"GP {round_}",
                        "circuit_id": f"circuit_{round_}",
                        "date": pd.Timestamp(season, round_, 1),
                        "driver_id": driver,
                        "driver_birth_date": pd.Timestamp(1995, 1, 1),
                        "constructor_id": f"team_{i}",
                        "grid_position": i + 1,
                        "qualifying_position": i + 1,
                        "qualifying_time": 90.0 + 0.1 * (i + 1),
                        "finish_position": len(drivers) - i,
                        "status": "Finished",
                        "points": float(10 * (len(drivers) - i)),
                    }
                )
    return pd.DataFrame(records, columns=RACE_TABLE_COLUMNS).astype(RACE_TABLE_DTYPES)


def key(frame):
    return int(frame["season"].iloc[0]), int(frame["round"].iloc[0])


def test_history_is_strictly_earlier():
    table = make_table()
    history = history_before(table, 2023, 2)

    earlier = (history.season < 2023) | ((history.season == 2023) & (history["round"] < 2))
    assert earlier.all()
    assert len(history) == 9  # all of 2022 (2 rounds) plus 2023 round 1, 3 drivers each


def test_history_before_the_first_race_is_empty_but_keeps_columns():
    history = history_before(make_table(), 2022, 1)
    assert history.empty
    assert list(history.columns) == RACE_TABLE_COLUMNS


def test_history_is_a_copy_so_predictors_cannot_alter_the_table():
    table = make_table()
    before = table.copy()
    history = history_before(table, 2024, 1)
    history["finish_position"] = 99
    pd.testing.assert_frame_equal(table, before)


def test_pre_race_view_has_only_pre_race_columns():
    view = pre_race_view(make_table().head(3))
    assert list(view.columns) == PRE_RACE_COLUMNS


def test_iter_races_race_has_no_post_race_columns():
    for _, race, _ in iter_races(make_table(), [2024]):
        assert list(race.columns) == PRE_RACE_COLUMNS


def test_iter_races_is_chronological_and_covers_all_rounds():
    keys = [key(race) for _, race, _ in iter_races(make_table(), [2024, 2023])]
    assert keys == [(2023, 1), (2023, 2), (2024, 1), (2024, 2)]


def test_iter_races_history_excludes_the_current_and_later_races():
    for history, race, _ in iter_races(make_table(), [2023, 2024]):
        current = key(race)
        history_keys = set(zip(history["season"], history["round"]))
        assert all(k < current for k in history_keys)


def test_iter_races_truth_is_separate_and_aligned_with_the_race():
    table = make_table()
    for _, race, truth in iter_races(table, [2024]):
        assert list(truth.columns) == ["driver_id", "finish_position", "points"]
        assert truth.index.equals(race.index)
        assert (truth["driver_id"] == race["driver_id"]).all()
        expected = table.loc[race.index, "finish_position"]
        assert (truth["finish_position"] == expected).all()


def test_iter_races_rejects_a_season_that_is_not_in_the_table():
    with pytest.raises(ValueError, match="2030"):
        list(iter_races(make_table(), [2024, 2030]))
