import numpy as np
import pandas as pd
import pytest

from f1predictor.eval.baselines import grid_order
from f1predictor.eval.run_baselines import format_markdown
from f1predictor.eval.runner import METRIC_COLUMNS, evaluate, summarize, to_positions
from f1predictor.eval.splits import pre_race_view


def race_frame(build_table, drivers_grid):
    """A pre-race frame for one race from [(driver_id, grid), ...]."""
    table = build_table(
        [(2024, 1, [(d, g, i + 1, 0) for i, (d, g) in enumerate(drivers_grid)])]
    )
    return pre_race_view(table)


def test_scores_become_unique_positions_with_deterministic_ties(build_table):
    race = race_frame(build_table, [("d_a", 3), ("d_b", 1), ("d_c", 2)])
    tied = pd.Series(0.0, index=race.index)

    positions = to_positions(tied, race)

    assert list(positions) == [3, 1, 2]  # ties fall back to the grid order


def test_ties_in_score_and_grid_fall_back_to_driver_id(build_table):
    race = race_frame(build_table, [("d_b", 4), ("d_a", 4), ("d_c", 1)])
    tied = pd.Series(0.0, index=race.index)

    assert list(to_positions(tied, race)) == [3, 2, 1]


def test_lower_score_means_earlier_position(build_table):
    race = race_frame(build_table, [("d_a", 1), ("d_b", 2), ("d_c", 3)])
    scores = pd.Series([2.5, 1.0, 9.0], index=race.index)

    assert list(to_positions(scores, race)) == [2, 1, 3]


def test_evaluate_scores_the_grid_baseline_on_a_table_where_grid_equals_finish(build_table):
    drivers = [("d_a", 1, 1, 25), ("d_b", 2, 2, 18), ("d_c", 3, 3, 15), ("d_d", 4, 4, 12)]
    table = build_table([(2023, 1, drivers), (2024, 1, drivers), (2024, 2, drivers)])

    per_race = evaluate(table, grid_order, [2024])

    assert list(per_race.columns) == ["season", "round"] + METRIC_COLUMNS
    assert len(per_race) == 2
    assert per_race["spearman"].tolist() == pytest.approx([1.0, 1.0])
    assert (per_race["mae"] == 0.0).all()
    assert per_race["winner_hit"].all()
    assert (per_race["podium_overlap"] == 3).all()


def test_evaluate_rejects_predictions_that_do_not_match_the_race(build_table):
    drivers = [("d_a", 1, 1, 25), ("d_b", 2, 2, 18)]
    table = build_table([(2024, 1, drivers)])

    wrong_index = lambda history, race: pd.Series([1.0, 2.0], index=[100, 101])
    with pytest.raises(ValueError, match="index"):
        evaluate(table, wrong_index, [2024])

    with_nan = lambda history, race: pd.Series([1.0, np.nan], index=race.index)
    with pytest.raises(ValueError, match="NaN"):
        evaluate(table, with_nan, [2024])


def test_summarize_has_one_row_per_season_plus_a_race_weighted_all_row():
    per_race = pd.DataFrame(
        {
            "season": [2023, 2024, 2024, 2024],
            "round": [1, 1, 2, 3],
            **{m: [1.0, 0.0, 0.0, 0.0] for m in METRIC_COLUMNS},
        }
    )

    summary = summarize(per_race)

    assert list(summary.index) == [2023, 2024, "all"]
    assert list(summary.columns) == METRIC_COLUMNS + ["races"]
    assert summary.loc[2024, "spearman"] == 0.0
    assert summary.loc["all", "spearman"] == pytest.approx(0.25)  # 1 of 4 races, not 1 of 2 seasons
    assert summary.loc["all", "races"] == 4


def test_format_markdown_lists_every_baseline_with_its_numbers():
    per_race = pd.DataFrame({"season": [2024], "round": [1], **{m: [0.5] for m in METRIC_COLUMNS}})
    text = format_markdown({"grid_order": summarize(per_race), "previous_race_order": summarize(per_race)})

    assert "grid_order" in text and "previous_race_order" in text
    assert "0.500" in text
    assert text.count("| all |") >= 2
