import pandas as pd
import pytest

from f1predictor.eval.run_models import (
    compare_with_reference,
    driver_comparison,
    feature_importance,
    format_report,
)
from f1predictor.eval.runner import METRIC_COLUMNS
from f1predictor.models.ranker import RankerPredictor


def summary(spearman_by_season, mae_by_season):
    seasons = list(spearman_by_season)
    rows = {
        season: {
            **{column: 0.5 for column in METRIC_COLUMNS},
            "spearman": spearman_by_season[season],
            "mae": mae_by_season[season],
            "races": 10,
        }
        for season in seasons
    }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.loc["all"] = frame.mean()
    frame["races"] = frame["races"].astype(int)
    return frame


@pytest.fixture
def summaries():
    return {
        "grid_order": summary({2018: 0.60, 2019: 0.62, 2020: 0.64}, {2018: 3.6, 2019: 3.5, 2020: 3.4}),
        # better on Spearman everywhere, better on MAE only in 2018 and 2019
        "+form": summary({2018: 0.65, 2019: 0.66, 2020: 0.67}, {2018: 3.2, 2019: 3.3, 2020: 3.5}),
        # worse in 2019 on both
        "+track": summary({2018: 0.61, 2019: 0.60, 2020: 0.65}, {2018: 3.5, 2019: 3.6, 2020: 3.3}),
    }


def test_compare_reports_overall_difference_and_seasons_lost(summaries):
    result = compare_with_reference(summaries, "grid_order")

    form = result["+form"]
    assert form["spearman_diff"] == pytest.approx((0.65 + 0.66 + 0.67) / 3 - (0.60 + 0.62 + 0.64) / 3)
    assert form["spearman_worse_in"] == []
    assert form["mae_worse_in"] == [2020]

    track = result["+track"]
    assert track["spearman_worse_in"] == [2019]
    assert track["mae_worse_in"] == [2019]


def test_compare_leaves_the_reference_out(summaries):
    assert "grid_order" not in compare_with_reference(summaries, "grid_order")


def test_report_has_tables_and_plain_statements(summaries):
    importance = pd.Series({"grid_position": 70.0, "driver_avg_finish_5": 30.0})
    text = format_report(summaries, importance)

    assert text.startswith("# Model results")
    for name in summaries:
        assert name in text
    assert "| 2018 |" in text
    assert "grid_position" in text and "driver_avg_finish_5" in text
    plain = text.replace("**", "")
    assert "+form: Spearman 0.660 vs 0.620" in plain
    assert "MAE worse in 2020" in plain
    assert "Spearman worse in 2019" in plain


def test_report_says_so_when_nothing_beats_the_reference():
    losing = {
        "grid_order": summary({2018: 0.60, 2019: 0.62}, {2018: 3.6, 2019: 3.5}),
        "+form": summary({2018: 0.55, 2019: 0.60}, {2018: 3.9, 2019: 3.7}),
    }
    text = format_report(losing, pd.Series({"grid_position": 100.0}))
    assert "No model beat grid_order" in text


def test_driver_comparison_averages_errors_per_driver():
    table = pd.DataFrame(
        {
            "season": [2024, 2024, 2024],
            "round": [1, 2, 1],
            "driver_id": ["d_a", "d_a", "d_b"],
            "finish_position": [3, 5, 1],
        }
    )
    records = pd.DataFrame(
        {
            "season": [2024, 2024, 2024],
            "round": [1, 2, 1],
            "driver_id": ["d_a", "d_a", "d_b"],
            "shared_position": [5.0, 5.0, 1.0],
            "own_position": [3.0, 4.0, 4.0],
        }
    )

    result = driver_comparison(records, table).set_index("driver_id")

    assert result.loc["d_a", "races"] == 2
    assert result.loc["d_a", "mae_shared"] == pytest.approx(1.0)  # errors 2 and 0
    assert result.loc["d_a", "mae_own"] == pytest.approx(0.5)  # errors 0 and 1
    assert result.loc["d_a", "difference"] == pytest.approx(-0.5)
    assert result.loc["d_b", "difference"] == pytest.approx(3.0)
    assert list(result.index) == ["d_a", "d_b"]  # best improvement first


def test_report_has_a_per_driver_verdict(summaries):
    summaries = summaries | {"per_driver": summary({2018: 0.60, 2019: 0.60, 2020: 0.60}, {2018: 3.9, 2019: 3.9, 2020: 3.9})}
    drivers = pd.DataFrame(
        {
            "driver_id": ["d_a", "d_b"],
            "races": [30, 20],
            "mae_shared": [3.0, 3.0],
            "mae_own": [2.5, 3.5],
            "difference": [-0.5, 0.5],
        }
    )

    text = format_report(
        summaries,
        pd.Series({"grid_position": 100.0}),
        importance_model="+track",
        drivers=drivers,
        per_driver_base="+form",
    )

    assert "## Per-driver models" in text
    assert "did not improve on the shared model with the same features (+form)" in text
    assert "better for 1 of 2 drivers" in text
    assert "| d_a | 30 |" in text
    assert "Feature importance of the last model (+track)" in text


def test_feature_importance_is_a_sorted_share_of_total_gain(build_table):
    rows = []
    for round_ in range(1, 9):
        grids = [(i + round_) % 6 + 1 for i in range(6)]
        rows.append(
            (
                2023,
                round_,
                [
                    {
                        "driver_id": f"d_{i}",
                        "constructor_id": f"team_{i}",
                        "grid_position": grid,
                        "finish_position": grid,
                    }
                    for i, grid in enumerate(grids)
                ],
            )
        )
    table = build_table(rows)
    predictor = RankerPredictor(
        ("current",), ["grid_position", "field_size"], params={"n_estimators": 20, "min_child_samples": 1}
    )
    predictor._fit(table)

    importance = feature_importance(predictor)

    assert list(importance.index)[0] == "grid_position"
    assert importance.sum() == pytest.approx(100.0)
    assert importance.is_monotonic_decreasing
