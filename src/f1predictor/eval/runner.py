"""Run a predictor over many races and summarise how well it ranked them."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from f1predictor.eval.metrics import (
    kendall,
    mean_abs_position_error,
    ndcg,
    podium_overlap,
    spearman,
    winner_hit,
)
from f1predictor.eval.splits import iter_races

Predictor = Callable[[pd.DataFrame, pd.DataFrame], pd.Series]

METRIC_COLUMNS = ["spearman", "kendall", "mae", "ndcg10", "winner_hit", "podium_overlap"]


def to_positions(scores: pd.Series, race: pd.DataFrame) -> pd.Series:
    """Turn scores (lower = earlier) into unique positions 1..n, aligned to `race`.

    Ties are broken deterministically: by grid position, then by driver_id.
    """
    frame = pd.DataFrame(
        {"score": scores, "grid": race["grid_position"], "driver": race["driver_id"]}
    )
    ordered = frame.sort_values(["score", "grid", "driver"], kind="stable")
    positions = pd.Series(np.arange(1, len(ordered) + 1), index=ordered.index)
    return positions.reindex(race.index)


def evaluate(table: pd.DataFrame, predictor: Predictor, test_seasons: Sequence[int]) -> pd.DataFrame:
    """One row per test race with its season, round and every metric."""
    rows = []
    for history, race, truth in iter_races(table, test_seasons):
        scores = predictor(history, race)
        if not scores.index.equals(race.index):
            raise ValueError("the predictor's Series index does not match the race's index")
        if scores.isna().any():
            raise ValueError("the predictor returned NaN scores")

        predicted = to_positions(scores, race).to_numpy()
        actual = truth["finish_position"].to_numpy()
        rows.append(
            {
                "season": int(race["season"].iloc[0]),
                "round": int(race["round"].iloc[0]),
                "spearman": spearman(predicted, actual),
                "kendall": kendall(predicted, actual),
                "mae": mean_abs_position_error(predicted, actual),
                "ndcg10": ndcg(predicted, actual, k=10),
                "winner_hit": winner_hit(predicted, actual),
                "podium_overlap": podium_overlap(predicted, actual),
            }
        )
    return pd.DataFrame(rows, columns=["season", "round"] + METRIC_COLUMNS)


def summarize(per_race: pd.DataFrame) -> pd.DataFrame:
    """Mean of every metric per season, plus an `all` row averaged over all races."""
    grouped = per_race.groupby("season")
    by_season = grouped[METRIC_COLUMNS].mean()
    by_season["races"] = grouped.size()

    overall = per_race[METRIC_COLUMNS].mean()
    overall["races"] = len(per_race)

    summary = pd.concat([by_season, overall.to_frame("all").T])
    summary["races"] = summary["races"].astype(int)
    return summary
