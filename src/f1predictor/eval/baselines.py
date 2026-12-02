"""Simple baseline predictors.

A predictor is `(history, race) -> scores`: `history` holds every column of all
earlier races, `race` only the pre-race columns of the current one. The returned
Series shares `race`'s index; a lower score means the driver is predicted to
finish earlier. Ties are left in place and broken later by the runner.
"""

from __future__ import annotations

import pandas as pd


def grid_order(history: pd.DataFrame, race: pd.DataFrame) -> pd.Series:
    """Predict that everyone finishes where they start."""
    return race["grid_position"].astype("float64")


def championship_order(history: pd.DataFrame, race: pd.DataFrame) -> pd.Series:
    """Predict the order of the championship standings before this race.

    Points come from the current season. At the first race of a season there are
    none yet, so the previous season's totals are used instead; with no history
    at all, every driver scores zero and ties.
    """
    season = int(race["season"].iloc[0])
    current = history[history["season"] == season]
    source = current if len(current) else history[history["season"] == season - 1]
    totals = source.groupby("driver_id")["points"].sum()
    points = race["driver_id"].map(totals).fillna(0.0).astype("float64")
    return -points


def previous_race_order(history: pd.DataFrame, race: pd.DataFrame) -> pd.Series:
    """Predict that each driver finishes where he finished last time out.

    A driver with no earlier race is placed behind everyone: field size + 1.
    """
    chronological = history.sort_values(["season", "round"], kind="stable")
    last_finish = chronological.groupby("driver_id")["finish_position"].last()
    unseen = float(len(race) + 1)
    return race["driver_id"].map(last_finish).fillna(unseen).astype("float64")
