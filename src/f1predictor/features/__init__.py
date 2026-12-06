"""Pre-race features.

A feature group is a module with `COLUMNS` and `compute(history, race)`. It gets
exactly what a predictor gets: the rows of earlier races and the pre-race
columns of the race, so it cannot see the race it describes.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from f1predictor.eval.splits import history_before, pre_race_view
from f1predictor.features import career, current, form, pace, practice, track

FEATURE_GROUPS = {
    "current": current,
    "form": form,
    "track": track,
    "career": career,
    "pace": pace,
    "practice": practice,
}


def feature_columns(groups: Sequence[str]) -> list[str]:
    return [column for group in groups for column in FEATURE_GROUPS[group].COLUMNS]


def build_features(history: pd.DataFrame, race: pd.DataFrame, groups: Sequence[str]) -> pd.DataFrame:
    """One row per driver of `race`, one float column per feature of the groups."""
    parts = [FEATURE_GROUPS[group].compute(history, race) for group in groups]
    columns = feature_columns(groups)
    if not parts:
        return pd.DataFrame(index=race.index, columns=columns, dtype="float64")
    return pd.concat(parts, axis=1)[columns].astype("float64")


def build_feature_table(table: pd.DataFrame, groups: Sequence[str]) -> pd.DataFrame:
    """Features for every row of `table`, each race built only from its own history."""
    columns = feature_columns(groups)
    parts = []
    for (season, round_), rows in table.groupby(["season", "round"], sort=True):
        parts.append(
            build_features(
                history_before(table, int(season), int(round_)), pre_race_view(rows), groups
            )
        )
    if not parts:
        return pd.DataFrame(index=table.index, columns=columns, dtype="float64")
    return pd.concat(parts).reindex(table.index)
