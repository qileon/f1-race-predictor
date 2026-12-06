"""Time-aware access to the race table.

`iter_races` is the only way evaluation code should look at the data. For every
race it hands out the history (strictly earlier races), the pre-race columns of
the current race, and the truth kept separately, so a predictor cannot see
anything from the race it is predicting.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import pandas as pd

from f1predictor.schema import PRE_RACE_COLUMNS

TRUTH_COLUMNS = ["driver_id", "finish_position", "points"]
QUALIFYING_TRUTH_COLUMNS = ["driver_id", "qualifying_position"]
# What qualifying decides: not known before it, so hidden from a forecast of qualifying.
DECIDED_BY_QUALIFYING = ["grid_position", "qualifying_position", "qualifying_time"]
# Practice features, known before qualifying. Present only when the table has them.
PRACTICE_COLUMNS = ["fp_gap_pct", "fp_team_gap_pct", "fp_gap_last", "fp_sessions"]


def history_before(table: pd.DataFrame, season: int, round: int) -> pd.DataFrame:
    """All rows of races strictly before (season, round), as a copy."""
    earlier = (table["season"] < season) | ((table["season"] == season) & (table["round"] < round))
    return table[earlier].copy()


def pre_race_view(race_rows: pd.DataFrame) -> pd.DataFrame:
    """The rows of one race restricted to what is known before it starts."""
    extra = [column for column in PRACTICE_COLUMNS if column in race_rows.columns]
    return race_rows[PRE_RACE_COLUMNS + extra].copy()


def pre_qualifying_view(race_rows: pd.DataFrame) -> pd.DataFrame:
    """The rows of one race restricted to what is known before its qualifying.

    The grid and the qualifying result are still columns, but empty.
    """
    view = pre_race_view(race_rows)
    for column in DECIDED_BY_QUALIFYING:
        if column == "qualifying_position":
            view[column] = pd.array([pd.NA] * len(view), dtype="Int64")
        else:
            view[column] = float("nan")
    return view


def iter_races(
    table: pd.DataFrame, test_seasons: Sequence[int], stage: str = "race"
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Yield (history, race, truth) for every race of the test seasons, in order.

    - history: all rows of earlier races, with every column.
    - race: the current race with pre-race columns only.
    - truth: driver_id, finish_position and points of the current race, with the
      same index as `race`.

    With `stage="qualifying"` the race is seen as before qualifying: the grid and the
    qualifying result are empty, and the truth is the qualifying position.
    """
    if stage not in ("race", "qualifying"):
        raise ValueError(f"stage must be 'race' or 'qualifying', got {stage!r}")
    view = pre_race_view if stage == "race" else pre_qualifying_view
    truth_columns = TRUTH_COLUMNS if stage == "race" else QUALIFYING_TRUTH_COLUMNS
    missing = sorted(set(test_seasons) - set(table["season"].unique()))
    if missing:
        raise ValueError(f"seasons not in the table: {missing}")

    for season in sorted(set(test_seasons)):
        in_season = table[table["season"] == season]
        for round_ in sorted(in_season["round"].unique()):
            rows = in_season[in_season["round"] == round_]
            yield (
                history_before(table, season, int(round_)),
                view(rows),
                rows[truth_columns].copy(),
            )
