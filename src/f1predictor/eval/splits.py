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


def history_before(table: pd.DataFrame, season: int, round: int) -> pd.DataFrame:
    """All rows of races strictly before (season, round), as a copy."""
    earlier = (table["season"] < season) | ((table["season"] == season) & (table["round"] < round))
    return table[earlier].copy()


def pre_race_view(race_rows: pd.DataFrame) -> pd.DataFrame:
    """The rows of one race restricted to what is known before it starts."""
    return race_rows[PRE_RACE_COLUMNS].copy()


def iter_races(
    table: pd.DataFrame, test_seasons: Sequence[int]
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Yield (history, race, truth) for every race of the test seasons, in order.

    - history: all rows of earlier races, with every column.
    - race: the current race with pre-race columns only.
    - truth: driver_id, finish_position and points of the current race, with the
      same index as `race`.
    """
    missing = sorted(set(test_seasons) - set(table["season"].unique()))
    if missing:
        raise ValueError(f"seasons not in the table: {missing}")

    for season in sorted(set(test_seasons)):
        in_season = table[table["season"] == season]
        for round_ in sorted(in_season["round"].unique()):
            rows = in_season[in_season["round"] == round_]
            yield (
                history_before(table, season, int(round_)),
                pre_race_view(rows),
                rows[TRUTH_COLUMNS].copy(),
            )
