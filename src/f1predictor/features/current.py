"""Features about the race itself, known once qualifying is over."""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ["grid_position", "qualifying_position", "field_size", "grid_vs_teammate"]


def compute(history: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    """Features for each driver of `race`. `history` is not needed by this group.

    grid_vs_teammate is the driver's grid position minus the mean grid position
    of his teammates in this race (negative = starts ahead); NaN without a teammate.
    """
    grid = race["grid_position"].astype("float64")
    by_team = grid.groupby(race["constructor_id"])
    cars = by_team.transform("count")
    teammates_mean = (by_team.transform("sum") - grid) / (cars - 1).replace(0, np.nan)

    return pd.DataFrame(
        {
            "grid_position": grid,
            "qualifying_position": race["qualifying_position"].astype("float64"),
            "field_size": float(len(race)),
            "grid_vs_teammate": grid - teammates_mean,
        },
        index=race.index,
    )[COLUMNS]
