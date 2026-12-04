"""Derived columns shared by several feature groups."""

from __future__ import annotations

import numpy as np
import pandas as pd


def is_dnf(status: str) -> bool:
    """True unless the car was classified: Finished, Lapped or "+N Lap(s)"."""
    return not (status == "Finished" or status == "Lapped" or status.startswith("+"))


def with_derived(history: pd.DataFrame) -> pd.DataFrame:
    """A copy of `history` with three extra columns.

    - gain: grid_position - finish_position (positive = places gained).
    - dnf: the car was not classified at the finish.
    - teammate_finish: mean finish position of the other cars of the same
      constructor in that race; NaN when the car had no teammate.
    """
    derived = history.copy()
    derived["gain"] = derived["grid_position"] - derived["finish_position"]
    derived["dnf"] = derived["status"].astype(str).map(is_dnf).astype(bool)

    by_car = derived.groupby(["season", "round", "constructor_id"])["finish_position"]
    total = by_car.transform("sum")
    cars = by_car.transform("count")
    others = (cars - 1).replace(0, np.nan)
    derived["teammate_finish"] = ((total - derived["finish_position"]) / others).astype("float64")
    return derived
