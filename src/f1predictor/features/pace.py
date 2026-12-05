"""Qualifying pace: the gap to the pole sitter, in percent of the pole lap time."""

from __future__ import annotations

import pandas as pd

COLUMNS = [
    "quali_gap_pct",
    "team_quali_gap_pct",
    "driver_quali_gap_5",
    "team_quali_gap_5",
]

WINDOW = 5


def quali_gap_pct(frame: pd.DataFrame) -> pd.Series:
    """Each row's qualifying gap to the quickest time of its own race, in percent.

    NaN for a row without a time. A race where nobody has a time gives all NaN.
    """
    pole = frame.groupby(["season", "round"])["qualifying_time"].transform("min")
    return 100 * (frame["qualifying_time"] - pole) / pole


def compute(history: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    """Qualifying pace features for each driver of `race`.

    - quali_gap_pct: the driver's gap to pole in this race (known once qualifying is over).
    - team_quali_gap_pct: the gap of the team's quickest car in this race.
    - driver_quali_gap_5: the driver's mean gap over his last 5 starts.
    - team_quali_gap_5: the mean over the *current* constructor's last 5 race
      weekends of its quickest car's gap.

    A missing time is skipped in the averages; with no time at all the result is NaN.
    """
    here = race.assign(gap=quali_gap_pct(race))
    team_now = here.groupby("constructor_id")["gap"].transform("min")

    past = history.sort_values(["season", "round"], kind="stable")
    past = past.assign(gap=quali_gap_pct(past))
    driver_recent = past.groupby("driver_id").tail(WINDOW).groupby("driver_id")["gap"].mean()

    weekends = (
        past.groupby(["constructor_id", "season", "round"])["gap"]
        .min()
        .reset_index()
        .sort_values(["season", "round"], kind="stable")
    )
    team_recent = weekends.groupby("constructor_id").tail(WINDOW).groupby("constructor_id")["gap"].mean()

    return pd.DataFrame(
        {
            "quali_gap_pct": here["gap"],
            "team_quali_gap_pct": team_now,
            "driver_quali_gap_5": race["driver_id"].map(driver_recent),
            "team_quali_gap_5": race["constructor_id"].map(team_recent),
        },
        index=race.index,
    )[COLUMNS].astype("float64")
