"""Experience and potential: age, starts, trend, and how the driver compares with his teammate."""

from __future__ import annotations

import pandas as pd

from f1predictor.features.helpers import with_derived

COLUMNS = [
    "driver_age",
    "driver_starts",
    "is_rookie",
    "driver_form_trend",
    "driver_vs_teammate_10",
    "races_with_team",
]

TREND_RECENT = 3
TREND_BEFORE = 7
TEAMMATE_WINDOW = 10
DAYS_PER_YEAR = 365.25


def compute(history: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    """Career features for each driver of `race`, from earlier races only.

    - driver_age: years between the birth date and the race date; NaN without a birth date.
    - driver_starts: starts in the table, which begins in 2014, not in the whole career.
    - is_rookie: 1.0 with no earlier start in the table, else 0.0.
    - driver_form_trend: mean finish of the last 3 starts minus mean finish of the up
      to 7 starts before them. Negative means improving; NaN below 6 starts.
    - driver_vs_teammate_10: mean of (teammate finish - own finish) over the driver's
      last 10 races with a teammate. Positive means beating the teammate.
    - races_with_team: consecutive latest starts for the constructor of this race;
      0 when the driver last raced for another constructor or never raced.
    """
    derived = with_derived(history).sort_values(["season", "round"], kind="stable")
    by_driver = derived.groupby("driver_id")
    drivers, teams = race["driver_id"], race["constructor_id"]

    starts = drivers.map(by_driver.size()).fillna(0)

    from_end = by_driver.cumcount(ascending=False)
    recent = derived[from_end < TREND_RECENT].groupby("driver_id")["finish_position"].mean()
    before = derived[
        (from_end >= TREND_RECENT) & (from_end < TREND_RECENT + TREND_BEFORE)
    ].groupby("driver_id")["finish_position"].mean()
    trend = (drivers.map(recent) - drivers.map(before)).where(starts >= TREND_RECENT * 2)

    shared = derived[derived["teammate_finish"].notna()]
    margin = (shared["teammate_finish"] - shared["finish_position"]).groupby(shared["driver_id"])
    vs_teammate = margin.apply(lambda s: s.tail(TEAMMATE_WINDOW).mean())

    new_stint = derived["constructor_id"] != by_driver["constructor_id"].shift()
    stint = new_stint.groupby(derived["driver_id"]).cumsum()
    stint_length = derived.groupby([derived["driver_id"], stint])["season"].transform("size")
    latest = derived.assign(stint_length=stint_length).groupby("driver_id").tail(1).set_index("driver_id")
    same_team = drivers.map(latest["constructor_id"]) == teams
    with_team = drivers.map(latest["stint_length"]).where(same_team, 0).fillna(0)

    result = pd.DataFrame(
        {
            "driver_age": (race["date"] - race["driver_birth_date"]).dt.days / DAYS_PER_YEAR,
            "driver_starts": starts,
            "is_rookie": (starts == 0).astype("float64"),
            "driver_form_trend": trend,
            "driver_vs_teammate_10": drivers.map(vs_teammate),
            "races_with_team": with_team,
        },
        index=race.index,
    )
    return result[COLUMNS].astype("float64")
