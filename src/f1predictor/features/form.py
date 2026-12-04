"""Recent form of the driver and of his current team, and the championship standing."""

from __future__ import annotations

import pandas as pd

from f1predictor.eval.baselines import championship_order
from f1predictor.features.helpers import with_derived

COLUMNS = [
    "driver_avg_finish_5",
    "driver_avg_gain_5",
    "driver_dnf_rate_10",
    "team_avg_finish_5",
    "team_avg_gain_5",
    "team_dnf_rate_10",
    "points_before_race",
    "championship_rank",
]

FORM_WINDOW = 5
DNF_WINDOW = 10


def compute(history: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    """Form features for each driver of `race`, from earlier races only.

    Driver windows cover the driver's own last starts, whatever team he drove for.
    Team windows cover the *current* constructor's last race weekends, averaging
    its cars within a weekend. A window shorter than its size uses what exists;
    no history at all gives NaN. Team identity is the constructorId, so a renamed
    team starts afresh.

    points_before_race counts points from the race results table only, so points
    scored in sprint races are missing and totals can be below the official ones.
    """
    derived = with_derived(history).sort_values(["season", "round"], kind="stable")

    by_driver = derived.groupby("driver_id")
    recent = by_driver.tail(FORM_WINDOW).groupby("driver_id")
    driver_dnf = by_driver.tail(DNF_WINDOW).groupby("driver_id")["dnf"].mean()

    weekends = (
        derived.groupby(["constructor_id", "season", "round"], sort=False)
        .agg(
            finish=("finish_position", "mean"),
            gain=("gain", "mean"),
            dnf_cars=("dnf", "sum"),
            cars=("dnf", "size"),
        )
        .reset_index()
        .sort_values(["season", "round"], kind="stable")
    )
    by_team = weekends.groupby("constructor_id")
    team_recent = by_team.tail(FORM_WINDOW).groupby("constructor_id")
    team_dnf_window = by_team.tail(DNF_WINDOW).groupby("constructor_id")[["dnf_cars", "cars"]].sum()
    team_dnf = team_dnf_window["dnf_cars"] / team_dnf_window["cars"]

    drivers, teams = race["driver_id"], race["constructor_id"]
    points = -championship_order(history, race)

    result = pd.DataFrame(
        {
            "driver_avg_finish_5": drivers.map(recent["finish_position"].mean()),
            "driver_avg_gain_5": drivers.map(recent["gain"].mean()),
            "driver_dnf_rate_10": drivers.map(driver_dnf),
            "team_avg_finish_5": teams.map(team_recent["finish"].mean()),
            "team_avg_gain_5": teams.map(team_recent["gain"].mean()),
            "team_dnf_rate_10": teams.map(team_dnf),
            "points_before_race": points,
            "championship_rank": points.rank(ascending=False, method="min"),
        },
        index=race.index,
    )
    return result[COLUMNS].astype("float64")
