"""How the driver and his current team have done at this circuit before."""

from __future__ import annotations

import pandas as pd

from f1predictor.features.helpers import with_derived

COLUMNS = [
    "driver_circuit_avg_finish",
    "driver_circuit_avg_gain",
    "driver_circuit_starts",
    "team_circuit_avg_finish",
]


def compute(history: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    """Circuit-history features for each driver of `race`, from earlier races only.

    The driver columns cover the driver's own earlier starts at this circuit,
    whatever team he drove for. team_circuit_avg_finish covers the *current*
    constructor's earlier race weekends here, averaging its cars within a
    weekend. With no earlier visit the averages are NaN and the start count is 0.
    """
    derived = with_derived(history)
    here = derived[derived["circuit_id"].isin(race["circuit_id"].unique())]

    by_driver = here.groupby("driver_id")
    weekends = here.groupby(["constructor_id", "season", "round"])["finish_position"].mean()
    team_average = weekends.groupby("constructor_id").mean()

    drivers, teams = race["driver_id"], race["constructor_id"]
    result = pd.DataFrame(
        {
            "driver_circuit_avg_finish": drivers.map(by_driver["finish_position"].mean()),
            "driver_circuit_avg_gain": drivers.map(by_driver["gain"].mean()),
            "driver_circuit_starts": drivers.map(by_driver.size()).fillna(0),
            "team_circuit_avg_finish": teams.map(team_average),
        },
        index=race.index,
    )
    return result[COLUMNS].astype("float64")
