"""Turn raw Jolpica race lists into the tidy race table."""

from __future__ import annotations

import pandas as pd

from f1predictor.schema import RACE_TABLE_COLUMNS, RACE_TABLE_DTYPES


def parse_lap_time(text: str | None) -> float | None:
    """Seconds from a lap time like "1:29.000" or "59.100"; None for a missing or empty time."""
    if not text:
        return None
    minutes, _, seconds = text.rpartition(":")
    return (60 * int(minutes) if minutes else 0) + float(seconds)


def best_qualifying_time(row: dict) -> float | None:
    """The quickest of Q1, Q2 and Q3 in seconds, None if the driver set no time."""
    times = [parse_lap_time(row.get(session)) for session in ("Q1", "Q2", "Q3")]
    times = [t for t in times if t is not None]
    return min(times) if times else None


def build_race_table(results: list[dict], qualifying: list[dict]) -> pd.DataFrame:
    """One row per driver per race, sorted by season, round, finish position.

    `results` and `qualifying` are the race lists returned by JolpicaClient.
    Notes on the rules applied:
    - finish_position is the API's `position`, which also orders retired drivers.
    - A pit-lane start (grid 0) is treated as starting last: grid_position is
      set to the number of cars in that race.
    - qualifying_position is NA when the driver has no qualifying result.
    - qualifying_time is the quickest of Q1, Q2 and Q3 in seconds, NaN when the
      driver set no time.
    - Driver names are dropped; driver_id is the key. The birth date is kept
      (NaT when the API has none) so age can be computed at each race date.
    """
    qualifying_positions = {}
    qualifying_times = {}
    for race in qualifying:
        for row in race["QualifyingResults"]:
            key = (int(race["season"]), int(race["round"]), row["Driver"]["driverId"])
            qualifying_positions[key] = int(row["position"])
            qualifying_times[key] = best_qualifying_time(row)

    records = []
    for race in results:
        season, round_ = int(race["season"]), int(race["round"])
        field_size = len(race["Results"])
        for row in race["Results"]:
            driver_id = row["Driver"]["driverId"]
            grid = int(row["grid"])
            records.append(
                {
                    "season": season,
                    "round": round_,
                    "race_name": race["raceName"],
                    "circuit_id": race["Circuit"]["circuitId"],
                    "date": race["date"],
                    "driver_id": driver_id,
                    "driver_birth_date": row["Driver"].get("dateOfBirth"),
                    "constructor_id": row["Constructor"]["constructorId"],
                    "grid_position": grid if grid > 0 else field_size,
                    "qualifying_position": qualifying_positions.get((season, round_, driver_id)),
                    "qualifying_time": qualifying_times.get((season, round_, driver_id)),
                    "finish_position": int(row["position"]),
                    "status": row["status"],
                    "points": float(row["points"]),
                }
            )

    table = pd.DataFrame(records, columns=RACE_TABLE_COLUMNS)
    table["date"] = pd.to_datetime(table["date"])
    table["driver_birth_date"] = pd.to_datetime(table["driver_birth_date"], errors="coerce")
    table = table.astype(RACE_TABLE_DTYPES)
    return table.sort_values(["season", "round", "finish_position"]).reset_index(drop=True)


def validate_race_table(table: pd.DataFrame) -> None:
    """Raise ValueError if the table breaks an invariant later code relies on."""
    if list(table.columns) != RACE_TABLE_COLUMNS:
        raise ValueError(f"unexpected columns: {list(table.columns)}")

    duplicated = table.duplicated(["season", "round", "driver_id"], keep=False)
    if duplicated.any():
        examples = table.loc[duplicated, ["season", "round", "driver_id"]].head(3).values.tolist()
        raise ValueError(f"duplicate driver rows within a race, e.g. {examples}")

    for (season, round_), race in table.groupby(["season", "round"]):
        expected = list(range(1, len(race) + 1))
        if sorted(race["finish_position"]) != expected:
            raise ValueError(
                f"finish_position is not 1..{len(race)} in season {season} round {round_}"
            )
