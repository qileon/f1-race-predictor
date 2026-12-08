"""The race that has not been run yet: its rows are built from the qualifying session.

A forecast needs the same pre-race columns as every race of the race table. For an
upcoming race they come from three places: the race calendar (name, circuit, date),
the qualifying session of OpenF1 (grid, times and the team of every driver), and the
earlier races (birth date; for a driver new to the sport, the entry list of the season).
The grid is taken to be the qualifying order, since penalties
are not known to the data sources before the race.
"""

from __future__ import annotations

import pandas as pd
import requests

from f1predictor.data.openf1 import best_session_time, session_by_name
from f1predictor.schema import PRE_RACE_COLUMNS, RACE_TABLE_DTYPES

NEXT_RACE_URL = "https://api.jolpi.ca/ergast/f1/current/next.json"
ENTRANTS_URL = "https://api.jolpi.ca/ergast/f1/{season}/drivers.json?limit=100"
# Team names of OpenF1 to the constructor ids of the race table
TEAM_IDS = {
    "Alpine": "alpine",
    "Aston Martin": "aston_martin",
    "Audi": "audi",
    "Cadillac": "cadillac",
    "Ferrari": "ferrari",
    "Haas F1 Team": "haas",
    "McLaren": "mclaren",
    "Mercedes": "mercedes",
    "Racing Bulls": "rb",
    "Red Bull Racing": "red_bull",
    "Williams": "williams",
}


def driver_codes(results: list[dict]) -> dict[str, str]:
    """Three-letter driver code (as OpenF1 uses it) to Jolpica driver id, from the raw race lists."""
    codes: dict[str, str] = {}
    for race in results:
        for row in race["Results"]:
            code = row["Driver"].get("code")
            if code:
                codes[code] = row["Driver"]["driverId"]
    return codes


def entrants_from(drivers: list[dict]) -> dict[str, dict]:
    """The drivers of a season by three-letter code, from the driver list of the API."""
    return {
        d["code"]: {
            "id": d["driverId"],
            "birth_date": d.get("dateOfBirth"),
            "given": d.get("givenName", ""),
            "family": d.get("familyName", ""),
            "number": int(d["permanentNumber"]) if d.get("permanentNumber") else None,
        }
        for d in drivers
        if d.get("code")
    }


def fetch_entrants(season: int) -> dict[str, dict]:
    """The drivers entered in a season, by three-letter code."""
    response = requests.get(ENTRANTS_URL.format(season=season), timeout=30)
    response.raise_for_status()
    return entrants_from(response.json()["MRData"]["DriverTable"]["Drivers"])


def build_upcoming(
    meta: dict,
    qualifying: list[dict],
    acronyms: dict[int, str],
    codes: dict[str, str],
    history: pd.DataFrame,
    teams: dict[int, str] | None = None,
    birth_dates: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Pre-race rows of an upcoming race, ordered by grid position.

    `meta` has season, round, race_name, circuit_id and date; `qualifying` is the OpenF1
    session result; `acronyms` maps a car number to its three-letter code and `codes`
    that code to the driver id of the race table. `teams` maps a car number to the team
    name of the session, which is what is right after a move over the winter; without it the
    team of the driver's last race is used. `birth_dates` covers drivers with no earlier
    race. A driver that cannot be placed is an error, so nobody silently drops out.
    """
    latest = history.sort_values(["season", "round"]).groupby("driver_id").tail(1).set_index("driver_id")

    records, unknown = [], []
    for row in qualifying:
        code = acronyms.get(row["driver_number"])
        driver_id = codes.get(code)
        team = TEAM_IDS.get((teams or {}).get(row["driver_number"]))
        known = driver_id in latest.index
        if team is None and known:
            team = latest.loc[driver_id, "constructor_id"]
        if driver_id is None or team is None or not (known or driver_id in (birth_dates or {})):
            unknown.append(code or str(row["driver_number"]))
            continue
        birth_date = latest.loc[driver_id, "driver_birth_date"] if known else birth_dates[driver_id]
        records.append(
            {
                **{key: meta[key] for key in ("season", "round", "race_name", "circuit_id", "date")},
                "driver_id": driver_id,
                "driver_birth_date": pd.Timestamp(birth_date),
                "constructor_id": team,
                "grid_position": int(row["position"]),
                "qualifying_position": int(row["position"]),
                "qualifying_time": best_session_time(row.get("duration")),
            }
        )
    if unknown:
        raise ValueError(f"drivers not found in the race table: {', '.join(unknown)}")

    race = pd.DataFrame(records, columns=PRE_RACE_COLUMNS)
    race["date"] = pd.to_datetime(race["date"])
    race["qualifying_time"] = race["qualifying_time"].astype("float64")
    race = race.astype({column: RACE_TABLE_DTYPES[column] for column in PRE_RACE_COLUMNS})
    return race.sort_values("grid_position").reset_index(drop=True)


def fetch_next_race() -> dict | None:
    """The next race of the calendar as the API lists it, None when the season is over."""
    response = requests.get(NEXT_RACE_URL, timeout=30)
    response.raise_for_status()
    races = response.json()["MRData"]["RaceTable"]["Races"]
    return races[0] if races else None


def fetch_upcoming(
    history: pd.DataFrame,
    codes: dict[str, str],
    openf1,
    schedule: dict,
    now: pd.Timestamp,
    entrants: dict[str, dict] | None = None,
) -> tuple[dict, pd.DataFrame] | None:
    """Meta and pre-race rows of the next race, or None while its qualifying is not over.

    `schedule` is the race as listed by the calendar, `openf1` an OpenF1Client and `now`
    the current time (timezone aware). `entrants` (see `fetch_entrants`) adds drivers with
    no earlier race. The qualifying result is always downloaded afresh.
    """
    meta = {
        "season": int(schedule["season"]),
        "round": int(schedule["round"]),
        "race_name": schedule["raceName"],
        "circuit_id": schedule["Circuit"]["circuitId"],
        "date": schedule["date"],
    }
    sessions = openf1.sessions(meta["season"], refresh=True)
    race_day = [s for s in sessions if s["session_name"] == "Race" and s["date_start"][:10] == meta["date"]]
    if not race_day:
        return None
    qualifying = session_by_name(sessions, race_day[0]["meeting_key"], "Qualifying")
    if qualifying is None or pd.Timestamp(qualifying["date_end"]) > now:
        return None
    result = openf1.session_result(qualifying["session_key"], refresh=True)
    if not result:
        return None
    drivers = openf1.drivers(qualifying["session_key"], refresh=True)
    acronyms = {d["driver_number"]: d["name_acronym"] for d in drivers}
    teams = {d["driver_number"]: d.get("team_name") for d in drivers}
    entrants = entrants or {}
    codes = {**codes, **{code: e["id"] for code, e in entrants.items()}}
    birth_dates = {e["id"]: e["birth_date"] for e in entrants.values()}
    return meta, build_upcoming(meta, result, acronyms, codes, history, teams, birth_dates)
