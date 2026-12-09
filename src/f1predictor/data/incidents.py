"""What happened during a race, from OpenF1, to set a forecast next to the result.

Safety cars, red flags, rain, penalties, retirements and the tyres each driver used are
facts about the race. They are
shown on the website and are never used as model inputs: none of them is known before the
start. They are also not a full explanation of a surprise (strategy and tyre wear, for
example, are not in this list).
"""

from __future__ import annotations

import re

import pandas as pd

from f1predictor.data.practice import FIRST_PRACTICE_SEASON, weekend_sessions

PENALTY = re.compile(
    r"^FIA STEWARDS: (?:LAP \d+ TURN \d+ INCIDENT )?"
    r"(?P<kind>DRIVE THROUGH|STOP-AND-GO|\d+ SECOND (?:TIME|STOP/GO|STOP AND GO)) PENALTY"
    r" FOR CAR (?P<number>\d+) \(\w+\)(?: ?- ?(?P<reason>.+?))?(?: \(\d\d:\d\d(?::\d\d)?\))?$"
)


def race_events(control: list[dict], weather: list[dict]) -> dict:
    """Interruptions of a race from the race control messages, and whether it rained."""
    safety_car = virtual = red = 0
    for row in control:
        text = row.get("message") or ""
        if row.get("category") == "SafetyCar" and text.endswith("DEPLOYED"):
            if "VIRTUAL" in text or "VSC" in text:
                virtual += 1
            else:
                safety_car += 1
        elif row.get("flag") == "RED":
            red += 1
    rain = any(bool(row.get("rainfall")) for row in weather)
    return {"safety_car": safety_car, "virtual_safety_car": virtual, "red_flag": red, "rain": rain}


def _penalty_text(kind: str, reason: str | None) -> str:
    if kind in ("DRIVE THROUGH", "STOP-AND-GO"):
        name = "drive-through" if kind == "DRIVE THROUGH" else "stop-and-go"
    else:
        seconds = kind.split()[0]
        name = f"{seconds} s" if kind.endswith("TIME") else f"{seconds} s stop-and-go"
    return f"{name} penalty: {reason.lower()}" if reason else f"{name} penalty"


def driver_incidents(
    control: list[dict], results: list[dict], acronyms: dict[int, str], codes: dict[str, str]
) -> dict[str, dict]:
    """Per driver id: the penalties given, and the laps completed by one who did not finish."""
    drivers: dict[str, dict] = {}
    for row in control:
        found = PENALTY.match(row.get("message") or "")
        if found is None:
            continue
        driver_id = codes.get(acronyms.get(int(found["number"])))
        if driver_id is not None:
            penalties = drivers.setdefault(driver_id, {}).setdefault("penalties", [])
            penalties.append(_penalty_text(found["kind"], found["reason"]))
    for row in results:
        driver_id = codes.get(acronyms.get(row["driver_number"]))
        if driver_id is not None and row.get("dnf") and row.get("number_of_laps") is not None:
            drivers.setdefault(driver_id, {})["out_lap"] = int(row["number_of_laps"])
    return drivers


TYRE_LETTERS = {"SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W"}


def driver_tyres(stints: list[dict], acronyms: dict[int, str], codes: dict[str, str]) -> dict[str, list[dict]]:
    """Per driver id, the tyres of every stint in order: compound letter and first and last lap."""
    tyres: dict[str, list[dict]] = {}
    for row in sorted(stints, key=lambda r: (r["driver_number"], r["stint_number"])):
        driver_id = codes.get(acronyms.get(row["driver_number"]))
        if driver_id is not None:
            tyres.setdefault(driver_id, []).append(
                {"c": TYRE_LETTERS.get(row.get("compound"), "?"), "from": row.get("lap_start"), "to": row.get("lap_end")}
            )
    return tyres


def download_incidents(
    openf1,
    races: list[dict],
    codes: dict[str, str],
    today: pd.Timestamp | None = None,
    refresh_days: int = 10,
) -> dict[tuple[int, int], dict]:
    """Per (season, round) of 2023 onwards, the events of the race and of its drivers, tyres included.

    `races` is the raw Jolpica list. A race OpenF1 has nothing about is left out. With
    `today`, the races of the last `refresh_days` days are downloaded again, since
    penalties can be given after the finish.
    """
    result: dict[tuple[int, int], dict] = {}
    seasons = sorted({int(r["season"]) for r in races if int(r["season"]) >= FIRST_PRACTICE_SEASON})
    for season in seasons:
        season_races = [r for r in races if int(r["season"]) == season]
        dates = {int(r["round"]): pd.Timestamp(r["date"]) for r in season_races}
        weekends = weekend_sessions(openf1.sessions(season), season_races, {"Race": "R"})
        for (year, round_), keys in sorted(weekends.items()):
            if "R" not in keys:
                continue
            key = keys["R"]
            again = today is not None and (today - dates[round_]).days <= refresh_days
            control = openf1.get("race_control", refresh=again, session_key=key)
            weather = openf1.get("weather", refresh=again, session_key=key)
            if not control and not weather:
                continue
            acronyms = {d["driver_number"]: d["name_acronym"] for d in openf1.drivers(key)}
            finishers = openf1.session_result(key, refresh=again)
            drivers = driver_incidents(control, finishers, acronyms, codes)
            stints = openf1.get("stints", refresh=again, session_key=key)
            for driver_id, used in driver_tyres(stints, acronyms, codes).items():
                drivers.setdefault(driver_id, {})["tyres"] = used
            result[(year, round_)] = {"events": race_events(control, weather), "drivers": drivers}
    return result
