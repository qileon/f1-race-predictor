"""Practice sessions of a race weekend, from OpenF1, as features of the race table.

For every driver and weekend the best lap of each practice session is downloaded. The
features compare it with the quickest lap of the same session, in percent, so a wet
session or a track that is far from ready does not matter as much as the lap time itself.
Practice laps say little about race pace (fuel, tyres and programmes differ), which is why
they are only judged by how well they predict qualifying and the race.
"""

from __future__ import annotations

import pandas as pd

from f1predictor.data.openf1 import best_session_time
from f1predictor.eval.splits import PRACTICE_COLUMNS

SESSION_NAMES = {"Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3"}
LONG_COLUMNS = ["season", "round", "driver_id", "session", "best_time"]


def weekend_sessions(
    sessions: list[dict], races: list[dict], names: dict[str, str] = SESSION_NAMES
) -> dict[tuple[int, int], dict[str, int]]:
    """For every race of `races` (raw Jolpica list) the OpenF1 keys of its sessions named in `names`.

    By default these are the practice sessions. A weekend is matched by the date of the race
    session; a race with no match is left out.
    """
    meeting_of_date = {s["date_start"][:10]: s["meeting_key"] for s in sessions if s["session_name"] == "Race"}
    result: dict[tuple[int, int], dict[str, int]] = {}
    for race in races:
        meeting = meeting_of_date.get(race["date"])
        if meeting is None:
            continue
        result[(int(race["season"]), int(race["round"]))] = {
            names[s["session_name"]]: s["session_key"]
            for s in sessions
            if s["meeting_key"] == meeting and s["session_name"] in names
        }
    return result


def _recent(race: dict, today: pd.Timestamp | None, days: int) -> bool:
    """Whether the race is within `days` of today, or still to come: its sessions may have changed."""
    if today is None:
        return False
    return (today - pd.Timestamp(race["date"])).days <= days


def download_practice(
    openf1,
    races: list[dict],
    codes: dict[str, str],
    seasons,
    today: pd.Timestamp | None = None,
    refresh_days: int = 10,
) -> pd.DataFrame:
    """One row per driver, practice session and weekend: the best lap in seconds.

    Drivers that are not in the race table (reserves and rookies who only drive on Friday)
    and drivers without a time are left out. With `today`, the weekends of the last
    `refresh_days` days and those still to come are downloaded again, since a session
    cached while it was running is incomplete.
    """
    records = []
    for season in seasons:
        season_races = [r for r in races if int(r["season"]) == season]
        dates = {int(r["round"]): r for r in season_races}
        weekends = weekend_sessions(openf1.sessions(season, refresh=today is not None), season_races)
        for (year, round_), keys in sorted(weekends.items()):
            if not keys:
                continue
            again = _recent(dates[round_], today, refresh_days)
            first = next(iter(keys.values()))
            acronyms = {d["driver_number"]: d["name_acronym"] for d in openf1.drivers(first)}
            for name, key in keys.items():
                for row in openf1.session_result(key, refresh=again):
                    driver_id = codes.get(acronyms.get(row["driver_number"]))
                    time = best_session_time(row.get("duration"))
                    if driver_id is None or time is None:
                        continue
                    records.append(
                        {"season": year, "round": round_, "driver_id": driver_id, "session": name, "best_time": time}
                    )
    return pd.DataFrame(records, columns=LONG_COLUMNS)


def qualifying_times(openf1, races: list[dict], codes: dict[str, str], seasons) -> pd.DataFrame:
    """The best qualifying time of every known driver of the given races, from OpenF1.

    Used where the race results source has no qualifying times (it can lag behind for the
    latest race). Rows: season, round, driver_id, best_time in seconds.
    """
    records = []
    for season in seasons:
        season_races = [r for r in races if int(r["season"]) == season]
        weekends = weekend_sessions(openf1.sessions(season), season_races, {"Qualifying": "Q"})
        for (year, round_), keys in sorted(weekends.items()):
            if "Q" not in keys:
                continue
            acronyms = {d["driver_number"]: d["name_acronym"] for d in openf1.drivers(keys["Q"])}
            for row in openf1.session_result(keys["Q"], refresh=True):
                driver_id = codes.get(acronyms.get(row["driver_number"]))
                time = best_session_time(row.get("duration"))
                if driver_id is not None and time is not None:
                    records.append({"season": year, "round": round_, "driver_id": driver_id, "best_time": time})
    return pd.DataFrame(records, columns=["season", "round", "driver_id", "best_time"])


def add_practice_columns(table: pd.DataFrame, practice: pd.DataFrame) -> pd.DataFrame:
    """The race table with the practice features; missing practice gives NaN (0 sessions)."""
    result = table.drop(columns=[c for c in PRACTICE_COLUMNS if c in table.columns]).copy()
    keys = ["season", "round", "driver_id"]
    if len(practice) == 0:
        for column in PRACTICE_COLUMNS:
            result[column] = float("nan")
        result["fp_sessions"] = 0
        return result

    laps = practice.copy()
    fastest = laps.groupby(["season", "round", "session"])["best_time"].transform("min")
    laps["gap"] = (laps["best_time"] / fastest - 1) * 100
    laps = laps.sort_values(keys + ["session"])
    per_driver = laps.groupby(keys).agg(
        fp_gap_pct=("gap", "min"), fp_gap_last=("gap", "last"), fp_sessions=("gap", "size")
    )
    result = result.merge(per_driver.reset_index(), on=keys, how="left")
    result["fp_sessions"] = result["fp_sessions"].fillna(0).astype(int)
    result["fp_team_gap_pct"] = result.groupby(["season", "round", "constructor_id"])["fp_gap_pct"].transform("min")
    return result


FIRST_PRACTICE_SEASON = 2023
PRACTICE_FILENAME = "practice.parquet"


def load_practice(path=None) -> pd.DataFrame:
    """The saved practice table (empty if it has not been downloaded)."""
    from f1predictor.config import data_dir

    path = path or data_dir() / PRACTICE_FILENAME
    try:
        return pd.read_parquet(path)
    except FileNotFoundError:
        return pd.DataFrame(columns=LONG_COLUMNS)


def main(argv: list[str] | None = None) -> None:
    """Download the practice sessions of 2023 onwards and save them.

        python -m f1predictor.data.practice
    """
    import argparse
    import datetime

    from f1predictor.config import data_dir
    from f1predictor.data.jolpica import JolpicaClient
    from f1predictor.data.openf1 import OpenF1Client
    from f1predictor.live import driver_codes

    parser = argparse.ArgumentParser(description="Download the practice sessions.")
    parser.add_argument("--first", type=int, default=FIRST_PRACTICE_SEASON)
    parser.add_argument("--last", type=int, default=datetime.date.today().year)
    args = parser.parse_args(argv)

    seasons = range(args.first, args.last + 1)
    jolpica = JolpicaClient(data_dir())
    races = [race for season in seasons for race in jolpica.races(season, "results")]
    codes = driver_codes([race for season in range(2014, args.last + 1) for race in jolpica.races(season, "results")])
    table = download_practice(OpenF1Client(data_dir()), races, codes, seasons, today=pd.Timestamp.now())
    out = data_dir() / PRACTICE_FILENAME
    table.to_parquet(out, index=False)
    per_season = table.groupby("season").agg(weekends=("round", "nunique"), rows=("driver_id", "size"))
    print(per_season.to_string())
    print(f"\n{len(table)} rows saved to {out}")


if __name__ == "__main__":
    main()
