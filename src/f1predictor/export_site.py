"""Write the data files of the website.

    python -m f1predictor.export_site

Everything on the site comes from these files: the probabilities of every test race
(computed from earlier races only), and the car and driver pace of the skill model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from f1predictor.config import data_dir
from f1predictor.data.build import load_race_table
from f1predictor.data.incidents import download_incidents
from f1predictor.data.jolpica import JolpicaClient
from f1predictor.data.practice import (
    FIRST_PRACTICE_SEASON,
    add_practice_columns,
    download_practice,
    load_practice,
    qualifying_times,
)
from f1predictor.data.openf1 import OpenF1Client
from f1predictor.eval.splits import iter_races, pre_qualifying_view
from f1predictor.features import feature_columns
from f1predictor.live import driver_codes, fetch_entrants, fetch_next_race, fetch_upcoming
from f1predictor.models.probability import FULL_COLUMNS, PlackettLucePredictor
from f1predictor.models.ranker import RankerPredictor
from f1predictor.models.skill import LINEAGE, car_pace, driver_advantage, fit, prepare

DEFAULT_SITE = Path(__file__).resolve().parents[2] / "site"
FIRST_SITE_SEASON = 2018
ALL_GROUPS = ("current", "form", "track", "career", "pace")
PROBABILITY_FIELDS = ["p_win", "p_podium", "p_top10", "expected_finish", "finish_sd", "expected_points"]


def seasons_from(table: pd.DataFrame, first: int) -> list[int]:
    """Every season from `first` to the latest one in the table."""
    return list(range(first, int(table["season"].max()) + 1))


def calendar_entry(race: dict) -> dict:
    """One race of the calendar, from the race as the API lists it."""
    circuit = race["Circuit"]
    return {
        "round": int(race["round"]),
        "name": race["raceName"],
        "date": race["date"],
        "circuit_id": circuit["circuitId"],
        "circuit": circuit["circuitName"],
        "locality": circuit["Location"]["locality"],
        "country": circuit["Location"]["country"],
    }


def directory(results: list[dict]) -> dict:
    """Names of the races, drivers and teams, from the raw race lists of the API."""
    races: dict[str, list[dict]] = {}
    drivers: dict[str, dict] = {}
    teams: dict[str, str] = {}
    for race in results:
        races.setdefault(race["season"], []).append(calendar_entry(race))
        for row in race["Results"]:
            driver = row["Driver"]
            drivers[driver["driverId"]] = {
                "name": f"{driver['givenName']} {driver['familyName']}",
                "short": f"{driver['givenName'][0]}. {driver['familyName']}",
                "code": driver.get("code", driver["familyName"][:3].upper()),
                "number": int(driver.get("permanentNumber", row["number"])),
            }
            teams[row["Constructor"]["constructorId"]] = row["Constructor"]["name"]
    for season in races:
        races[season].sort(key=lambda r: r["round"])
    return {"races": races, "drivers": drivers, "teams": teams}


def circuit_winners(results: list[dict], keep: int = 5) -> dict[str, list[dict]]:
    """The latest winners of every circuit, newest first."""
    by_circuit: dict[str, list[dict]] = {}
    for race in sorted(results, key=lambda r: (int(r["season"]), int(r["round"]))):
        winner = next((row for row in race["Results"] if row["position"] == "1"), None)
        if winner is not None:
            by_circuit.setdefault(race["Circuit"]["circuitId"], []).append(
                {"season": int(race["season"]), "driver": winner["Driver"]["driverId"]}
            )
    return {circuit: winners[::-1][:keep] for circuit, winners in by_circuit.items()}


def race_payloads(rows: pd.DataFrame) -> dict[int, list[dict]]:
    """Per season, the list of races with every driver's forecast and result."""
    payloads: dict[int, list[dict]] = {}
    for (season, round_), race in rows.groupby(["season", "round"], sort=True):
        ordered = race.sort_values(["p_win", "expected_finish"], ascending=[False, True], kind="stable")
        drivers = []
        upcoming = bool(race["finish_position"].isna().all())
        for row in ordered.itertuples():
            entry = {
                "id": str(row.driver_id),
                "team": str(row.constructor_id),
                "grid": int(row.grid_position),
                "finish": None if upcoming else int(row.finish_position),
            }
            entry.update({field: round(float(getattr(row, field)), 4) for field in PROBABILITY_FIELDS})
            drivers.append(entry)
        entry = {"round": int(round_), "drivers": drivers}
        if upcoming:
            entry["upcoming"] = True
        payloads.setdefault(int(season), []).append(entry)
    return payloads


def _finished(status: str) -> bool:
    return status in ("Finished", "Lapped") or status.startswith("+")


def add_race_facts(payloads: dict[int, list[dict]], table: pd.DataFrame, incidents: dict) -> None:
    """Add to every finished race what happened in it: for the page that compares it with the forecast.

    A driver entry gets the qualifying position (`quali`), why they did not finish (`out`),
    and from `download_incidents` the laps completed and the penalties; the race gets `events`.
    """
    rows = {(int(r.season), int(r.round), str(r.driver_id)): r for r in table.itertuples()}
    for season, races in payloads.items():
        for race in races:
            if race.get("upcoming"):
                continue
            found = incidents.get((season, race["round"]))
            if found is not None:
                race["events"] = found["events"]
            for entry in race["drivers"]:
                row = rows.get((season, race["round"], entry["id"]))
                if row is not None:
                    if not pd.isna(row.qualifying_position):
                        entry["quali"] = int(row.qualifying_position)
                    if not pd.isna(row.status) and not _finished(str(row.status)):
                        entry["out"] = str(row.status)
                if found is not None:
                    entry.update(found["drivers"].get(entry["id"], {}))


def full_predictor() -> PlackettLucePredictor:
    source = RankerPredictor(ALL_GROUPS, feature_columns(ALL_GROUPS))
    return PlackettLucePredictor(ALL_GROUPS, FULL_COLUMNS, feature_source=source)


def predict_upcoming(table: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    """Forecast of a race that has not been run: the same rows as `predict_races`, without a result."""
    forecast = full_predictor()(table, race)
    part = race[["season", "round", "driver_id", "constructor_id", "grid_position"]].copy()
    part["finish_position"] = float("nan")
    return pd.concat([part, forecast[PROBABILITY_FIELDS]], axis=1)


QUALIFYING_FIELDS = ["p_win", "p_podium", "p_top10", "expected_finish", "finish_sd"]


def qualifying_predictor():
    from f1predictor.eval.run_qualifying import GROUPS, PUBLISHED_RIDGE, PUBLISHED_STAGES, QUALIFYING_COLUMNS

    source = RankerPredictor(GROUPS, feature_columns(GROUPS))
    return PlackettLucePredictor(
        GROUPS, QUALIFYING_COLUMNS, ridge=PUBLISHED_RIDGE, stages=PUBLISHED_STAGES,
        target="qualifying_position", refit="race", feature_source=source,
    )


def _qualifying_rows(race: pd.DataFrame, forecast: pd.DataFrame, actual) -> pd.DataFrame:
    part = race[["season", "round", "driver_id", "constructor_id"]].copy()
    part["fp_gap_pct"] = race["fp_gap_pct"] if "fp_gap_pct" in race.columns else float("nan")
    part["qualifying_position"] = pd.Series(actual, index=race.index).astype("Int64")
    return pd.concat([part, forecast[QUALIFYING_FIELDS]], axis=1)


def predict_qualifying(table: pd.DataFrame, seasons=None) -> pd.DataFrame:
    """Forecasts made before qualifying, with the practice of the weekend, and the real result.

    `table` must already have the practice columns (`add_practice_columns`).
    """
    predictor = qualifying_predictor()
    parts = []
    seasons = seasons or seasons_from(table, FIRST_PRACTICE_SEASON)
    for history, race, truth in iter_races(table, seasons, stage="qualifying"):
        parts.append(_qualifying_rows(race, predictor(history, race), truth["qualifying_position"]))
    return pd.concat(parts, ignore_index=True)


def predict_upcoming_qualifying(table: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    """The same for a weekend that has no row in the table yet; `race` has practice columns and the real result."""
    actual = race["qualifying_position"].to_numpy()
    hidden = pre_qualifying_view(race)
    return _qualifying_rows(hidden, qualifying_predictor()(table, hidden), pd.Series(actual, index=race.index))


def qualifying_payloads(rows: pd.DataFrame) -> dict[tuple[int, int], dict]:
    """Per (season, round), the drivers' qualifying forecast, ordered by expected position."""
    payloads: dict[tuple[int, int], dict] = {}
    for (season, round_), race in rows.groupby(["season", "round"], sort=True):
        ordered = race.sort_values(["expected_finish", "p_win"], ascending=[True, False], kind="stable")
        drivers = []
        for row in ordered.itertuples():
            entry = {
                "id": str(row.driver_id),
                "team": str(row.constructor_id),
                "practice_gap": None if pd.isna(row.fp_gap_pct) else round(float(row.fp_gap_pct), 3),
                "actual": None if pd.isna(row.qualifying_position) else int(row.qualifying_position),
            }
            entry.update({field: round(float(getattr(row, field)), 4) for field in QUALIFYING_FIELDS})
            drivers.append(entry)
        payload = {"drivers": drivers}
        if race["qualifying_position"].isna().all():
            payload["upcoming"] = True
        payloads[(int(season), int(round_))] = payload
    return payloads


def fill_qualifying_times(table: pd.DataFrame, results: list[dict], codes: dict[str, str], openf1) -> pd.DataFrame:
    """Qualifying times of races (2023 on) where the results source has none, from OpenF1.

    The source of the race table can lag behind for the latest race, and a race without
    times would be missing from the pace of the cars. The input table is not changed.
    """
    empty = table.groupby(["season", "round"])["qualifying_time"].apply(lambda times: bool(times.isna().all()))
    keys = {key for key, is_empty in empty.items() if is_empty and key[0] >= FIRST_PRACTICE_SEASON}
    if not keys:
        return table
    races = [r for r in results if (int(r["season"]), int(r["round"])) in keys]
    fill = qualifying_times(openf1, races, codes, sorted({key[0] for key in keys}))
    merged = table.merge(
        fill.rename(columns={"best_time": "_openf1"}), on=["season", "round", "driver_id"], how="left"
    )
    merged["qualifying_time"] = merged["qualifying_time"].fillna(merged["_openf1"])
    return merged.drop(columns="_openf1")


def pace_by_race(rows: pd.DataFrame) -> dict[int, list[dict]]:
    """For every race, how quick each team's car was in that weekend's qualifying.

    A team's time is the best qualifying time of its drivers. The gap is in percent of the
    pole time, and the teams are ranked from 1. A team with no time that weekend is left out.
    `rows` needs season, round, race_name, date, constructor_id and qualifying_time.
    """
    result: dict[int, list[dict]] = {}
    timed = rows.dropna(subset=["qualifying_time"])
    for (season, round_), race in timed.groupby(["season", "round"], sort=True):
        best = race.groupby("constructor_id")["qualifying_time"].min().sort_values()
        pole = best.iloc[0]
        teams = [
            {"team": str(team), "gap": round(float((time / pole - 1) * 100), 3), "rank": rank}
            for rank, (team, time) in enumerate(best.items(), start=1)
        ]
        first = race.iloc[0]
        result.setdefault(int(season), []).append(
            {
                "round": int(round_),
                "name": str(first["race_name"]),
                "date": pd.Timestamp(first["date"]).strftime("%Y-%m-%d"),
                "teams": teams,
            }
        )
    return result


def predict_races(table: pd.DataFrame, seasons=None) -> pd.DataFrame:
    """Forecasts of the full model for every race since 2018, with the grid and the result."""
    predictor = full_predictor()
    parts = []
    for history, race, truth in iter_races(table, seasons or seasons_from(table, FIRST_SITE_SEASON)):
        forecast = predictor(history, race)
        part = race[["season", "round", "driver_id", "constructor_id", "grid_position"]].copy()
        part["finish_position"] = truth["finish_position"]
        parts.append(pd.concat([part, forecast[PROBABILITY_FIELDS]], axis=1))
    return pd.concat(parts, ignore_index=True)


def skill_payload(table: pd.DataFrame, samples: int = 500, chains: int = 4) -> dict:
    """Car pace, driver advantage and the car-versus-driver spread of the skill model."""
    from f1predictor.eval.run_skill import spread_by_season

    data = prepare(table)
    result = fit(data, num_warmup=samples, num_samples=samples, num_chains=chains)
    cars = car_pace(result.samples, data)
    drivers = driver_advantage(result.samples, data)
    spread = spread_by_season(result.samples, data)
    return {
        "car": {
            str(season): [
                {"team": r.team, "gap": round(r.gap_pct, 3), "low": round(r.low, 3), "high": round(r.high, 3)}
                for r in frame.sort_values("gap_pct").itertuples()
            ]
            for season, frame in cars.groupby("season")
        },
        "driver": {
            str(season): [
                {
                    "driver": r.driver,
                    "advantage": round(r.advantage_pct, 3),
                    "low": round(r.low, 3),
                    "high": round(r.high, 3),
                }
                for r in frame.sort_values("advantage_pct", ascending=False).itertuples()
            ]
            for season, frame in drivers.groupby("season")
        },
        "spread": [
            {"season": int(r.season), "car": round(r.car_spread, 3), "driver": round(r.driver_spread, 3)}
            for r in spread.itertuples()
        ],
    }


def rename_lineages(payload: dict, table: pd.DataFrame) -> None:
    """Show each car lineage of the skill model under the name the team raced with that season.

    The model keeps renamed teams as one car (Sauber, Alfa Romeo and Audi are one lineage).
    On the site a season should still read Audi in 2026 and Alfa Romeo in 2019. Changes
    `payload` in place; running it again changes nothing.
    """
    names: dict[tuple[int, str], str] = {}
    for (season, constructor), _ in table.groupby(["season", "constructor_id"]).size().sort_values().items():
        names[(int(season), LINEAGE.get(str(constructor), str(constructor)))] = str(constructor)
    for season, cars in payload["car"].items():
        for car in cars:
            car["team"] = names.get((int(season), car["team"]), car["team"])


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the data files of the website.")
    parser.add_argument("--site", type=Path, default=DEFAULT_SITE)
    parser.add_argument("--samples", type=int, default=500, help="warm-up and sampling draws of the skill fit")
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--skip-skill", action="store_true", help="do not refit the skill model")
    parser.add_argument("--live", action="store_true", help="add the next race once its qualifying is over")
    args = parser.parse_args(argv)

    table = load_race_table()
    client = JolpicaClient(data_dir())
    openf1 = OpenF1Client(data_dir())
    results = [race for season in sorted(table["season"].unique()) for race in client.races(int(season), "results")]
    codes = driver_codes(results)
    table = fill_qualifying_times(table, results, codes, openf1)
    names = directory(results)

    rows = predict_races(table)
    practice = load_practice()
    quali_table = add_practice_columns(table, practice)
    quali_rows = predict_qualifying(quali_table)
    pace_rows = table
    if args.live:
        schedule = fetch_next_race()
        found, entrants = None, {}
        if schedule is not None:
            entrants = fetch_entrants(int(schedule["season"]))
            try:
                found = fetch_upcoming(table, codes, openf1, schedule, pd.Timestamp.now(tz="UTC"), entrants)
            except ValueError as error:  # a stand-in the entry list does not have yet
                print(f"no forecast for the next race: {error}")
        if found is None:
            print("no upcoming race to add (its qualifying is not over, or the season has ended)")
        else:
            meta, race = found
            pace_rows = pd.concat([table, race], ignore_index=True)
            names["races"].setdefault(str(meta["season"]), []).append(calendar_entry(schedule))
            for code, e in entrants.items():
                names["drivers"].setdefault(
                    e["id"],
                    {"name": f"{e['given']} {e['family']}", "short": f"{e['given'][:1]}. {e['family']}",
                     "code": code, "number": e["number"]},
                )
            rows = pd.concat([rows, predict_upcoming(table, race)], ignore_index=True)
            current = {**codes, **{code: e["id"] for code, e in entrants.items()}}
            weekend = download_practice(openf1, [schedule], current, [meta["season"]])
            race_with_practice = add_practice_columns(race, pd.concat([practice, weekend], ignore_index=True))
            quali_rows = pd.concat([quali_rows, predict_upcoming_qualifying(quali_table, race_with_practice)], ignore_index=True)
            print(f"added {meta['race_name']} {meta['season']} (round {meta['round']}, grid from qualifying)")

    out = args.site / "data"
    qualifying = qualifying_payloads(quali_rows)
    forecasts = race_payloads(rows)
    index = {**names, "test_seasons": sorted(forecasts), "circuit_winners": circuit_winners(results)}
    _write(out / "index.json", index)
    add_race_facts(forecasts, table, download_incidents(openf1, results, codes, today=pd.Timestamp.now()))
    for season, races in forecasts.items():
        for race in races:
            forecast = qualifying.get((season, race["round"]))
            if forecast is not None:
                race["qualifying"] = forecast["drivers"]
                if forecast.get("upcoming"):
                    race["qualifying_upcoming"] = True
        _write(out / "races" / f"{season}.json", {"season": season, "races": races})
        print(f"season {season}: {len(races)} races", flush=True)
    _write(out / "pace-by-race.json", pace_by_race(pace_rows))
    if args.skip_skill:
        pace_path = out / "pace.json"
        if pace_path.exists():
            pace = json.loads(pace_path.read_text(encoding="utf-8"))
            rename_lineages(pace, table)
            _write(pace_path, pace)
    else:
        pace = skill_payload(table, args.samples, args.chains)
        rename_lineages(pace, table)
        _write(out / "pace.json", pace)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
