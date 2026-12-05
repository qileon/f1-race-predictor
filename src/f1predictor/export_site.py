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
from f1predictor.data.jolpica import JolpicaClient
from f1predictor.eval.splits import iter_races
from f1predictor.features import feature_columns
from f1predictor.models.probability import FULL_COLUMNS, PlackettLucePredictor
from f1predictor.models.ranker import RankerPredictor
from f1predictor.models.skill import car_pace, driver_advantage, fit, prepare

DEFAULT_SITE = Path(__file__).resolve().parents[2] / "site"
TEST_SEASONS = list(range(2018, 2027))
ALL_GROUPS = ("current", "form", "track", "career", "pace")
PROBABILITY_FIELDS = ["p_win", "p_podium", "p_top10", "expected_finish", "finish_sd", "expected_points"]


def directory(results: list[dict]) -> dict:
    """Names of the races, drivers and teams, from the raw race lists of the API."""
    races: dict[str, list[dict]] = {}
    drivers: dict[str, dict] = {}
    teams: dict[str, str] = {}
    for race in results:
        circuit = race["Circuit"]
        races.setdefault(race["season"], []).append(
            {
                "round": int(race["round"]),
                "name": race["raceName"],
                "date": race["date"],
                "circuit_id": circuit["circuitId"],
                "circuit": circuit["circuitName"],
                "locality": circuit["Location"]["locality"],
                "country": circuit["Location"]["country"],
            }
        )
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
        for row in ordered.itertuples():
            entry = {
                "id": str(row.driver_id),
                "team": str(row.constructor_id),
                "grid": int(row.grid_position),
                "finish": int(row.finish_position),
            }
            entry.update({field: round(float(getattr(row, field)), 4) for field in PROBABILITY_FIELDS})
            drivers.append(entry)
        payloads.setdefault(int(season), []).append({"round": int(round_), "drivers": drivers})
    return payloads


def predict_races(table: pd.DataFrame, seasons=TEST_SEASONS) -> pd.DataFrame:
    """Forecasts of the full model for every test race, with the grid and the result."""
    source = RankerPredictor(ALL_GROUPS, feature_columns(ALL_GROUPS))
    predictor = PlackettLucePredictor(ALL_GROUPS, FULL_COLUMNS, feature_source=source)
    parts = []
    for history, race, truth in iter_races(table, seasons):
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


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the data files of the website.")
    parser.add_argument("--site", type=Path, default=DEFAULT_SITE)
    parser.add_argument("--samples", type=int, default=500, help="warm-up and sampling draws of the skill fit")
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--skip-skill", action="store_true", help="do not refit the skill model")
    args = parser.parse_args(argv)

    table = load_race_table()
    client = JolpicaClient(data_dir())
    results = [race for season in sorted(table["season"].unique()) for race in client.races(int(season), "results")]
    names = directory(results)

    out = args.site / "data"
    _write(out / "index.json", {**names, "test_seasons": TEST_SEASONS, "circuit_winners": circuit_winners(results)})
    for season, races in race_payloads(predict_races(table)).items():
        _write(out / "races" / f"{season}.json", {"season": season, "races": races})
        print(f"season {season}: {len(races)} races", flush=True)
    if not args.skip_skill:
        _write(out / "pace.json", skill_payload(table, args.samples, args.chains))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
