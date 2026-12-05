"""Fit the driver and car skill model and write docs/skill-results.md.

    python -m f1predictor.eval.run_skill
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from f1predictor.data.build import load_race_table
from f1predictor.models.skill import (
    Fit,
    SkillData,
    car_pace,
    driver_advantage,
    fit,
    prepare,
)

DEFAULT_OUT = Path(__file__).resolve().parents[3] / "docs" / "skill-results.md"

MIN_QUALIFYINGS_FOR_CAREER = 40
CAREER_ROWS = 10


def spread_by_season(samples: dict[str, np.ndarray], data: SkillData) -> pd.DataFrame:
    """How far apart the cars are and how far apart the drivers are, per season.

    Each is the standard deviation, over the teams or drivers present that season,
    of the car level or the driver skill, averaged over the posterior. In percent of a lap.
    """
    car, skill = samples["car"], samples["skill"]
    team_seen = np.zeros(car.shape[1:], dtype=bool)
    team_seen[data.weekend_team, data.weekend_season] = True
    driver_seen = np.zeros(skill.shape[1:], dtype=bool)
    driver_seen[data.driver, data.season] = True

    rows = []
    for s, season in enumerate(data.seasons):
        rows.append(
            {
                "season": season,
                "car_spread": car[:, team_seen[:, s], s].std(axis=1).mean(),
                "driver_spread": skill[:, driver_seen[:, s], s].std(axis=1).mean(),
            }
        )
    return pd.DataFrame(rows)


def career_advantage(advantage: pd.DataFrame, data: SkillData) -> pd.DataFrame:
    """Each driver's advantage averaged over his seasons, weighted by his number of qualifyings."""
    counts = pd.DataFrame({"driver": [data.drivers[d] for d in data.driver], "season": [data.seasons[s] for s in data.season]})
    counts = counts.groupby(["driver", "season"]).size().rename("qualifyings").reset_index()
    joined = advantage.merge(counts, on=["driver", "season"])
    joined["weighted"] = joined["advantage_pct"] * joined["qualifyings"]
    grouped = joined.groupby("driver")
    result = pd.DataFrame(
        {
            "seasons": grouped["season"].nunique(),
            "qualifyings": grouped["qualifyings"].sum(),
            "advantage_pct": grouped["weighted"].sum() / grouped["qualifyings"].sum(),
        }
    )
    return result.reset_index()


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def format_report(data: SkillData, result: Fit, settings: str = "") -> str:
    """Render the fit checks, the car and driver tables and what they say."""
    samples = result.samples
    pace = car_pace(samples, data)
    advantage = driver_advantage(samples, data)
    spread = spread_by_season(samples, data)
    career = career_advantage(advantage, data)
    latest = max(data.seasons)

    matrix = pace.pivot(index="team", columns="season", values="gap_pct")
    matrix = matrix.loc[matrix[latest].fillna(99).sort_values().index]
    matrix_rows = [
        [team] + ["" if pd.isna(row[s]) else f"{row[s]:.2f}" for s in data.seasons] for team, row in matrix.iterrows()
    ]

    def interval_rows(frame, name, value):
        return [
            [str(i + 1), r[name], f"{r[value]:+.2f}", f"{r['low']:+.2f} to {r['high']:+.2f}"]
            for i, (_, r) in enumerate(frame.iterrows())
        ]

    cars_now = pace[pace["season"] == latest]
    cars_now_rows = [
        [str(i + 1), r["team"], f"{r['gap_pct']:.2f}", f"{r['low']:.2f} to {r['high']:.2f}"]
        for i, (_, r) in enumerate(cars_now.iterrows())
    ]
    drivers_now = advantage[advantage["season"] == latest]
    drivers_prev = advantage[advantage["season"] == latest - 1]

    experienced = career[career["qualifyings"] >= MIN_QUALIFYINGS_FOR_CAREER].sort_values("advantage_pct", ascending=False)
    career_rows = lambda frame: [  # noqa: E731
        [r["driver"], str(int(r["seasons"])), str(int(r["qualifyings"])), f"{r['advantage_pct']:+.2f}"]
        for _, r in frame.iterrows()
    ]

    spread["ratio"] = spread["car_spread"] / spread["driver_spread"]
    narrowest = spread.loc[spread["ratio"].idxmin()]
    widest = spread.loc[spread["ratio"].idxmax()]
    parts = [
        "# Driver and car skill",
        "",
        "A hierarchical Bayesian model of the qualifying lap time. For every driver and race it takes the gap to the "
        "pole sitter in percent of the pole lap time and splits it into a car part and a driver part. Two drivers in "
        "the same car share the car part, so the difference between them tells the drivers apart, and drivers who "
        "change team link the cars together. The model and its assumptions are described in "
        "`src/f1predictor/models/skill.py`.",
        "",
        "All numbers are in percent of a lap (1% is about 0.9 seconds on a 90-second lap). Intervals are 90% credible "
        "intervals of the posterior. The data is the best of the Q1, Q2 and Q3 times of "
        f"{len(data.gap)} qualifying results from {data.seasons[0]} to {data.seasons[-1]}.",
        "",
        "## Fit checks",
        "",
        f"{settings}Divergent transitions: {result.divergences}. Largest R-hat of the hyperparameters: "
        f"{result.max_r_hat:.3f} (close to 1 is good). Smallest effective sample size: {result.min_n_eff:.0f}.",
        "",
        "## Car or driver?",
        "",
        "Spread of the cars and spread of the drivers in each season: the standard deviation, over the teams or "
        "drivers of that season, of the car level or the driver skill.",
        "",
        _table(
            ["Season", "Car spread (%)", "Driver spread (%)", "Cars / drivers"],
            [
                [str(int(r.season)), f"{r.car_spread:.2f}", f"{r.driver_spread:.2f}", f"{r.ratio:.1f}"]
                for r in spread.itertuples()
            ],
        ),
        "",
        f"The cars differ most compared with the drivers in {int(widest['season'])} ({widest['ratio']:.1f} times) and "
        f"least in {int(narrowest['season'])} ({narrowest['ratio']:.1f} times). "
        + (
            "The cars differ more than the drivers in every season, but how much more depends on how close "
            "the regulations have squeezed the field. "
            if narrowest["ratio"] > 1
            else "In some seasons the drivers differ more than the cars. "
        )
        + "A season right after a regulation change, like the latest one, starts with a wide spread of cars.",
        "",
        "## Car pace by season",
        "",
        "Gap of each team's car to the season's quickest car (0.00 is the quickest). Teams that were renamed are "
        "kept as one lineage: alpine includes Lotus and Renault, aston_martin includes Force India and Racing Point, "
        "rb includes Toro Rosso and AlphaTauri, sauber includes Alfa Romeo and Audi.",
        "",
        _table(["Team"] + [str(s) for s in data.seasons], matrix_rows),
        "",
        f"## Car ranking in {latest}",
        "",
        _table(["#", "Team", "Gap (%)", "90% interval"], cars_now_rows),
        "",
        f"## Driver advantage in {latest}",
        "",
        "Advantage over the average driver of the season in the same car, in percent of a lap (positive is quicker).",
        "",
        _table(["#", "Driver", "Advantage (%)", "90% interval"], interval_rows(drivers_now, "driver", "advantage_pct")),
        "",
        f"## Driver advantage in {latest - 1}",
        "",
        _table(["#", "Driver", "Advantage (%)", "90% interval"], interval_rows(drivers_prev, "driver", "advantage_pct")),
        "",
        f"## Over a career ({data.seasons[0]}-{latest})",
        "",
        f"Drivers with at least {MIN_QUALIFYINGS_FOR_CAREER} qualifying results. The average of the season values, "
        "weighted by the number of qualifyings.",
        "",
        "Quickest:",
        "",
        _table(["Driver", "Seasons", "Qualifyings", "Advantage (%)"], career_rows(experienced.head(CAREER_ROWS))),
        "",
        "Slowest:",
        "",
        _table(["Driver", "Seasons", "Qualifyings", "Advantage (%)"], career_rows(experienced.tail(CAREER_ROWS).iloc[::-1])),
        "",
        "## Limits",
        "",
        "- A driver knocked out in Q1 has his best time from Q1, set in slower track conditions than Q3, so his gap "
        "is a little overstated.",
        "- Qualifying pace is not race pace. A driver who is quick over one lap and poor at looking after tyres "
        "looks better here than in the race.",
        "- Drivers who always sat next to the same teammate are separated from the car only through that teammate. "
        "Their intervals are wide and their rank should not be over-read.",
        "- The model says who is quick, not why.",
    ]
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit the driver and car skill model.")
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    data = prepare(load_race_table())
    result = fit(data, num_warmup=args.warmup, num_samples=args.samples, num_chains=args.chains)
    settings = f"NUTS, {args.chains} chains of {args.warmup} warm-up and {args.samples} sampling draws. "
    report = format_report(data, result, settings)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
