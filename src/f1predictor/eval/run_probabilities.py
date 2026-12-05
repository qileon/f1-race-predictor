"""Score the race probabilities and write docs/probability-results.md.

    python -m f1predictor.eval.run_probabilities
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from f1predictor.data.build import load_race_table
from f1predictor.eval.probabilities import (
    EVENT_SIZE,
    PROBABILITY_COLUMNS,
    brier,
    evaluate_probabilities,
    grid_rate_probabilities,
    log_loss,
    reliability,
    uniform_probabilities,
)
from f1predictor.features import feature_columns
from f1predictor.models.probability import FULL_COLUMNS, PlackettLucePredictor
from f1predictor.models.ranker import RankerPredictor

DEFAULT_OUT = Path(__file__).resolve().parents[3] / "docs" / "probability-results.md"
TEST_SEASONS = list(range(2018, 2027))
ALL_GROUPS = ("current", "form", "track", "career", "pace")

EVENT_LABELS = {"win": "Win", "podium": "Podium", "top10": "Top 10"}
GRID_COLUMNS = ["log_grid", "grid_position"]
PACE_COLUMNS = GRID_COLUMNS + ["quali_gap_pct", "team_quali_gap_pct", "driver_quali_gap_5", "team_quali_gap_5"]
EDGES = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]

UNIFORM = "Everyone equally likely"
GRID_RATES = "Grid slot rates"
MODEL_GRID = "Plackett-Luce, grid only"
MODEL_PACE = "Plackett-Luce, + qualifying pace"
MODEL_FULL = "Plackett-Luce, all features"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def run_all(table: pd.DataFrame, seasons=TEST_SEASONS) -> dict[str, pd.DataFrame]:
    """Forecasts and outcomes of every model over the test seasons."""
    source = RankerPredictor(ALL_GROUPS, feature_columns(ALL_GROUPS))

    def model(columns):
        return PlackettLucePredictor(ALL_GROUPS, columns, feature_source=source)

    predictors = {
        UNIFORM: uniform_probabilities,
        GRID_RATES: grid_rate_probabilities,
        MODEL_GRID: model(GRID_COLUMNS),
        MODEL_PACE: model(PACE_COLUMNS),
        MODEL_FULL: model(FULL_COLUMNS),
    }
    return {name: evaluate_probabilities(table, predictor, seasons) for name, predictor in predictors.items()}


def _score_table(results: dict[str, pd.DataFrame], score) -> str:
    header = ["Model"] + [EVENT_LABELS[name] for name in EVENT_SIZE]
    rows = []
    for name, frame in results.items():
        rows.append([name] + [f"{score(frame[PROBABILITY_COLUMNS[e]], frame[e]):.4f}" for e in EVENT_SIZE])
    return markdown_table(header, rows)


def _winner_chance(frame: pd.DataFrame) -> float:
    return float(frame.loc[frame["win"], "p_win"].mean())


def _reliability_table(frame: pd.DataFrame, event: str) -> str:
    table = reliability(frame[PROBABILITY_COLUMNS[event]], frame[event], EDGES)
    rows = [
        [
            f"{r.low:.0%} to {r.high:.0%}",
            str(r.count),
            "" if pd.isna(r.mean_forecast) else f"{r.mean_forecast:.1%}",
            "" if pd.isna(r.observed) else f"{r.observed:.1%}",
        ]
        for r in table.itertuples()
    ]
    return markdown_table(["Forecast", "Cases", "Mean forecast", "Happened"], rows)


def _by_season(results: dict[str, pd.DataFrame], names: list[str], event: str) -> str:
    seasons = sorted(next(iter(results.values()))["season"].unique())
    rows = []
    for season in seasons:
        row = [str(season)]
        for name in names:
            frame = results[name]
            frame = frame[frame["season"] == season]
            row.append(f"{log_loss(frame[PROBABILITY_COLUMNS[event]], frame[event]):.4f}")
        rows.append(row)
    return markdown_table(["Season"] + names, rows)


def format_report(results: dict[str, pd.DataFrame], best: str, settings: str = "") -> str:
    """Render the scores, the reliability tables and the per-season comparison."""
    reference = next(iter(results.values()))
    races = len(reference.drop_duplicates(["season", "round"]))
    seasons = f"{reference['season'].min()}-{reference['season'].max()}"
    winner_rows = [[name, f"{_winner_chance(frame):.1%}"] for name, frame in results.items()]
    names = list(results)
    compared = [n for n in names if n in (GRID_RATES, best)]

    parts = [
        "# Race probabilities",
        "",
        "For every driver and race the model gives the chance to win, to finish on the podium and to finish in the "
        "top 10. They come from simulating the race many times from a Plackett-Luce model fitted on the earlier "
        "races only (see `src/f1predictor/models/probability.py` and [stage-4-plan.md](stage-4-plan.md)). Every "
        f"forecast is scored as a yes/no question on {races} races from {seasons}.",
        "",
        f"{settings}Lower is better in the first two tables. Forecasts are clipped to between 0.1% and 99.9% for the "
        "log loss, for every model alike. The ridge penalty and the number of places with their own sharpness were "
        "chosen on the 2016 and 2017 seasons, before the test seasons.",
        "",
        "## Log loss",
        "",
        _score_table(results, log_loss),
        "",
        "## Brier score",
        "",
        _score_table(results, brier),
        "",
        "## Chance given to the driver who then won",
        "",
        "The average win probability the model gave to the actual winner. Higher is better; a field of 20 equally "
        "likely drivers would give 5%.",
        "",
        markdown_table(["Model", "Average chance"], winner_rows),
        "",
        f"## Reliability of {best}",
        "",
        "When the model says a driver has a chance in the given range, how often did it happen? A well-calibrated "
        "model has the last two columns close to each other.",
        "",
    ]
    for event in EVENT_SIZE:
        parts += [f"### {EVENT_LABELS[event]}", "", _reliability_table(results[best], event), ""]
    parts += [
        "## Win log loss by season",
        "",
        _by_season(results, compared, "win"),
        "",
        "## Limits",
        "",
        "- The model is about the finishing order of the drivers who started. It has no separate model of retirements; "
        "the lower sharpness it learns for the back of the order is how it accounts for them.",
        "- Expected points use the current scoring system for every season, without the fastest-lap point or sprints.",
        "- Strengths are linear in the features and the noise has the same size for every driver and race.",
    ]
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the race probabilities.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    results = run_all(load_race_table())
    report = format_report(results, best=MODEL_FULL)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
