"""Score the qualifying forecast and what practice adds to it, write docs/qualifying-results.md.

    python -m f1predictor.eval.run_qualifying

The forecast is made before qualifying, from the earlier races and (for one model) from
the practice sessions of the weekend, and scored on the qualifying order: the chance of
pole, of a place in the front three and of a place in the top 10. The ridge penalty and
the number of places with their own sharpness are chosen for each model on 2023 and 2024,
and both models are then scored on 2025 and 2026 and compared on the same races.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from f1predictor.data.build import load_race_table
from f1predictor.data.practice import add_practice_columns, load_practice
from f1predictor.eval.probabilities import EVENT_SIZE, PROBABILITY_COLUMNS, brier, evaluate_probabilities, log_loss
from f1predictor.eval.probabilities import uniform_probabilities
from f1predictor.eval.run_probabilities import markdown_table
from f1predictor.features import feature_columns
from f1predictor.models.probability import PlackettLucePredictor
from f1predictor.models.ranker import RankerPredictor

DEFAULT_OUT = Path(__file__).resolve().parents[3] / "docs" / "qualifying-results.md"
TUNE_SEASONS = [2023, 2024]
TEST_SEASONS = [2025, 2026]
GROUPS = ("current", "form", "track", "career", "pace", "practice")

# Known before qualifying: no grid, no qualifying time of the weekend.
HISTORY_COLUMNS = [
    "driver_quali_gap_5",
    "team_quali_gap_5",
    "driver_avg_finish_5",
    "team_avg_finish_5",
    "driver_dnf_rate_10",
    "team_dnf_rate_10",
    "championship_rank",
    "driver_circuit_avg_finish",
    "driver_vs_teammate_10",
]
PRACTICE_FEATURES = ["fp_gap_pct", "fp_team_gap_pct", "fp_gap_last"]
CONFIGS = [(ridge, stages) for ridge in (1.0, 10.0) for stages in (1, 12)]

# The settings of the forecast shown on the website: the model with practice and the
# ridge and sharpness the tuning on 2023 and 2024 picked (see docs/qualifying-results.md).
QUALIFYING_COLUMNS = HISTORY_COLUMNS + PRACTICE_FEATURES
PUBLISHED_RIDGE = 10.0
PUBLISHED_STAGES = 12

UNIFORM = "Everyone equally likely"
HISTORY = "Earlier races only"
PRACTICE = "Earlier races + practice"
EVENT_LABELS = {"win": "Pole", "podium": "Front three", "top10": "Top 10"}


def prepare_table(table: pd.DataFrame, practice: pd.DataFrame) -> pd.DataFrame:
    return add_practice_columns(table, practice)


def model(source: RankerPredictor, columns: list[str], ridge: float, stages: int) -> PlackettLucePredictor:
    return PlackettLucePredictor(
        GROUPS, columns, ridge=ridge, stages=stages, target="qualifying_position", refit="race", feature_source=source
    )


def make_source() -> RankerPredictor:
    return RankerPredictor(GROUPS, feature_columns(GROUPS))


def mean_log_loss(frame: pd.DataFrame) -> float:
    """Mean of the log loss of the three events."""
    return float(np.mean([log_loss(frame[PROBABILITY_COLUMNS[e]], frame[e]) for e in EVENT_SIZE]))


def race_losses(frame: pd.DataFrame) -> pd.Series:
    """Mean log loss of the three events for every race, indexed by (season, round)."""
    return frame.groupby(["season", "round"]).apply(mean_log_loss, include_groups=False)


def bootstrap_difference(first: pd.Series, second: pd.Series, draws: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of `first - second` over races and its 90% interval from resampling the races."""
    difference = (first - second).to_numpy()
    rng = np.random.default_rng(seed)
    means = rng.choice(difference, size=(draws, len(difference)), replace=True).mean(axis=1)
    return float(difference.mean()), float(np.percentile(means, 5)), float(np.percentile(means, 95))


def tune(table: pd.DataFrame, source: RankerPredictor, columns: list[str]) -> tuple[float, int]:
    """The (ridge, stages) with the lowest mean log loss on the tuning seasons."""
    best, best_loss = CONFIGS[0], np.inf
    for ridge, stages in CONFIGS:
        frame = evaluate_probabilities(table, model(source, columns, ridge, stages), TUNE_SEASONS, stage="qualifying")
        loss = mean_log_loss(frame)
        print(f"  ridge {ridge}, stages {stages}: {loss:.4f}", flush=True)
        if loss < best_loss:
            best, best_loss = (ridge, stages), loss
    return best


def run_all(table: pd.DataFrame) -> dict:
    source = make_source()
    chosen = {}
    for name, columns in ((HISTORY, HISTORY_COLUMNS), (PRACTICE, HISTORY_COLUMNS + PRACTICE_FEATURES)):
        print(f"tuning: {name}", flush=True)
        chosen[name] = tune(table, source, columns)

    results = {UNIFORM: evaluate_probabilities(table, uniform_probabilities, TEST_SEASONS, stage="qualifying")}
    for name, columns in ((HISTORY, HISTORY_COLUMNS), (PRACTICE, HISTORY_COLUMNS + PRACTICE_FEATURES)):
        ridge, stages = chosen[name]
        results[name] = evaluate_probabilities(
            table, model(source, columns, ridge, stages), TEST_SEASONS, stage="qualifying"
        )
    return {"results": results, "chosen": chosen}


def _score_table(results: dict[str, pd.DataFrame], score) -> str:
    header = ["Model"] + [EVENT_LABELS[e] for e in EVENT_SIZE]
    rows = [
        [name] + [f"{score(frame[PROBABILITY_COLUMNS[e]], frame[e]):.4f}" for e in EVENT_SIZE]
        for name, frame in results.items()
    ]
    return markdown_table(header, rows)


def format_report(run: dict, weekends_with_practice: int) -> str:
    results, chosen = run["results"], run["chosen"]
    reference = results[HISTORY]
    races = len(reference.drop_duplicates(["season", "round"]))
    difference, low, high = bootstrap_difference(race_losses(results[PRACTICE]), race_losses(results[HISTORY]))
    verdict = (
        "Practice lowered the log loss, and the interval does not include zero."
        if high < 0
        else "Practice raised the log loss, and the interval does not include zero."
        if low > 0
        else "The interval includes zero, so these races do not show that practice helps or hurts."
    )
    settings = [[name, f"{ridge:g}", str(stages)] for name, (ridge, stages) in chosen.items()]
    parts = [
        "# Qualifying forecast and practice",
        "",
        "Before qualifying, the model gives every driver a chance of pole, of a place in the front three and of a place "
        "in the top 10. It is a Plackett-Luce model fitted on the qualifying orders of the earlier races, refitted before "
        "every race. One version sees only the earlier races; the other also sees the practice sessions of the "
        f"weekend (OpenF1, available from 2023). Scored on {races} races of 2025 and 2026.",
        "",
        "The ridge penalty and the number of places with their own sharpness were chosen for each model on 2023 and 2024, "
        "before the test seasons:",
        "",
        markdown_table(["Model", "Ridge", "Sharpness places"], settings),
        "",
        "## Log loss (lower is better)",
        "",
        _score_table(results, log_loss),
        "",
        "## Brier score (lower is better)",
        "",
        _score_table(results, brier),
        "",
        "## Does practice help?",
        "",
        f"Mean log loss per race, practice minus earlier races only: {difference:+.4f} "
        f"(90% interval {low:+.4f} to {high:+.4f}, from resampling the {races} races). {verdict}",
        "",
        "## Limits",
        "",
        f"- Practice data exists for {weekends_with_practice} race weekends from 2023 on; earlier weekends have none and the "
        "practice features are missing there.",
        "- Practice laps depend on fuel, tyres and the programme of each team, and a driver's best lap is not corrected for them.",
        f"- {races} races is a short test, so small differences are noise; the interval above shows how much.",
        "- The forecast is made after the last practice session; nothing from qualifying itself is used.",
    ]
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the qualifying forecast.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    practice = load_practice()
    table = prepare_table(load_race_table(), practice)
    weekends = len(practice.drop_duplicates(["season", "round"])) if len(practice) else 0
    run = run_all(table)
    report = format_report(run, weekends)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
