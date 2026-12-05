"""Evaluate the baseline predictors and write docs/baseline-results.md.

    python -m f1predictor.eval.run_baselines
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from f1predictor.config import FIRST_TEST_SEASON
from f1predictor.data.build import load_race_table
from f1predictor.eval.baselines import championship_order, grid_order, previous_race_order
from f1predictor.eval.runner import METRIC_COLUMNS, evaluate, summarize

BASELINES = {
    "grid_order": grid_order,
    "championship_order": championship_order,
    "previous_race_order": previous_race_order,
}

DESCRIPTIONS = {
    "grid_order": "everyone finishes where they started",
    "championship_order": "drivers finish in championship-standing order before the race "
    "(previous season's totals at the first race of a season)",
    "previous_race_order": "everyone finishes where they finished in their last race",
}

HEADERS = {
    "spearman": "Spearman",
    "kendall": "Kendall",
    "mae": "MAE",
    "ndcg10": "NDCG@10",
    "winner_hit": "Winner hit",
    "podium_overlap": "Podium overlap",
    "races": "Races",
}

DEFAULT_OUT = Path(__file__).resolve().parents[3] / "docs" / "baseline-results.md"


def _cell(column: str, value) -> str:
    return str(int(value)) if column == "races" else f"{value:.3f}"


def markdown_table(first_header: str, rows: dict) -> str:
    """One Markdown row per entry of `rows` (label -> mapping with every metric and `races`)."""
    columns = METRIC_COLUMNS + ["races"]
    lines = [
        "| " + " | ".join([first_header] + [HEADERS[c] for c in columns]) + " |",
        "|" + "---|" * (len(columns) + 1),
    ]
    for label, values in rows.items():
        lines.append("| " + " | ".join([str(label)] + [_cell(c, values[c]) for c in columns]) + " |")
    return "\n".join(lines)


def format_markdown(summaries: dict[str, pd.DataFrame]) -> str:
    """Render the per-baseline summaries as a Markdown report."""
    any_summary = next(iter(summaries.values()))
    seasons = [s for s in any_summary.index if s != "all"]
    races = int(any_summary.loc["all", "races"])

    parts = [
        "# Baseline results",
        "",
        f"Simple predictors with no learning, scored on {races} races "
        f"({min(seasons)}-{max(seasons)}). Each sees only what is known before the race "
        "(history of earlier races plus the grid) and ranks the drivers. "
        "Any model has to beat these.",
        "",
        "- **Spearman / Kendall:** rank correlation with the real finishing order (1 is perfect).",
        "- **MAE:** mean absolute error in finishing positions (0 is perfect).",
        "- **NDCG@10:** agreement on the top ten, rewarding the front of the order most (1 is perfect).",
        "- **Winner hit:** share of races where the predicted winner won.",
        "- **Podium overlap:** how many of the real top three were in the predicted top three (0 to 3).",
        "",
        "## Comparison over all test races",
        "",
        markdown_table("Baseline", {name: s.loc["all"] for name, s in summaries.items()}),
    ]
    for name, summary in summaries.items():
        parts += [
            "",
            f"## {name}",
            "",
            f"Prediction: {DESCRIPTIONS.get(name, name)}.",
            "",
            markdown_table("Season", {label: row for label, row in summary.iterrows()}),
        ]
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the baseline predictors.")
    parser.add_argument("--first-test", type=int, default=FIRST_TEST_SEASON)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    table = load_race_table()
    test_seasons = list(range(args.first_test, int(table["season"].max()) + 1))

    summaries = {
        name: summarize(evaluate(table, predictor, test_seasons))
        for name, predictor in BASELINES.items()
    }
    report = format_markdown(summaries)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
