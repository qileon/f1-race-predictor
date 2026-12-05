"""Compare the ranking model on growing feature sets with the grid baseline.

    python -m f1predictor.eval.run_models
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from f1predictor.config import FIRST_TEST_SEASON
from f1predictor.data.build import load_race_table
from f1predictor.eval.baselines import grid_order
from f1predictor.eval.run_baselines import markdown_table
from f1predictor.eval.runner import evaluate, summarize, to_positions
from f1predictor.models.per_driver import PerDriverPredictor
from f1predictor.models.ranker import RankerPredictor

REFERENCE = "grid_order"

# name -> (feature groups, columns); columns None means every column of the groups
MODELS = {
    "grid_only": (("current",), ["grid_position"]),
    "+current": (("current",), None),
    "+form": (("current", "form"), None),
    "+track": (("current", "form", "track"), None),
    "+career": (("current", "form", "track", "career"), None),
    "+pace": (("current", "form", "track", "career", "pace"), None),
}

# the per-driver experiment keeps its shared model from before the pace features
PER_DRIVER_BASE = "+career"

DEFAULT_OUT = Path(__file__).resolve().parents[3] / "docs" / "model-results.md"

INTRO = (
    "A LightGBM ranking model (lambdarank) on growing sets of pre-race features, against the "
    "grid baseline, on the same {races} test races ({first}-{last}). Each model is refit at the "
    "start of every season on all earlier races and predicts a season it has never seen. "
    "Settings are fixed in advance; none were tuned on the test seasons (the one change from "
    "LightGBM's defaults, a linear label gain, was chosen on 2018-2021 only). "
    "The metrics are explained in [baseline-results.md](baseline-results.md)."
)

FEATURE_SETS = (
    "- `grid_only`: grid position only, a sanity check that the model alone adds nothing on top of the grid.\n"
    "- `+current`: grid, qualifying position, field size, grid position against the teammate.\n"
    "- `+form`: adds recent form of the driver and of the team, DNF rates, championship standing.\n"
    "- `+track`: adds the driver's and the team's history at this circuit.\n"
    "- `+career`: adds age, experience, recent trend and performance against the teammate.\n"
    "- `+pace`: adds the qualifying lap time gap to pole, in percent, for the driver and the team, "
    "this race and recently."
)


def compare_with_reference(summaries: dict[str, pd.DataFrame], reference: str = REFERENCE) -> dict[str, dict]:
    """For each non-reference model: overall differences and the seasons it did worse than the reference."""
    ref = summaries[reference]
    seasons = [s for s in ref.index if s != "all"]
    result = {}
    for name, summary in summaries.items():
        if name == reference:
            continue
        result[name] = {
            "spearman": summary.loc["all", "spearman"],
            "spearman_ref": ref.loc["all", "spearman"],
            "spearman_diff": summary.loc["all", "spearman"] - ref.loc["all", "spearman"],
            "mae": summary.loc["all", "mae"],
            "mae_ref": ref.loc["all", "mae"],
            "mae_diff": summary.loc["all", "mae"] - ref.loc["all", "mae"],
            "winner_hit": summary.loc["all", "winner_hit"],
            "winner_hit_ref": ref.loc["all", "winner_hit"],
            "podium": summary.loc["all", "podium_overlap"],
            "podium_ref": ref.loc["all", "podium_overlap"],
            "ndcg": summary.loc["all", "ndcg10"],
            "ndcg_ref": ref.loc["all", "ndcg10"],
            "spearman_worse_in": [s for s in seasons if summary.loc[s, "spearman"] < ref.loc[s, "spearman"]],
            "mae_worse_in": [s for s in seasons if summary.loc[s, "mae"] > ref.loc[s, "mae"]],
            "seasons": len(seasons),
        }
    return result


def feature_importance(predictor: RankerPredictor) -> pd.Series:
    """Share of the total split gain per feature, in percent, largest first."""
    booster = predictor.model.booster_
    gain = pd.Series(booster.feature_importance(importance_type="gain"), index=booster.feature_name())
    return (100 * gain / gain.sum()).sort_values(ascending=False, kind="stable")


def _list(seasons: list) -> str:
    return ", ".join(str(s) for s in seasons) if seasons else "none"


def _season_matrix(summaries: dict[str, pd.DataFrame], metric: str, digits: int) -> str:
    names = list(summaries)
    index = next(iter(summaries.values())).index
    lines = [
        "| Season | " + " | ".join(names) + " |",
        "|" + "---|" * (len(names) + 1),
    ]
    for season in index:
        cells = [f"{summaries[name].loc[season, metric]:.{digits}f}" for name in names]
        lines.append(f"| {season} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def driver_comparison(records: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Per driver, the position error of his own model against the shared model's.

    `records` has one row per driver and race predicted with his own model:
    season, round, driver_id, shared_position, own_position. The result lists the
    drivers whose own model helped most first.
    """
    truth = table[["season", "round", "driver_id", "finish_position"]]
    joined = records.merge(truth, on=["season", "round", "driver_id"], how="left")
    joined["shared_error"] = (joined["shared_position"] - joined["finish_position"]).abs()
    joined["own_error"] = (joined["own_position"] - joined["finish_position"]).abs()
    grouped = joined.groupby("driver_id")
    result = pd.DataFrame(
        {
            "races": grouped.size(),
            "mae_shared": grouped["shared_error"].mean(),
            "mae_own": grouped["own_error"].mean(),
        }
    )
    result["difference"] = result["mae_own"] - result["mae_shared"]
    return result.sort_values("difference", kind="stable").reset_index()


def _per_driver_section(summaries: dict[str, pd.DataFrame], shared_name: str, drivers: pd.DataFrame) -> list[str]:
    own, shared = summaries["per_driver"].loc["all"], summaries[shared_name].loc["all"]
    improved = own["spearman"] > shared["spearman"] and own["mae"] < shared["mae"]
    verdict = (
        f"A separate model per driver {'improved on' if improved else 'did not improve on'} "
        f"the shared model with the same features ({shared_name}): "
        f"Spearman {own['spearman']:.3f} vs {shared['spearman']:.3f}, MAE {own['mae']:.2f} vs {shared['mae']:.2f}, "
        f"winner hit {own['winner_hit']:.3f} vs {shared['winner_hit']:.3f}."
    )
    better = int((drivers["difference"] < 0).sum())
    rows = ["| Driver | Races | MAE shared | MAE own | Difference |", "|---|---|---|---|---|"]
    rows += [
        f"| {r.driver_id} | {int(r.races)} | {r.mae_shared:.2f} | {r.mae_own:.2f} | {r.difference:+.2f} |"
        for r in drivers.itertuples()
    ]
    return [
        "## Per-driver models (experiment)",
        "",
        "Every driver with at least 30 earlier starts at the start of a season gets his own ridge regression, "
        "trained only on his own earlier races, predicting his finishing position from the same features. "
        "Everyone else gets the shared model's position. Own and shared predictions are not on exactly the "
        "same scale (own ones are continuous, shared ones are whole ranks), which is a limitation of the experiment.",
        "",
        verdict,
        "",
        f"Among the {len(drivers)} drivers who had their own model, it was better for {better} of {len(drivers)} drivers "
        "(lower mean position error than the shared model on the same races), listed best first:",
        "",
        *rows,
        "",
    ]


def format_report(
    summaries: dict[str, pd.DataFrame],
    importance: pd.Series,
    importance_model: str | None = None,
    drivers: pd.DataFrame | None = None,
    per_driver_base: str | None = None,
) -> str:
    """Render the comparison, the plain-language reading and the feature importance.

    `importance_model` names the model the importance belongs to (the last one by
    default). `drivers`, from driver_comparison, adds the per-driver section, which
    compares the "per_driver" entry of `summaries` with `per_driver_base` (by
    default `importance_model`).
    """
    any_summary = next(iter(summaries.values()))
    seasons = [s for s in any_summary.index if s != "all"]
    comparison = compare_with_reference(summaries)

    statements = [
        f"- **{name}:** Spearman {c['spearman']:.3f} vs {c['spearman_ref']:.3f} ({c['spearman_diff']:+.3f}), "
        f"MAE {c['mae']:.2f} vs {c['mae_ref']:.2f} ({c['mae_diff']:+.2f}). "
        f"Spearman worse in {_list(c['spearman_worse_in'])}; MAE worse in {_list(c['mae_worse_in'])}. "
        f"Top of the order: winner hit {c['winner_hit']:.3f} vs {c['winner_hit_ref']:.3f}, "
        f"podium overlap {c['podium']:.2f} vs {c['podium_ref']:.2f}, "
        f"NDCG@10 {c['ndcg']:.3f} vs {c['ndcg_ref']:.3f}."
        for name, c in comparison.items()
    ]
    winners = [n for n, c in comparison.items() if c["spearman_diff"] > 0 and c["mae_diff"] < 0]
    if winners:
        verdict = f"Models that beat {REFERENCE} on both Spearman and MAE overall: {', '.join(winners)}."
    else:
        verdict = f"No model beat {REFERENCE} on both Spearman and MAE overall."
    worse_top = [
        n
        for n, c in comparison.items()
        if c["winner_hit"] < c["winner_hit_ref"] and c["podium"] < c["podium_ref"]
    ]
    if worse_top:
        verdict += (
            f" Both the winner hit rate and the podium overlap are lower than {REFERENCE} for: "
            f"{', '.join(worse_top)}. A better overall order does not mean a better prediction of the front."
        )

    last = importance_model or list(summaries)[-1]
    base = per_driver_base or last
    per_driver_section = [] if drivers is None else _per_driver_section(summaries, base, drivers)
    importance_rows = ["| Feature | Share of gain (%) |", "|---|---|"]
    importance_rows += [f"| {feature} | {share:.1f} |" for feature, share in importance.items()]

    parts = [
        "# Model results",
        "",
        INTRO.format(races=int(any_summary.loc["all", "races"]), first=min(seasons), last=max(seasons)),
        "",
        FEATURE_SETS,
        "",
        "## Comparison over all test races",
        "",
        markdown_table("Predictor", {name: s.loc["all"] for name, s in summaries.items()}),
        "",
        f"## Against {REFERENCE}",
        "",
        verdict,
        "",
        *statements,
        "",
        "## Spearman by season",
        "",
        _season_matrix(summaries, "spearman", 3),
        "",
        "## Mean position error by season",
        "",
        _season_matrix(summaries, "mae", 2),
        "",
        *per_driver_section,
        f"## Feature importance of the last model ({last})",
        "",
        "Share of the total gain of the splits that used each feature, in the model fit at the start of "
        "the last test season. It shows what the model leaned on, not what causes a result.",
        "",
        *importance_rows,
    ]
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare ranking models with the grid baseline.")
    parser.add_argument("--first-test", type=int, default=FIRST_TEST_SEASON)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    table = load_race_table()
    test_seasons = list(range(args.first_test, int(table["season"].max()) + 1))

    summaries = {REFERENCE: summarize(evaluate(table, grid_order, test_seasons))}
    predictor = None
    for name, (groups, columns) in MODELS.items():
        started = time.time()
        predictor = RankerPredictor(groups, columns)
        summaries[name] = summarize(evaluate(table, predictor, test_seasons))
        print(f"{name}: {time.time() - started:.0f}s", file=sys.stderr)
    last_name = list(MODELS)[-1]
    importance = feature_importance(predictor)

    started = time.time()
    per_driver = PerDriverPredictor(RankerPredictor(MODELS[PER_DRIVER_BASE][0], MODELS[PER_DRIVER_BASE][1]))
    records = []

    def recording(history, race):
        scores = per_driver(history, race)
        if per_driver.own_drivers:
            used = race["driver_id"].isin(per_driver.own_drivers)
            records.append(
                pd.DataFrame(
                    {
                        "season": race["season"],
                        "round": race["round"],
                        "driver_id": race["driver_id"],
                        "shared_position": to_positions(per_driver.shared(history, race), race),
                        "own_position": to_positions(scores, race),
                    }
                )[used]
            )
        return scores

    summaries["per_driver"] = summarize(evaluate(table, recording, test_seasons))
    print(f"per_driver: {time.time() - started:.0f}s", file=sys.stderr)
    drivers = driver_comparison(pd.concat(records), table)

    report = format_report(summaries, importance, last_name, drivers, PER_DRIVER_BASE)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
