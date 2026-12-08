"""How often the published forecasts were right, and what was on record when they were not.

    python -m f1predictor.eval.run_review

It reads the data files of the website, so the numbers are those of the forecasts shown
there, and writes docs/review-results.md.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CAUSES = ("retired", "penalty or grid drop", "nothing on record")


def _finished(races: list[dict]) -> list[dict]:
    return [race for race in races if not race.get("upcoming")]


def hit_rates(races: list[dict]) -> dict:
    """Winner, podium and top 10 hits per race: the forecast next to the starting grid."""
    done = _finished(races)
    totals = {name: {"forecast": 0, "grid": 0} for name in ("winner", "podium", "top10")}
    for race in done:
        drivers = race["drivers"]
        for name, key, size in (("winner", "p_win", 1), ("podium", "p_podium", 3), ("top10", "p_top10", 10)):
            picked = sorted(drivers, key=lambda d: -d[key])[:size]
            grid = sorted(drivers, key=lambda d: d["grid"] or len(drivers) + 1)[:size]
            totals[name]["forecast"] += sum(d["finish"] <= size for d in picked)
            totals[name]["grid"] += sum(d["finish"] <= size for d in grid)
    count = len(done)
    return {
        "races": count,
        **{name: {who: value / count if count else 0.0 for who, value in row.items()} for name, row in totals.items()},
    }


def _cause(driver: dict) -> str:
    if driver.get("out"):
        return "retired"
    dropped = driver.get("quali") is not None and driver["grid"] - driver["quali"] >= 3
    if driver.get("penalties") or driver["grid"] == 0 or dropped:
        return "penalty or grid drop"
    return "nothing on record"


def big_misses(races: list[dict], places: int = 5) -> dict:
    """Drivers who finished at least `places` away from where the forecast ranked them."""
    sides = {side: {"cases": 0, **{cause: 0 for cause in CAUSES}} for side in ("worse", "better")}
    cases = 0
    for race in _finished(races):
        ranked = sorted(race["drivers"], key=lambda d: (d["expected_finish"], -d["p_win"]))
        for position, driver in enumerate(ranked, start=1):
            cases += 1
            if abs(driver["finish"] - position) < places:
                continue
            side = sides["worse" if driver["finish"] > position else "better"]
            side["cases"] += 1
            side[_cause(driver)] += 1
    return {"cases": cases, "misses": sides["worse"]["cases"] + sides["better"]["cases"], **sides}


def _report(by_season: dict[int, list[dict]]) -> str:
    races = [race for season in sorted(by_season) for race in by_season[season]]
    overall = hit_rates(races)
    seasons = sorted(by_season)
    lines = [
        "# How often the forecasts were right",
        "",
        f"The forecasts shown on the website, {overall['races']} races from {seasons[0]} to {seasons[-1]}. Each was made "
        "from earlier races and that weekend's qualifying only. The grid column is the simplest guess there is: "
        "everyone finishes where they start. Written by `python -m f1predictor.eval.run_review`.",
        "",
        "## Hits per season",
        "",
        "| Season | Races | Winner: forecast | Winner: grid | Podium (of 3): forecast | Podium: grid | "
        "Top 10: forecast | Top 10: grid |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, group in [*((str(s), by_season[s]) for s in seasons), ("All", races)]:
        r = hit_rates(group)
        lines.append(
            f"| {label} | {r['races']} | {r['winner']['forecast']:.0%} | {r['winner']['grid']:.0%} | "
            f"{r['podium']['forecast']:.2f} | {r['podium']['grid']:.2f} | "
            f"{r['top10']['forecast']:.2f} | {r['top10']['grid']:.2f} |"
        )

    recent = [race for season in seasons if season >= 2023 for race in by_season[season]]
    misses = big_misses(recent)
    lines += [
        "",
        "## What was on record for the big misses (2023 on)",
        "",
        f"A big miss is a driver finishing at least 5 places away from where the forecast ranked them: "
        f"{misses['misses']} of {misses['cases']} cases ({misses['misses'] / misses['cases']:.0%}). "
        "Penalties are recorded from 2023, which is why only those seasons are counted. A record of something "
        "happening is not proof that it caused the miss.",
        "",
        "| | Cases | Retired | Penalty or grid drop | Nothing on record |",
        "|---|---|---|---|---|",
    ]
    for side, label in (("worse", "Finished lower than expected"), ("better", "Finished higher than expected")):
        row = misses[side]
        share = " | ".join(f"{row[cause] / row['cases']:.0%}" if row["cases"] else "-" for cause in CAUSES)
        lines.append(f"| {label} | {row['cases']} | {share} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    folder = ROOT / "site" / "data" / "races"
    by_season = {}
    for path in sorted(folder.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        by_season[payload["season"]] = payload["races"]
    out = ROOT / "docs" / "review-results.md"
    out.write_text(_report(by_season), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
