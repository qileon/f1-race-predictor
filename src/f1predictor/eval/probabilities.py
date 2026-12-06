"""Scoring of race probabilities: log loss, Brier score and reliability.

A probability predictor takes `(history, race)` and returns a DataFrame aligned to
the race with the columns `p_win`, `p_podium` and `p_top10`. Three events are
scored, each as a yes/no question per driver and race: wins, finishes on the
podium, finishes in the top 10.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from f1predictor.eval.splits import iter_races

# event name -> (how many drivers it is true for in a full race, rule on the finishing position)
EVENTS: dict[str, Callable[[pd.Series], pd.Series]] = {
    "win": lambda finish: finish == 1,
    "podium": lambda finish: finish <= 3,
    "top10": lambda finish: finish <= 10,
}
EVENT_SIZE = {"win": 1, "podium": 3, "top10": 10}
PROBABILITY_COLUMNS = {"win": "p_win", "podium": "p_podium", "top10": "p_top10"}

# A forecast of exactly 0 or 1 that turns out wrong would score an infinite loss.
# Every forecast is clipped to this range before the log loss, for every model alike.
LOG_LOSS_CLIP = 1e-3

ProbabilityPredictor = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]


def log_loss(p, y, clip: float = LOG_LOSS_CLIP) -> float:
    """Mean negative log-likelihood of the outcomes `y` (0/1) under the forecasts `p`."""
    p = np.clip(np.asarray(p, dtype=float), clip, 1 - clip)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p, y) -> float:
    """Mean squared difference between the forecasts and the outcomes (0 is perfect)."""
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def reliability(p, y, edges: Sequence[float]) -> pd.DataFrame:
    """Per forecast bin: how many forecasts, their mean, and how often the event happened.

    Bins are `[edges[i], edges[i+1])`, the last one including its upper edge. An
    empty bin has NaN means. A well-calibrated forecast has `observed` close to
    `mean_forecast` in every bin.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    bin_of = np.digitize(p, np.asarray(edges[1:-1]))
    rows = []
    for index in range(len(edges) - 1):
        mask = bin_of == index
        rows.append(
            {
                "low": edges[index],
                "high": edges[index + 1],
                "count": int(mask.sum()),
                "mean_forecast": p[mask].mean() if mask.any() else np.nan,
                "observed": y[mask].mean() if mask.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _scaled(raw: pd.Series, total: float) -> pd.Series:
    """Scale to add up to `total`, as the chances of a field must."""
    return raw * (total / raw.sum())


def _frame(race: pd.DataFrame, columns: dict[str, pd.Series]) -> pd.DataFrame:
    return pd.DataFrame(columns, index=race.index)


def uniform_probabilities(history: pd.DataFrame | None, race: pd.DataFrame) -> pd.DataFrame:
    """Every driver equally likely for every event."""
    n = len(race)
    return _frame(
        race,
        {
            PROBABILITY_COLUMNS[name]: pd.Series(min(size, n) / n, index=race.index)
            for name, size in EVENT_SIZE.items()
        },
    )


def grid_rate_probabilities(
    history: pd.DataFrame, race: pd.DataFrame, prior_weight: float = 5.0, max_grid: int = 20
) -> pd.DataFrame:
    """How often each grid slot won, made the podium and made the top 10 in earlier races.

    Rates are pulled towards the overall rate of the event with a weight of
    `prior_weight` races, so a rarely seen slot is not trusted too much, and then
    scaled so the field adds up to one winner, three podium places and ten top-10 places.
    """
    if len(history) == 0:
        return uniform_probabilities(history, race)

    slot_history = history["grid_position"].clip(upper=max_grid)
    slot_race = race["grid_position"].clip(upper=max_grid)
    n = len(race)
    columns = {}
    for name, rule in EVENTS.items():
        hit = rule(history["finish_position"]).astype(float)
        overall = hit.mean()
        grouped = hit.groupby(slot_history).agg(["sum", "count"])
        rate = (grouped["sum"] + prior_weight * overall) / (grouped["count"] + prior_weight)
        raw = slot_race.map(rate).fillna(overall)
        columns[PROBABILITY_COLUMNS[name]] = _scaled(raw, min(EVENT_SIZE[name], n))
    return _frame(race, columns)


def evaluate_probabilities(
    table: pd.DataFrame, predictor: ProbabilityPredictor, test_seasons: Sequence[int], stage: str = "race"
) -> pd.DataFrame:
    """One row per driver per test race: the forecasts and what actually happened.

    With `stage="qualifying"` the forecast is made before qualifying and scored on the
    qualifying order: the events are pole, the front three places and the top 10.
    """
    target = "finish_position" if stage == "race" else "qualifying_position"
    parts = []
    for history, race, truth in iter_races(table, test_seasons, stage=stage):
        forecast = predictor(history, race)
        if not forecast.index.equals(race.index):
            raise ValueError("the predictor's index does not match the race's index")
        if forecast[list(PROBABILITY_COLUMNS.values())].isna().any().any():
            raise ValueError("the predictor returned NaN probabilities")

        part = pd.DataFrame(
            {
                "season": int(race["season"].iloc[0]),
                "round": int(race["round"].iloc[0]),
                "driver_id": race["driver_id"].astype(str),
                target: truth[target],
            },
            index=race.index,
        )
        outcome = truth[target].astype("float64")
        for name, rule in EVENTS.items():
            part[PROBABILITY_COLUMNS[name]] = forecast[PROBABILITY_COLUMNS[name]]
            part[name] = rule(outcome)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def score_events(rows: pd.DataFrame) -> pd.DataFrame:
    """Log loss and Brier score of every event over all rows of `evaluate_probabilities`."""
    scores = {}
    for name, column in PROBABILITY_COLUMNS.items():
        scores[name] = {
            "log_loss": log_loss(rows[column], rows[name]),
            "brier": brier(rows[column], rows[name]),
        }
    return pd.DataFrame(scores).T
