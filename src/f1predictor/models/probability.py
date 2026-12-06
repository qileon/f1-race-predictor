"""Race probabilities from a Plackett-Luce model fitted on the earlier races.

The predictor has the same shape as the other predictors, `(history, race)`, but it
returns a table of probabilities instead of scores: for every driver the chance to
win, to finish on the podium and in the top 10, the expected finish and its spread,
and the expected points. They come from simulating the race many times.

The model is refit at the start of every season on the full finishing orders of all
earlier races. Besides the weights it learns how sharply each place of the order follows
the strengths: the front is much more predictable than the back, where retirements make
the order close to random. Features are standardised and missing values filled with the
median, both from the history only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from f1predictor.features import feature_columns
from f1predictor.models.plackett_luce import (
    fit_staged,
    simulate_positions,
    summarize_positions,
)
from f1predictor.models.ranker import RankerPredictor

MIN_RACES_TO_FIT = 2
# The ridge penalty and the number of stages were chosen on the 2016 and 2017 seasons
# (lowest mean log loss over the three events: ridge 1 and 10 with 1, 4, 8 and 12 stages,
# and ridge 10 with 16 and 22 stages), before the test seasons.
DEFAULT_RIDGE = 10.0
DEFAULT_SIMULATIONS = 5000
DEFAULT_STAGES = 12

# Columns computed here from the others rather than by a feature group.
DERIVED = {"log_grid": "grid_position"}

# Every column of the full model, fixed in advance.
FULL_COLUMNS = [
    "log_grid",
    "grid_position",
    "grid_vs_teammate",
    "quali_gap_pct",
    "team_quali_gap_pct",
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


class PlackettLucePredictor:
    """Probabilities of a win, a podium and a top-10 finish for every driver of a race."""

    def __init__(
        self,
        groups: Sequence[str],
        columns: Sequence[str] | None = None,
        ridge: float = DEFAULT_RIDGE,
        simulations: int = DEFAULT_SIMULATIONS,
        stages: int = DEFAULT_STAGES,
        seed: int = 0,
        feature_source: RankerPredictor | None = None,
        target: str = "finish_position",
        refit: str = "season",
    ):
        if refit not in ("season", "race"):
            raise ValueError(f"refit must be 'season' or 'race', got {refit!r}")
        self.groups = tuple(groups)
        available = feature_columns(self.groups) + list(DERIVED)
        self.columns = list(available if columns is None else columns)
        unknown = [column for column in self.columns if column not in available]
        if unknown:
            raise ValueError(f"columns {unknown} are not produced by the groups {self.groups}")
        self.ridge = ridge
        self.simulations = simulations
        self.stages = stages
        self.seed = seed
        self.target = target
        self.refit = refit
        self.fit_count = 0
        self.weights: np.ndarray | None = None
        self.scales: np.ndarray | None = None
        self._fitted_key: tuple[int, int] | None = None
        self._center: pd.Series | None = None
        self._scale: pd.Series | None = None

        # The ranker class is only used for its cached, leakage-safe feature building.
        # Several predictors can share one source so each race's features are built once;
        # the source must produce every column this predictor needs.
        if feature_source is None:
            base = [column for column in self.columns if column not in DERIVED]
            for column in self.columns:
                if column in DERIVED and DERIVED[column] not in base:
                    base.append(DERIVED[column])
            feature_source = RankerPredictor(self.groups, base)
        self._features = feature_source

    def __call__(self, history: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
        season = int(race["season"].iloc[0])
        key = (season, int(race["round"].iloc[0])) if self.refit == "race" else (season, 0)
        races_seen = len(history.drop_duplicates(["season", "round"]))
        if races_seen < MIN_RACES_TO_FIT:
            utility = np.zeros(len(race))
        else:
            if self.weights is None or self._fitted_key != key:
                self._fit(history)
                self._fitted_key = key
            utility = self._inputs(self._features.race_features(history, race)) @ self.weights

        summary = summarize_positions(
            simulate_positions(utility, self.simulations, self.seed, stage_scales=self.scales)
        )
        summary.index = race.index
        return summary

    def _matrix(self, features: pd.DataFrame) -> pd.DataFrame:
        frame = features.copy()
        if "log_grid" in self.columns:
            frame["log_grid"] = np.log(frame["grid_position"].clip(lower=1))
        return frame[self.columns].astype(float)

    def _inputs(self, features: pd.DataFrame) -> np.ndarray:
        """Features of a race as the standardised matrix the weights belong to."""
        matrix = self._matrix(features).fillna(self._center)
        return ((matrix - self._center) / self._scale).to_numpy()

    def _fit(self, history: pd.DataFrame) -> None:
        features = self._features.history_features(history)
        matrix = self._matrix(features)
        center = matrix.median().fillna(0.0)
        scale = matrix.std(ddof=0).replace(0.0, 1.0).fillna(1.0)
        self._center, self._scale = center, scale

        standardised = ((matrix.fillna(center) - center) / scale).to_numpy()
        rows = history.loc[features.index]
        race_ids = rows.groupby(["season", "round"], sort=False).ngroup().to_numpy()
        finish = rows[self.target].astype("float64").to_numpy()

        x_by_race, position_by_race = [], []
        for race_id in np.unique(race_ids):
            mask = race_ids == race_id
            x_by_race.append(standardised[mask])
            position_by_race.append(_unique_positions(finish[mask]))
        self.weights, self.scales = fit_staged(x_by_race, position_by_race, self.ridge, self.stages)
        self.fit_count += 1


def _unique_positions(finish: np.ndarray) -> np.ndarray:
    """Finishing positions as ranks 1..n, ties broken by row order; a missing position ranks last."""
    order = np.argsort(np.where(np.isnan(finish), np.inf, finish), kind="stable")
    ranks = np.empty(len(finish), dtype=int)
    ranks[order] = np.arange(1, len(finish) + 1)
    return ranks
