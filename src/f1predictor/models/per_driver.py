"""An experiment: a separate small model for each driver with enough starts."""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from f1predictor.eval.runner import to_positions
from f1predictor.models.ranker import RankerPredictor

MIN_RACES_TO_FIT = 2


class PerDriverPredictor:
    """Give every experienced driver his own model, and everyone else the shared one.

    A driver with at least `min_races` earlier starts at the start of a season gets
    a ridge regression (standardised features) predicting his own finishing
    position from the shared model's feature columns. It is fit on his own earlier
    races only and refit at every season boundary. Missing feature values are
    filled with that driver's training medians (0 where a column has none).
    Every other driver gets the position the shared model ranks him at.

    The scores are predicted finishing positions. Per-driver predictions are
    continuous and can lie outside 1..n, while the shared positions are whole
    ranks, so the two kinds are not on exactly the same scale; the runner turns
    all of them into ranks. That mix is a known limitation of this experiment.
    """

    def __init__(self, shared: RankerPredictor, min_races: int = 30, alpha: float = 1.0):
        if min_races < MIN_RACES_TO_FIT:
            raise ValueError(f"min_races must be at least {MIN_RACES_TO_FIT}")
        self.shared = shared
        self.min_races = min_races
        self.alpha = alpha
        self.fit_count = 0
        self.own_drivers: set[str] = set()
        self._models: dict[str, tuple[object, pd.Series]] = {}
        self._fitted_season: int | None = None

    def __call__(self, history: pd.DataFrame, race: pd.DataFrame) -> pd.Series:
        positions = to_positions(self.shared(history, race), race).astype("float64")
        self.own_drivers = set()
        if len(history.drop_duplicates(["season", "round"])) < MIN_RACES_TO_FIT:
            return positions

        season = int(race["season"].iloc[0])
        if self._fitted_season != season:
            self._fit(history)
            self._fitted_season = season

        features = self.shared.race_features(history, race)
        for index, driver in race["driver_id"].items():
            if driver not in self._models:
                continue
            model, medians = self._models[driver]
            row = features.loc[[index]].fillna(medians)
            positions[index] = float(model.predict(row)[0])
            self.own_drivers.add(driver)
        return positions

    def _fit(self, history: pd.DataFrame) -> None:
        features = self.shared.history_features(history)
        starts = history.groupby("driver_id").size()
        self._models = {}
        for driver in starts.index[starts >= self.min_races]:
            rows = features[history.loc[features.index, "driver_id"] == driver]
            medians = rows.median().fillna(0.0)
            model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
            model.fit(rows.fillna(medians), history.loc[rows.index, "finish_position"])
            self._models[driver] = (model, medians)
        self.fit_count += 1
