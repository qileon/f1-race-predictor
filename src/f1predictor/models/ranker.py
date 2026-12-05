"""A LightGBM ranking model that plugs into the evaluation runner as a predictor."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker

from f1predictor.eval.baselines import grid_order
from f1predictor.eval.splits import history_before, pre_race_view
from f1predictor.features import build_features, feature_columns

# LightGBM's default label gain is 2**label - 1, which with labels up to 24 makes the
# front of the field count for almost everything and leaves the back of the order
# to noise. The runner's metrics weigh every position, so the gain is linear.
LINEAR_LABEL_GAIN = list(range(40))

DEFAULT_PARAMS = {
    "objective": "lambdarank",
    "label_gain": LINEAR_LABEL_GAIN,
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "random_state": 0,
    "n_jobs": 1,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}

MIN_RACES_TO_FIT = 2


class RankerPredictor:
    """Predict the finishing order with a model refit at the start of every season.

    The model is fit on every race of `history`, one query group per race, with
    the label `field_size - finish_position + 1` (the winner gets the highest).
    It returns the negated model score, so a lower score means an earlier finish.
    With fewer than two earlier races there is nothing to learn from and the grid
    order is returned.

    Features of an already-run race depend only on the races before it, so they
    are cached across refits. Use one predictor per race table.
    """

    def __init__(
        self,
        groups: Sequence[str],
        columns: Sequence[str] | None = None,
        params: dict | None = None,
    ):
        self.groups = tuple(groups)
        available = feature_columns(self.groups)
        self.columns = list(available if columns is None else columns)
        unknown = [column for column in self.columns if column not in available]
        if unknown:
            raise ValueError(f"columns {unknown} are not produced by the groups {self.groups}")
        self.params = DEFAULT_PARAMS | (params or {})
        self.fit_count = 0
        self.model: LGBMRanker | None = None
        self._fitted_season: int | None = None
        self._cache: dict[tuple[int, int], pd.DataFrame] = {}

    def __call__(self, history: pd.DataFrame, race: pd.DataFrame) -> pd.Series:
        season = int(race["season"].iloc[0])
        races_seen = len(history.drop_duplicates(["season", "round"]))
        if races_seen < MIN_RACES_TO_FIT:
            return grid_order(history, race)

        if self.model is None or self._fitted_season != season:
            self._fit(history)
            self._fitted_season = season

        features = self.race_features(history, race)
        return pd.Series(-self.model.predict(features), index=race.index, dtype="float64")

    def race_features(self, history: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
        """The model's feature columns for the drivers of `race`."""
        return build_features(history, race, self.groups)[self.columns]

    def history_features(self, history: pd.DataFrame) -> pd.DataFrame:
        """The model's feature columns for every row of `history`, in chronological order.

        Each race is described from the races before it only, so the rows are
        what the model would have seen at the time. Rows keep `history`'s index.
        """
        chronological = history.sort_values(["season", "round"], kind="stable")
        parts = []
        for (season, round_), rows in chronological.groupby(["season", "round"], sort=True):
            key = (int(season), int(round_))
            if key not in self._cache:
                self._cache[key] = build_features(
                    history_before(history, *key), pre_race_view(rows), self.groups
                )
            parts.append(self._cache[key][self.columns])
        return pd.concat(parts)

    def _fit(self, history: pd.DataFrame) -> None:
        features = self.history_features(history)
        rows = history.loc[features.index]
        by_race = rows.groupby(["season", "round"], sort=False)["finish_position"]
        sizes = by_race.transform("size")
        labels = np.clip(sizes - rows["finish_position"] + 1, 0, None).to_numpy()

        model = LGBMRanker(**self.params)
        model.fit(features, labels, group=by_race.size().to_numpy())
        self.model = model
        self.fit_count += 1
