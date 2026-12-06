"""Practice features of the weekend, known before qualifying.

The values are put on the race table by `f1predictor.data.practice`; this group only
passes them on. A weekend without practice data gives missing values.
"""

from __future__ import annotations

import pandas as pd

from f1predictor.eval.splits import PRACTICE_COLUMNS

COLUMNS = list(PRACTICE_COLUMNS)


def compute(history: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    """The practice columns of `race`; NaN when the race has none. `history` is not needed."""
    result = pd.DataFrame(index=race.index)
    for column in COLUMNS:
        result[column] = race[column].astype("float64") if column in race.columns else float("nan")
    return result[COLUMNS]
