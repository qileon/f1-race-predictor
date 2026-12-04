import pandas as pd
import pytest

from f1predictor.schema import RACE_TABLE_COLUMNS, RACE_TABLE_DTYPES


def _build_table(races):
    """Build a race table from `(season, round, [(driver_id, grid, finish, points), ...])`."""
    records = []
    for season, round_, drivers in races:
        for driver_id, grid, finish, points in drivers:
            records.append(
                {
                    "season": season,
                    "round": round_,
                    "race_name": f"GP {round_}",
                    "circuit_id": f"circuit_{round_}",
                    "date": pd.Timestamp(season, 1, 1) + pd.Timedelta(days=7 * round_),
                    "driver_id": driver_id,
                    "driver_birth_date": pd.Timestamp(1995, 1, 1),
                    "constructor_id": f"team_{driver_id}",
                    "grid_position": grid,
                    "qualifying_position": grid,
                    "finish_position": finish,
                    "status": "Finished",
                    "points": float(points),
                }
            )
    return pd.DataFrame(records, columns=RACE_TABLE_COLUMNS).astype(RACE_TABLE_DTYPES)


@pytest.fixture
def build_table():
    return _build_table
