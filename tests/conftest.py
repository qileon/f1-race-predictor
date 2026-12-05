import pandas as pd
import pytest

from f1predictor.schema import RACE_TABLE_COLUMNS, RACE_TABLE_DTYPES


def _row_fields(row):
    """Normalise a row: a `(driver_id, grid, finish, points)` tuple or a dict of fields."""
    if isinstance(row, dict):
        return {"grid_position": 1, "finish_position": 1, "points": 0} | row
    driver_id, grid, finish, points = row
    return {
        "driver_id": driver_id,
        "grid_position": grid,
        "finish_position": finish,
        "points": points,
    }


def _build_table(races):
    """Build a race table.

    `races` is a list of `(season, round, rows)` or `(season, round, rows, overrides)`.
    A row is `(driver_id, grid, finish, points)` or a dict of column values
    (`driver_id` required; grid, finish and points default to 1, 1 and 0).
    `overrides` is a dict of column values applied to every row of the race, for
    example `{"circuit_id": "monza"}`; values given in a row win over it.
    """
    records = []
    for entry in races:
        season, round_, rows = entry[:3]
        overrides = entry[3] if len(entry) > 3 else {}
        for row in rows:
            fields = _row_fields(row)
            record = {
                "season": season,
                "round": round_,
                "race_name": f"GP {round_}",
                "circuit_id": f"circuit_{round_}",
                "date": pd.Timestamp(season, 1, 1) + pd.Timedelta(days=7 * round_),
                "driver_birth_date": pd.Timestamp(1995, 1, 1),
                "constructor_id": f"team_{fields['driver_id']}",
                "qualifying_position": fields["grid_position"],
                "qualifying_time": 90.0 + 0.1 * fields["grid_position"],
                "status": "Finished",
            }
            record.update(overrides)
            record.update(fields)
            record["points"] = float(record["points"])
            records.append(record)
    return pd.DataFrame(records, columns=RACE_TABLE_COLUMNS).astype(RACE_TABLE_DTYPES)


def _scramble_from(table, season, round_):
    """Copy of the table with every result at or after (season, round) replaced by junk."""
    scrambled = table.copy()
    at_or_after = (scrambled["season"] > season) | (
        (scrambled["season"] == season) & (scrambled["round"] >= round_)
    )
    scrambled.loc[at_or_after, "finish_position"] = 99
    scrambled.loc[at_or_after, "points"] = 999.0
    scrambled.loc[at_or_after, "status"] = "scrambled"
    return scrambled


@pytest.fixture
def build_table():
    return _build_table


@pytest.fixture
def scramble_from():
    return _scramble_from
