import json
from pathlib import Path

import pandas as pd
import pytest

from f1predictor.data.tables import build_race_table, validate_race_table
from f1predictor.schema import RACE_TABLE_COLUMNS, RACE_TABLE_DTYPES

FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def results():
    return load("results_sample.json")


@pytest.fixture
def qualifying():
    return load("qualifying_sample.json")


@pytest.fixture
def table(results, qualifying):
    return build_race_table(results, qualifying)


def row(table, round_, driver_id):
    rows = table[(table["round"] == round_) & (table["driver_id"] == driver_id)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_schema_and_order(table):
    assert list(table.columns) == RACE_TABLE_COLUMNS
    assert {c: str(t) for c, t in table.dtypes.items()} == RACE_TABLE_DTYPES
    assert len(table) == 8
    keys = list(zip(table["season"], table["round"], table["finish_position"]))
    assert keys == sorted(keys)


def test_values_are_read_from_the_right_fields(table):
    r = row(table, 1, "d_a")
    assert r["race_name"] == "Alpha Grand Prix"
    assert r["circuit_id"] == "alpha"
    assert r["date"] == pd.Timestamp("2024-03-02")
    assert r["constructor_id"] == "red"
    assert r["grid_position"] == 1
    assert r["qualifying_position"] == 1
    assert r["points"] == 25.0


def test_retired_driver_keeps_a_numeric_finish_position(table):
    r = row(table, 1, "d_d")
    assert r["finish_position"] == 4
    assert r["status"] == "Engine"
    assert r["points"] == 0.0


def test_pit_lane_start_is_treated_as_starting_last(table):  # Review Focus 3
    assert row(table, 1, "d_c")["grid_position"] == 4  # four cars in that race


def test_missing_qualifying_row_is_na(table):  # Review Focus 3
    assert pd.isna(row(table, 2, "d_d")["qualifying_position"])
    assert row(table, 2, "d_d")["grid_position"] == 3


def test_race_without_any_qualifying_data_gets_na(results, qualifying):  # Review Focus 3
    table = build_race_table(results, qualifying[:1])
    assert table[table["round"] == 2]["qualifying_position"].isna().all()
    assert table[table["round"] == 1]["qualifying_position"].notna().all()


def test_birth_date_is_read_from_the_driver(table):
    assert row(table, 1, "d_a")["driver_birth_date"] == pd.Timestamp("1997-09-30")
    assert row(table, 2, "d_a")["driver_birth_date"] == pd.Timestamp("1997-09-30")


def test_missing_birth_date_is_nat(table):  # Review Focus 3
    assert pd.isna(row(table, 1, "d_c")["driver_birth_date"])


def test_qualifying_time_is_the_best_of_q1_q2_q3_in_seconds(table):
    assert row(table, 1, "d_a")["qualifying_time"] == pytest.approx(89.0)
    assert row(table, 1, "d_b")["qualifying_time"] == pytest.approx(89.8)
    # eliminated in Q1: empty Q2 and Q3 strings are ignored
    assert row(table, 1, "d_c")["qualifying_time"] == pytest.approx(91.2)
    # times below a minute have no minutes part
    assert row(table, 2, "d_b")["qualifying_time"] == pytest.approx(59.1)
    assert row(table, 2, "d_c")["qualifying_time"] == pytest.approx(60.9)


def test_driver_without_times_has_na_qualifying_time(table):  # Review Focus 3
    assert pd.isna(row(table, 1, "d_d")["qualifying_time"])  # classified, but no time given
    assert pd.isna(row(table, 2, "d_d")["qualifying_time"])  # no qualifying row at all


def test_validate_accepts_a_good_table(table):
    validate_race_table(table)


def test_validate_rejects_duplicate_driver_in_race(table):
    bad = pd.concat([table, table.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_race_table(bad)


def test_validate_rejects_non_permutation_finish_positions(table):
    bad = table.copy()
    bad.loc[bad.index[0], "finish_position"] = 3  # two drivers now share position 3
    with pytest.raises(ValueError, match="finish_position"):
        validate_race_table(bad)
