import math

import pytest

from f1predictor.features.helpers import is_dnf, with_derived


@pytest.mark.parametrize("status", ["Finished", "Lapped", "+1 Lap", "+3 Laps"])
def test_classified_statuses_are_not_dnfs(status):
    assert is_dnf(status) is False


@pytest.mark.parametrize("status", ["Engine", "Collision", "Did not start", "Accident"])
def test_other_statuses_are_dnfs(status):
    assert is_dnf(status) is True


def test_with_derived_adds_gain_dnf_and_teammate_finish(build_table):
    table = build_table(
        [
            (
                2024,
                1,
                [
                    {"driver_id": "d_a", "constructor_id": "red", "grid_position": 2, "finish_position": 1},
                    {"driver_id": "d_b", "constructor_id": "red", "grid_position": 1, "finish_position": 3,
                     "status": "Engine"},
                    {"driver_id": "d_c", "constructor_id": "blue", "grid_position": 3, "finish_position": 2},
                ],
            )
        ]
    )

    derived = with_derived(table).set_index("driver_id")

    assert derived["gain"].to_dict() == {"d_a": 1, "d_b": -2, "d_c": 1}
    assert derived["dnf"].to_dict() == {"d_a": False, "d_b": True, "d_c": False}
    assert derived.loc["d_a", "teammate_finish"] == 3.0
    assert derived.loc["d_b", "teammate_finish"] == 1.0
    assert math.isnan(derived.loc["d_c", "teammate_finish"])  # alone in its team


def test_teammate_finish_is_the_mean_of_several_teammates(build_table):
    table = build_table(
        [
            (
                2024,
                1,
                [
                    {"driver_id": "d_a", "constructor_id": "red", "finish_position": 1},
                    {"driver_id": "d_b", "constructor_id": "red", "finish_position": 2},
                    {"driver_id": "d_c", "constructor_id": "red", "finish_position": 6},
                ],
            )
        ]
    )
    derived = with_derived(table).set_index("driver_id")
    assert derived.loc["d_a", "teammate_finish"] == 4.0  # mean of 2 and 6


def test_with_derived_leaves_the_input_untouched_and_handles_empty_input(build_table):
    table = build_table([(2024, 1, [("d_a", 1, 1, 25)])])
    columns_before = list(table.columns)
    with_derived(table)
    assert list(table.columns) == columns_before
    assert with_derived(table.iloc[0:0]).empty
