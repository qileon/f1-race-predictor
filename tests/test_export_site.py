import pandas as pd
import pytest

from f1predictor.export_site import (
    add_race_facts,
    calendar_entry,
    circuit_winners,
    directory,
    fill_qualifying_times,
    pace_by_race,
    qualifying_payloads,
    race_payloads,
    rename_lineages,
    seasons_from,
)


def result_row(number, driver_id, given, family, team_id, team_name, position, grid):
    return {
        "number": str(number),
        "position": str(position),
        "grid": str(grid),
        "Driver": {"driverId": driver_id, "permanentNumber": str(number), "code": family[:3].upper(),
                   "givenName": given, "familyName": family},
        "Constructor": {"constructorId": team_id, "name": team_name},
    }


RESULTS = [
    {
        "season": "2024", "round": "1", "raceName": "Bahrain Grand Prix", "date": "2024-03-02",
        "Circuit": {"circuitId": "bahrain", "circuitName": "Bahrain International Circuit",
                    "Location": {"locality": "Sakhir", "country": "Bahrain"}},
        "Results": [
            result_row(1, "max_verstappen", "Max", "Verstappen", "red_bull", "Red Bull", 1, 1),
            result_row(16, "leclerc", "Charles", "Leclerc", "ferrari", "Ferrari", 2, 2),
        ],
    },
    {
        "season": "2024", "round": "2", "raceName": "Saudi Arabian Grand Prix", "date": "2024-03-09",
        "Circuit": {"circuitId": "jeddah", "circuitName": "Jeddah Corniche Circuit",
                    "Location": {"locality": "Jeddah", "country": "Saudi Arabia"}},
        "Results": [
            result_row(1, "max_verstappen", "Max", "Verstappen", "red_bull", "Red Bull", 1, 1),
        ],
    },
]


def test_directory_lists_races_drivers_and_teams():
    result = directory(RESULTS)

    assert result["races"]["2024"][0] == {
        "round": 1, "name": "Bahrain Grand Prix", "date": "2024-03-02",
        "circuit_id": "bahrain", "circuit": "Bahrain International Circuit",
        "locality": "Sakhir", "country": "Bahrain",
    }
    assert result["drivers"]["leclerc"] == {"name": "Charles Leclerc", "short": "C. Leclerc", "code": "LEC", "number": 16}
    assert result["teams"]["red_bull"] == "Red Bull"


def test_circuit_winners_are_listed_newest_first():
    assert circuit_winners(RESULTS, keep=3) == {
        "bahrain": [{"season": 2024, "driver": "max_verstappen"}],
        "jeddah": [{"season": 2024, "driver": "max_verstappen"}],
    }


def test_race_payload_has_one_entry_per_driver_ordered_by_win_chance():
    rows = pd.DataFrame(
        {
            "season": [2024, 2024],
            "round": [1, 1],
            "driver_id": ["a", "b"],
            "constructor_id": ["x", "y"],
            "grid_position": [2, 1],
            "finish_position": [1, 2],
            "p_win": [0.2, 0.7],
            "p_podium": [0.5, 0.9],
            "p_top10": [0.9, 0.99],
            "expected_finish": [3.0, 1.5],
            "finish_sd": [1.2, 0.8],
            "expected_points": [14.0, 20.5],
        }
    )

    payload = race_payloads(rows)

    assert list(payload) == [2024]
    race = payload[2024][0]
    assert race["round"] == 1
    assert [d["id"] for d in race["drivers"]] == ["b", "a"]
    assert race["drivers"][0] == {
        "id": "b", "team": "y", "grid": 1, "finish": 2, "p_win": 0.7, "p_podium": 0.9, "p_top10": 0.99,
        "expected_finish": 1.5, "finish_sd": 0.8, "expected_points": 20.5,
    }
    assert race["drivers"][1]["p_win"] == pytest.approx(0.2)


def forecast_rows(finish):
    return pd.DataFrame(
        {
            "season": [2026, 2026],
            "round": [23, 23],
            "driver_id": ["a", "b"],
            "constructor_id": ["x", "y"],
            "grid_position": [2, 1],
            "finish_position": finish,
            "p_win": [0.2, 0.7],
            "p_podium": [0.5, 0.9],
            "p_top10": [0.9, 0.99],
            "expected_finish": [3.0, 1.5],
            "finish_sd": [1.2, 0.8],
            "expected_points": [14.0, 20.5],
        }
    )


def test_a_race_without_a_result_is_marked_as_upcoming():
    race = race_payloads(forecast_rows([float("nan"), float("nan")]))[2026][0]
    assert race["upcoming"] is True
    assert all(d["finish"] is None for d in race["drivers"])


def test_a_race_with_a_result_is_not_marked_as_upcoming():
    race = race_payloads(forecast_rows([1, 2]))[2026][0]
    assert "upcoming" not in race


def test_calendar_entry_reads_a_scheduled_race():
    schedule = {
        "season": "2026", "round": "23", "raceName": "Abu Dhabi Grand Prix", "date": "2026-12-06",
        "Circuit": {"circuitId": "yas_marina", "circuitName": "Yas Marina Circuit",
                    "Location": {"locality": "Abu Dhabi", "country": "UAE"}},
    }
    assert calendar_entry(schedule) == {
        "round": 23, "name": "Abu Dhabi Grand Prix", "date": "2026-12-06",
        "circuit_id": "yas_marina", "circuit": "Yas Marina Circuit", "locality": "Abu Dhabi", "country": "UAE",
    }


def quali_rows(actual):
    return pd.DataFrame(
        {
            "season": [2025, 2025],
            "round": [3, 3],
            "driver_id": ["a", "b"],
            "constructor_id": ["x", "y"],
            "fp_gap_pct": [0.0, 0.4321],
            "qualifying_position": actual,
            "p_win": [0.7, 0.3],
            "p_podium": [0.9, 0.8],
            "p_top10": [1.0, 0.99],
            "expected_finish": [1.4, 1.9],
            "finish_sd": [0.7, 0.8],
        }
    )


def test_qualifying_payload_is_ordered_by_expected_position_with_practice_and_result():
    payload = qualifying_payloads(quali_rows([2, 1]))
    drivers = payload[(2025, 3)]["drivers"]
    assert [d["id"] for d in drivers] == ["a", "b"]
    assert drivers[0] == {
        "id": "a", "team": "x", "practice_gap": 0.0, "actual": 2,
        "p_win": 0.7, "p_podium": 0.9, "p_top10": 1.0, "expected_finish": 1.4, "finish_sd": 0.7,
    }
    assert drivers[1]["practice_gap"] == 0.432
    assert "upcoming" not in payload[(2025, 3)]


def test_a_qualifying_forecast_without_a_result_is_upcoming_and_a_missing_practice_gap_is_null():
    rows = quali_rows([pd.NA, pd.NA])
    rows["qualifying_position"] = rows["qualifying_position"].astype("Int64")
    rows.loc[0, "fp_gap_pct"] = float("nan")
    payload = qualifying_payloads(rows)[(2025, 3)]
    assert payload["upcoming"] is True
    assert payload["drivers"][0]["practice_gap"] is None
    assert payload["drivers"][0]["actual"] is None


def weekend_rows():
    base = {"season": 2025, "race_name": "Test Grand Prix", "date": pd.Timestamp("2025-03-02")}
    rows = []
    for round_, times in ((1, {"a": 80.0, "b": 80.8, "c": 80.4, "d": 81.6}), (2, {"a": 81.2, "b": 80.0, "c": 80.2, "d": float("nan")})):
        for driver, time in times.items():
            team = {"a": "x", "b": "x", "c": "y", "d": "z"}[driver]
            rows.append({**base, "round": round_, "driver_id": driver, "constructor_id": team, "qualifying_time": time})
    return pd.DataFrame(rows)


def test_pace_by_race_ranks_teams_by_their_best_qualifying_time_of_the_weekend():
    result = pace_by_race(weekend_rows())
    first = result[2025][0]
    assert first["round"] == 1 and first["name"] == "Test Grand Prix" and first["date"] == "2025-03-02"
    assert [(t["team"], t["rank"]) for t in first["teams"]] == [("x", 1), ("y", 2), ("z", 3)]
    gaps = {t["team"]: t["gap"] for t in first["teams"]}
    assert gaps["x"] == 0.0
    assert gaps["y"] == pytest.approx(100 * 0.4 / 80.0, abs=1e-3)


def test_pace_by_race_uses_the_better_driver_of_a_team_and_skips_teams_without_a_time():
    second = pace_by_race(weekend_rows())[2025][1]
    assert [t["team"] for t in second["teams"]] == ["x", "y"]  # team z set no time
    assert second["teams"][0]["gap"] == 0.0  # driver b is the quickest and x's best


class FakeQualifyingSource:
    def sessions(self, year, refresh=False):
        return [
            {"session_key": 1, "meeting_key": 5, "session_name": "Qualifying", "date_start": "2025-03-01T15:00:00+00:00"},
            {"session_key": 2, "meeting_key": 5, "session_name": "Race", "date_start": "2025-03-02T15:00:00+00:00"},
        ]

    def drivers(self, key, refresh=False):
        return [{"driver_number": 1, "name_acronym": "AAA"}, {"driver_number": 2, "name_acronym": "BBB"}]

    def session_result(self, key, refresh=False):
        return [
            {"driver_number": 1, "position": 1, "duration": [80.0, 79.5, 79.0]},
            {"driver_number": 2, "position": 2, "duration": [81.0, 80.0, None]},
        ]


def test_missing_qualifying_times_of_a_race_are_filled_from_openf1():
    table = pd.DataFrame(
        {
            "season": [2025, 2025, 2025, 2025],
            "round": [1, 1, 2, 2],
            "driver_id": ["a", "b", "a", "b"],
            "qualifying_time": [78.0, 78.5, float("nan"), float("nan")],
        }
    )
    results = [
        {"season": "2025", "round": "1", "date": "2025-03-02", "Results": []},
        {"season": "2025", "round": "2", "date": "2025-03-02", "Results": []},
    ]
    filled = fill_qualifying_times(table, results, {"AAA": "a", "BBB": "b"}, FakeQualifyingSource())
    assert filled["qualifying_time"].tolist() == [78.0, 78.5, 79.0, 80.0]
    assert table["qualifying_time"].isna().sum() == 2  # the input is not changed


def test_nothing_is_fetched_when_every_race_has_times():
    table = pd.DataFrame({"season": [2025], "round": [1], "driver_id": ["a"], "qualifying_time": [78.0]})

    class Fail:
        def sessions(self, *args, **kwargs):
            raise AssertionError("should not be called")

    assert fill_qualifying_times(table, [], {}, Fail()).equals(table)


def test_a_finished_race_gets_what_happened_to_it_and_to_its_drivers():
    payloads = {2024: [{"round": 1, "drivers": [{"id": "max_verstappen"}, {"id": "leclerc"}]}]}
    table = pd.DataFrame(
        {
            "season": [2024, 2024],
            "round": [1, 1],
            "driver_id": ["max_verstappen", "leclerc"],
            "qualifying_position": [1.0, float("nan")],
            "status": ["Lapped", "Collision"],
        }
    )
    events = {"safety_car": 1, "virtual_safety_car": 0, "red_flag": 0, "rain": False}
    incidents = {(2024, 1): {"events": events, "drivers": {"leclerc": {"out_lap": 4}}}}

    add_race_facts(payloads, table, incidents)

    race = payloads[2024][0]
    assert race["events"] == events
    assert race["drivers"] == [
        {"id": "max_verstappen", "quali": 1},
        {"id": "leclerc", "out": "Collision", "out_lap": 4},
    ]


def test_an_upcoming_race_gets_no_facts():
    payloads = {2024: [{"round": 2, "upcoming": True, "drivers": [{"id": "leclerc"}]}]}
    table = pd.DataFrame(
        {"season": [], "round": [], "driver_id": [], "qualifying_position": [], "status": []}
    )

    add_race_facts(payloads, table, {})

    assert payloads[2024][0] == {"round": 2, "upcoming": True, "drivers": [{"id": "leclerc"}]}


def test_the_site_seasons_follow_the_data_into_new_years():
    table = pd.DataFrame({"season": [2014, 2026, 2027, 2028]})

    assert seasons_from(table, 2018) == list(range(2018, 2029))
    assert seasons_from(table, 2023) == [2023, 2024, 2025, 2026, 2027, 2028]


def test_a_car_lineage_is_shown_under_the_name_the_team_raced_with_that_season():
    table = pd.DataFrame(
        {
            "season": [2019, 2019, 2024, 2026, 2026],
            "constructor_id": ["alfa", "alfa", "sauber", "audi", "ferrari"],
        }
    )
    payload = {
        "car": {
            "2019": [{"team": "sauber", "gap": 1.8}],
            "2024": [{"team": "sauber", "gap": 1.4}],
            "2026": [{"team": "sauber", "gap": 1.6}, {"team": "ferrari", "gap": 0.4}],
        }
    }

    rename_lineages(payload, table)

    assert [c["team"] for c in payload["car"]["2019"]] == ["alfa"]
    assert [c["team"] for c in payload["car"]["2024"]] == ["sauber"]
    assert [c["team"] for c in payload["car"]["2026"]] == ["audi", "ferrari"]


def test_renaming_twice_changes_nothing_more():
    table = pd.DataFrame({"season": [2026], "constructor_id": ["audi"]})
    payload = {"car": {"2026": [{"team": "sauber", "gap": 1.6}]}}

    rename_lineages(payload, table)
    rename_lineages(payload, table)

    assert payload["car"]["2026"][0]["team"] == "audi"
