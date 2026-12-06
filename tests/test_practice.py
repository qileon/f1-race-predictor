import pandas as pd
import pytest

from f1predictor.data.practice import (
    qualifying_times,
    PRACTICE_COLUMNS,
    add_practice_columns,
    download_practice,
    weekend_sessions,
)

SESSIONS = [
    {"session_key": 1, "meeting_key": 10, "session_name": "Practice 1", "date_start": "2024-03-01T11:30:00+00:00"},
    {"session_key": 2, "meeting_key": 10, "session_name": "Practice 2", "date_start": "2024-03-01T15:00:00+00:00"},
    {"session_key": 3, "meeting_key": 10, "session_name": "Qualifying", "date_start": "2024-03-02T16:00:00+00:00"},
    {"session_key": 4, "meeting_key": 10, "session_name": "Race", "date_start": "2024-03-03T15:00:00+00:00"},
    {"session_key": 5, "meeting_key": 11, "session_name": "Practice 1", "date_start": "2024-03-08T11:30:00+00:00"},
    {"session_key": 6, "meeting_key": 11, "session_name": "Race", "date_start": "2024-03-10T15:00:00+00:00"},
]
RACES = [
    {"season": "2024", "round": "1", "date": "2024-03-03", "Results": [
        {"Driver": {"driverId": "max_verstappen", "code": "VER"}},
        {"Driver": {"driverId": "leclerc", "code": "LEC"}},
    ]},
    {"season": "2024", "round": "2", "date": "2024-03-10", "Results": [
        {"Driver": {"driverId": "max_verstappen", "code": "VER"}},
    ]},
]


def test_weekend_sessions_finds_the_practice_sessions_of_each_race():
    result = weekend_sessions(SESSIONS, RACES)
    assert result[(2024, 1)] == {"FP1": 1, "FP2": 2}
    assert result[(2024, 2)] == {"FP1": 5}


def test_a_race_without_a_matching_openf1_weekend_is_left_out():
    races = RACES + [{"season": "2024", "round": "3", "date": "2024-04-01", "Results": []}]
    assert (2024, 3) not in weekend_sessions(SESSIONS, races)


class FakeOpenF1:
    def __init__(self):
        self.results = {
            1: [
                {"driver_number": 1, "position": 1, "duration": 90.0},
                {"driver_number": 16, "position": 2, "duration": 90.9},
                {"driver_number": 99, "position": 3, "duration": 91.5},
            ],
            2: [{"driver_number": 1, "position": 1, "duration": None}, {"driver_number": 16, "position": 2, "duration": 89.5}],
            5: [{"driver_number": 1, "position": 1, "duration": 80.0}],
        }

    def sessions(self, year, refresh=False):
        return SESSIONS

    def session_result(self, session_key, refresh=False):
        return self.results[session_key]

    def drivers(self, session_key, refresh=False):
        return [
            {"driver_number": 1, "name_acronym": "VER"},
            {"driver_number": 16, "name_acronym": "LEC"},
            {"driver_number": 99, "name_acronym": "RES"},
        ]


def test_download_gives_one_row_per_known_driver_and_session():
    table = download_practice(FakeOpenF1(), RACES, {"VER": "max_verstappen", "LEC": "leclerc"}, [2024])
    assert list(table.columns) == ["season", "round", "driver_id", "session", "best_time"]
    first = table[(table["round"] == 1) & (table["session"] == "FP1")].set_index("driver_id")["best_time"]
    assert first.to_dict() == {"max_verstappen": 90.0, "leclerc": 90.9}  # the reserve driver is not in the race
    second = table[(table["round"] == 1) & (table["session"] == "FP2")].set_index("driver_id")["best_time"]
    assert second.to_dict() == {"leclerc": 89.5}  # no time, no row


def race_table():
    rows = []
    for driver, team in (("a", "x"), ("b", "x"), ("c", "y")):
        rows.append({"season": 2024, "round": 1, "driver_id": driver, "constructor_id": team})
    rows.append({"season": 2024, "round": 2, "driver_id": "a", "constructor_id": "x"})
    return pd.DataFrame(rows)


def practice_rows():
    data = [
        (1, "a", "FP1", 100.0), (1, "b", "FP1", 101.0), (1, "c", "FP1", 100.5),
        (1, "a", "FP2", 99.0), (1, "b", "FP2", 99.5), (1, "c", "FP2", 99.0),
    ]
    return pd.DataFrame(
        [{"season": 2024, "round": r, "driver_id": d, "session": s, "best_time": t} for r, d, s, t in data]
    )


def test_practice_columns_are_added_with_the_documented_names():
    result = add_practice_columns(race_table(), practice_rows())
    assert all(column in result.columns for column in PRACTICE_COLUMNS)
    assert len(result) == 4


def test_gaps_are_percent_of_the_quickest_lap_of_each_session():
    result = add_practice_columns(race_table(), practice_rows()).set_index(["round", "driver_id"])
    # FP1: quickest 100.0, FP2: quickest 99.0. Driver b: 1.0% and 0.505%; best of the two.
    assert result.loc[(1, "b"), "fp_gap_pct"] == pytest.approx(100 * 0.5 / 99.0)
    assert result.loc[(1, "a"), "fp_gap_pct"] == pytest.approx(0.0)
    assert result.loc[(1, "c"), "fp_gap_pct"] == pytest.approx(0.0)


def test_last_session_gap_uses_the_latest_session_run():
    result = add_practice_columns(race_table(), practice_rows()).set_index(["round", "driver_id"])
    assert result.loc[(1, "b"), "fp_gap_last"] == pytest.approx(100 * 0.5 / 99.0)
    assert result.loc[(1, "a"), "fp_gap_last"] == pytest.approx(0.0)


def test_team_gap_is_the_better_of_the_teammates():
    result = add_practice_columns(race_table(), practice_rows()).set_index(["round", "driver_id"])
    assert result.loc[(1, "b"), "fp_team_gap_pct"] == pytest.approx(0.0)  # teammate a is on the pace
    assert result.loc[(1, "c"), "fp_team_gap_pct"] == pytest.approx(0.0)


def test_sessions_run_counts_the_sessions_with_a_time():
    result = add_practice_columns(race_table(), practice_rows()).set_index(["round", "driver_id"])
    assert result.loc[(1, "a"), "fp_sessions"] == 2


def test_a_weekend_without_practice_data_has_missing_values():
    result = add_practice_columns(race_table(), practice_rows()).set_index(["round", "driver_id"])
    assert pd.isna(result.loc[(2, "a"), "fp_gap_pct"])
    assert result.loc[(2, "a"), "fp_sessions"] == 0


def test_qualifying_times_gives_the_best_of_q1_to_q3_for_known_drivers():
    fake = FakeOpenF1()
    sessions = SESSIONS + [{"session_key": 7, "meeting_key": 10, "session_name": "Qualifying", "date_start": "2024-03-02T16:00:00+00:00"}]
    fake.sessions = lambda year, refresh=False: sessions
    fake.results[7] = [
        {"driver_number": 1, "position": 1, "duration": [90.5, 89.9, 89.4]},
        {"driver_number": 16, "position": 2, "duration": [91.0, 90.0, None]},
        {"driver_number": 99, "position": 3, "duration": [95.0, None, None]},
    ]
    table = qualifying_times(fake, RACES, {"VER": "max_verstappen", "LEC": "leclerc"}, [2024])
    assert list(table.columns) == ["season", "round", "driver_id", "best_time"]
    assert table.set_index("driver_id")["best_time"].to_dict() == {"max_verstappen": 89.4, "leclerc": 90.0}
    assert set(table["round"]) == {1}


def test_recent_weekends_are_downloaded_again_and_old_ones_come_from_the_cache():
    fake = FakeOpenF1()
    asked = []
    original = fake.session_result
    fake.session_result = lambda key, refresh=False: (asked.append((key, refresh)), original(key))[1]
    codes = {"VER": "max_verstappen", "LEC": "leclerc"}
    download_practice(fake, RACES, codes, [2024], today=pd.Timestamp("2024-03-05"), refresh_days=10)
    # round 1 (race on 3 March) is recent, round 2 (10 March) has not happened yet and is refreshed too
    assert all(refresh for _, refresh in asked)
    asked.clear()
    download_practice(fake, RACES, codes, [2024], today=pd.Timestamp("2024-06-01"), refresh_days=10)
    assert not any(refresh for _, refresh in asked)
