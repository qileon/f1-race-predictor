import pandas as pd
import pytest

from f1predictor.live import build_upcoming, driver_codes, entrants_from, fetch_upcoming
from f1predictor.schema import PRE_RACE_COLUMNS

META = {"season": 2026, "round": 3, "race_name": "Test Grand Prix", "circuit_id": "testring", "date": "2026-03-15"}


def history():
    rows = []
    for round_ in (1, 2):
        for driver, team, birth in (("max_v", "red_bull", "1997-09-30"), ("lando_n", "mclaren", "1999-11-13")):
            rows.append(
                {
                    "season": 2026,
                    "round": round_,
                    "driver_id": driver,
                    "constructor_id": team if round_ == 2 else "old_team",
                    "driver_birth_date": pd.Timestamp(birth),
                }
            )
    return pd.DataFrame(rows)


QUALI = [
    {"driver_number": 4, "position": 1, "duration": [85.0, 84.5, 84.2]},
    {"driver_number": 1, "position": 2, "duration": [85.5, 84.9, None]},
]
ACRONYMS = {4: "NOR", 1: "VER"}
CODES = {"NOR": "lando_n", "VER": "max_v"}


def test_columns_follow_the_pre_race_schema():
    race = build_upcoming(META, QUALI, ACRONYMS, CODES, history())
    assert list(race.columns) == PRE_RACE_COLUMNS


def test_grid_and_times_come_from_qualifying_and_teams_from_the_latest_race():
    race = build_upcoming(META, QUALI, ACRONYMS, CODES, history()).set_index("driver_id")
    assert race.loc["lando_n", "grid_position"] == 1
    assert race.loc["max_v", "grid_position"] == 2
    assert race.loc["lando_n", "qualifying_time"] == pytest.approx(84.2)
    assert race.loc["max_v", "qualifying_time"] == pytest.approx(84.9)
    assert race.loc["lando_n", "constructor_id"] == "mclaren"
    assert race.loc["max_v", "constructor_id"] == "red_bull"


def test_race_details_and_birth_dates_are_filled_in():
    race = build_upcoming(META, QUALI, ACRONYMS, CODES, history())
    assert (race["season"] == 2026).all() and (race["round"] == 3).all()
    assert (race["circuit_id"] == "testring").all()
    assert race["date"].iloc[0] == pd.Timestamp("2026-03-15")
    assert race.set_index("driver_id").loc["max_v", "driver_birth_date"] == pd.Timestamp("1997-09-30")


def test_a_driver_without_a_time_has_no_qualifying_time():
    table = pd.concat(
        [history(), history().assign(driver_id="third", constructor_id="haas")], ignore_index=True
    )
    quali = QUALI + [{"driver_number": 99, "position": 3, "duration": [None, None, None]}]
    race = build_upcoming(META, quali, {**ACRONYMS, 99: "THI"}, {**CODES, "THI": "third"}, table)
    assert pd.isna(race.set_index("driver_id").loc["third", "qualifying_time"])


def test_an_unknown_driver_is_reported_not_dropped():
    with pytest.raises(ValueError, match="ZZZ"):
        build_upcoming(META, QUALI + [{"driver_number": 9, "position": 3, "duration": [90.0]}], {**ACRONYMS, 9: "ZZZ"}, CODES, history())


def test_rows_are_ordered_by_grid_position():
    race = build_upcoming(META, QUALI[::-1], ACRONYMS, CODES, history())
    assert list(race["grid_position"]) == [1, 2]


def test_driver_codes_map_three_letter_codes_to_driver_ids():
    results = [
        {"Results": [{"Driver": {"driverId": "max_v", "code": "VER"}}, {"Driver": {"driverId": "x"}}]},
    ]
    assert driver_codes(results) == {"VER": "max_v"}


class FakeOpenF1:
    def __init__(self, sessions, result):
        self._sessions, self._result = sessions, result
        self.refreshed = []

    def sessions(self, year, refresh=False):
        return self._sessions

    def session_result(self, session_key, refresh=False):
        self.refreshed.append(session_key)
        return self._result

    def drivers(self, session_key, refresh=False):
        return [{"driver_number": n, "name_acronym": a} for n, a in ACRONYMS.items()]


SCHEDULE = {
    "season": "2026",
    "round": "3",
    "raceName": "Test Grand Prix",
    "Circuit": {"circuitId": "testring"},
    "date": "2026-03-15",
}
WEEKEND = [
    {"session_key": 10, "meeting_key": 7, "session_name": "Qualifying", "date_end": "2026-03-14T15:00:00+00:00"},
    {"session_key": 11, "meeting_key": 7, "session_name": "Race", "date_start": "2026-03-15T14:00:00+00:00"},
]
AFTER_QUALIFYING = pd.Timestamp("2026-03-14T18:00:00", tz="UTC")


def test_fetch_upcoming_builds_the_race_once_qualifying_is_over():
    meta, race = fetch_upcoming(history(), CODES, FakeOpenF1(WEEKEND, QUALI), SCHEDULE, AFTER_QUALIFYING)
    assert meta["round"] == 3 and meta["circuit_id"] == "testring"
    assert list(race["driver_id"]) == ["lando_n", "max_v"]


def test_fetch_upcoming_waits_while_qualifying_is_still_to_run():
    before = pd.Timestamp("2026-03-14T12:00:00", tz="UTC")
    assert fetch_upcoming(history(), CODES, FakeOpenF1(WEEKEND, QUALI), SCHEDULE, before) is None


def test_fetch_upcoming_waits_when_there_is_no_result_yet():
    assert fetch_upcoming(history(), CODES, FakeOpenF1(WEEKEND, []), SCHEDULE, AFTER_QUALIFYING) is None


def test_fetch_upcoming_downloads_the_result_afresh():
    client = FakeOpenF1(WEEKEND, QUALI)
    fetch_upcoming(history(), CODES, client, SCHEDULE, AFTER_QUALIFYING)
    assert client.refreshed == [10]


def test_the_team_of_the_weekend_wins_over_the_team_of_the_last_race():
    race = build_upcoming(META, QUALI, ACRONYMS, CODES, history(), teams={4: "Ferrari", 1: "A Team Not Listed"})

    teams = race.set_index("driver_id")["constructor_id"]
    assert teams["lando_n"] == "ferrari"
    assert teams["max_v"] == "red_bull"


def test_a_new_driver_of_the_season_is_included():
    quali = QUALI + [{"driver_number": 9, "position": 3, "duration": [90.0]}]

    race = build_upcoming(
        META, quali, {**ACRONYMS, 9: "NEW"}, {**CODES, "NEW": "new_driver"}, history(),
        teams={9: "Cadillac"}, birth_dates={"new_driver": "2007-05-01"},
    ).set_index("driver_id")

    assert race.loc["new_driver", "constructor_id"] == "cadillac"
    assert race.loc["new_driver", "driver_birth_date"] == pd.Timestamp("2007-05-01")


def test_entrants_are_listed_by_their_three_letter_code():
    drivers = [
        {"driverId": "new_driver", "code": "NEW", "givenName": "New", "familyName": "Driver",
         "dateOfBirth": "2007-05-01", "permanentNumber": "9"},
        {"driverId": "no_code", "givenName": "No", "familyName": "Code"},
    ]

    assert entrants_from(drivers) == {
        "NEW": {"id": "new_driver", "birth_date": "2007-05-01", "given": "New", "family": "Driver", "number": 9}
    }


def test_fetch_upcoming_knows_a_new_driver_from_the_entry_list():
    class WithRookie(FakeOpenF1):
        def drivers(self, session_key, refresh=False):
            return super().drivers(session_key) + [{"driver_number": 9, "name_acronym": "NEW", "team_name": "Audi"}]

    quali = QUALI + [{"driver_number": 9, "position": 3, "duration": [90.0]}]
    entrants = {"NEW": {"id": "new_driver", "birth_date": "2007-05-01"}}

    _, race = fetch_upcoming(history(), CODES, WithRookie(WEEKEND, quali), SCHEDULE, AFTER_QUALIFYING, entrants)

    assert list(race["driver_id"]) == ["lando_n", "max_v", "new_driver"]
