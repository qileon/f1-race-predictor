import pytest

from f1predictor.data.incidents import download_incidents, driver_incidents, driver_tyres, race_events


def message(text, category="Other", flag=None):
    return {"category": category, "flag": flag, "message": text}


ACRONYMS = {10: "GAS", 41: "LIN"}
CODES = {"GAS": "gasly", "LIN": "arvid_lindblad"}


def test_safety_cars_virtual_safety_cars_and_red_flags_are_counted_once_each():
    control = [
        message("VSC DEPLOYED", "SafetyCar"),
        message("VSC ENDING", "SafetyCar"),
        message("VIRTUAL SAFETY CAR DEPLOYED", "SafetyCar"),
        message("SAFETY CAR DEPLOYED", "SafetyCar"),
        message("SAFETY CAR IN THIS LAP", "SafetyCar"),
        message("RED FLAG", "Flag", flag="RED"),
    ]

    assert race_events(control, [{"rainfall": 0}]) == {
        "safety_car": 1, "virtual_safety_car": 2, "red_flag": 1, "rain": False,
    }


def test_any_rain_reading_marks_the_race_as_rainy():
    assert race_events([], [{"rainfall": 0}, {"rainfall": 1}])["rain"] is True


def test_a_penalty_is_listed_once_with_its_reason():
    control = [
        message("FIA STEWARDS: 5 SECOND TIME PENALTY FOR CAR 10 (GAS) - CAUSING A COLLISION (17:04:14)"),
        message("FIA STEWARDS: PENALTY SERVED - 5 SECOND TIME PENALTY FOR CAR 10 (GAS) (17:04:14)"),
    ]

    result = driver_incidents(control, [], ACRONYMS, CODES)

    assert result == {"gasly": {"penalties": ["5 s penalty: causing a collision"]}}


def test_drive_through_and_stop_and_go_penalties_are_read_too():
    control = [
        message("FIA STEWARDS: DRIVE THROUGH PENALTY FOR CAR 10 (GAS) - PIT LANE SPEEDING"),
        message("FIA STEWARDS: 10 SECOND STOP/GO PENALTY FOR CAR 41 (LIN) - STARTING PROCEDURE INFRINGEMENT"),
    ]

    result = driver_incidents(control, [], ACRONYMS, CODES)

    assert result["gasly"]["penalties"] == ["drive-through penalty: pit lane speeding"]
    assert result["arvid_lindblad"]["penalties"] == ["10 s stop-and-go penalty: starting procedure infringement"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("FIA STEWARDS: 5 SECOND TIME PENALTY FOR CAR 10 (GAS)", "5 s penalty"),
        ("FIA STEWARDS: STOP-AND-GO PENALTY FOR CAR 10 (GAS) - YELLOW FLAG INFRINGEMENT (14:02:11)",
         "stop-and-go penalty: yellow flag infringement"),
        ("FIA STEWARDS: LAP 1 TURN 4 INCIDENT 10 SECOND TIME PENALTY FOR CAR 10 (GAS) - CAUSING A COLLISION",
         "10 s penalty: causing a collision"),
        ("FIA STEWARDS: 5 SECOND TIME PENALTY FOR CAR 10 (GAS) -LEAVING THE TRACK AND GAINING AN ADVANTAGE",
         "5 s penalty: leaving the track and gaining an advantage"),
    ],
)
def test_other_ways_the_stewards_word_a_penalty(text, expected):
    result = driver_incidents([message(text)], [], ACRONYMS, CODES)

    assert result == {"gasly": {"penalties": [expected]}}


def test_a_retirement_records_the_laps_completed():
    results = [
        {"driver_number": 41, "dnf": True, "dns": False, "number_of_laps": 0},
        {"driver_number": 10, "dnf": False, "dns": False, "number_of_laps": 58},
    ]

    assert driver_incidents([], results, ACRONYMS, CODES) == {"arvid_lindblad": {"out_lap": 0}}


def stint(number, car, compound, start, end):
    return {"stint_number": number, "driver_number": car, "compound": compound, "lap_start": start, "lap_end": end}


def test_tyres_are_listed_per_driver_in_the_order_they_were_used():
    stints = [
        stint(2, 10, "HARD", 22, 58),
        stint(1, 10, "MEDIUM", 1, 21),
        stint(1, 41, "SOFT", 1, 1),
        stint(1, 77, "SOFT", 1, 30),
    ]

    assert driver_tyres(stints, ACRONYMS, CODES) == {
        "gasly": [{"c": "M", "from": 1, "to": 21}, {"c": "H", "from": 22, "to": 58}],
        "arvid_lindblad": [{"c": "S", "from": 1, "to": 1}],
    }


def test_wet_weather_and_unknown_tyres_get_their_own_letters():
    stints = [
        stint(1, 10, "INTERMEDIATE", 1, 10),
        stint(2, 10, "WET", 11, 20),
        stint(3, 10, None, 21, None),
    ]

    letters = [s["c"] for s in driver_tyres(stints, ACRONYMS, CODES)["gasly"]]

    assert letters == ["I", "W", "?"]


class FakeOpenF1:
    def __init__(self):
        self.refreshed = []

    def sessions(self, year, refresh=False):
        return [
            {"session_name": "Race", "date_start": "2024-03-02T15:00:00+00:00", "meeting_key": 1, "session_key": 100},
            {"session_name": "Race", "date_start": "2024-03-09T15:00:00+00:00", "meeting_key": 2, "session_key": 200},
        ]

    def get(self, endpoint, refresh=False, session_key=None):
        if refresh:
            self.refreshed.append((endpoint, session_key))
        if session_key == 200:
            return []
        return {
            "race_control": [message("VSC DEPLOYED", "SafetyCar")],
            "weather": [{"rainfall": 0}],
            "stints": [stint(1, 41, "SOFT", 1, 3)],
        }[endpoint]

    def drivers(self, session_key):
        return [{"driver_number": 41, "name_acronym": "LIN"}]

    def session_result(self, session_key, refresh=False):
        return [{"driver_number": 41, "dnf": True, "number_of_laps": 3}] if session_key == 100 else []


RACES = [
    {"season": "2024", "round": "1", "date": "2024-03-02"},
    {"season": "2024", "round": "2", "date": "2024-03-09"},
    {"season": "2022", "round": "1", "date": "2022-03-20"},
]


def test_download_gives_the_events_of_each_race_openf1_has():
    result = download_incidents(FakeOpenF1(), RACES, CODES)

    assert result == {
        (2024, 1): {
            "events": {"safety_car": 0, "virtual_safety_car": 1, "red_flag": 0, "rain": False},
            "drivers": {"arvid_lindblad": {"out_lap": 3, "tyres": [{"c": "S", "from": 1, "to": 3}]}},
        }
    }


def test_only_recent_races_are_downloaded_again():
    import pandas as pd

    fake = FakeOpenF1()
    download_incidents(fake, RACES, CODES, today=pd.Timestamp("2024-03-12"), refresh_days=5)

    assert {key for _, key in fake.refreshed} == {200}
