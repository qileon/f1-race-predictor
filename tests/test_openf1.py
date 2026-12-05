import pytest

from f1predictor.data.openf1 import OpenF1Client, OpenF1HTTPError, best_session_time, session_by_name


class FakeServer:
    def __init__(self, data, failures=()):
        self.data = data
        self.failures = list(failures)
        self.calls = []

    def __call__(self, url, params):
        self.calls.append((url, dict(params)))
        if self.failures:
            raise OpenF1HTTPError(self.failures.pop(0))
        return self.data.get(url.rsplit("/", 1)[-1], [])


def make_client(tmp_path, server, sleeps=None, **kwargs):
    sleeps = [] if sleeps is None else sleeps
    return OpenF1Client(tmp_path, fetch=server, sleep=sleeps.append, min_interval=0, **kwargs)


def test_get_returns_rows_and_caches_them(tmp_path):
    server = FakeServer({"sessions": [{"session_key": 1}]})
    client = make_client(tmp_path, server)
    assert client.get("sessions", year=2025) == [{"session_key": 1}]
    assert client.get("sessions", year=2025) == [{"session_key": 1}]
    assert len(server.calls) == 1


def test_different_parameters_are_cached_separately(tmp_path):
    server = FakeServer({"sessions": [{"session_key": 1}]})
    client = make_client(tmp_path, server)
    client.get("sessions", year=2025)
    client.get("sessions", year=2024)
    assert len(server.calls) == 2


def test_refresh_downloads_again(tmp_path):
    server = FakeServer({"sessions": [{"session_key": 1}]})
    client = make_client(tmp_path, server)
    client.get("sessions", year=2025)
    client.get("sessions", year=2025, refresh=True)
    assert len(server.calls) == 2


def test_an_empty_answer_is_not_cached(tmp_path):
    server = FakeServer({})
    client = make_client(tmp_path, server)
    assert client.get("session_result", session_key=5) == []
    client.get("session_result", session_key=5)
    assert len(server.calls) == 2


def test_rate_limit_is_retried_with_backoff(tmp_path):
    server = FakeServer({"sessions": [{"session_key": 1}]}, failures=[429, 503])
    sleeps = []
    client = make_client(tmp_path, server, sleeps, backoff=1.0)
    assert client.get("sessions", year=2025) == [{"session_key": 1}]
    assert sleeps == [1.0, 2.0]


def test_other_errors_are_raised(tmp_path):
    server = FakeServer({}, failures=[404])
    client = make_client(tmp_path, server)
    with pytest.raises(OpenF1HTTPError):
        client.get("sessions", year=2025)


def test_a_failing_server_gives_up_after_the_retries(tmp_path):
    server = FakeServer({}, failures=[500] * 10)
    client = make_client(tmp_path, server, max_retries=2)
    with pytest.raises(OpenF1HTTPError):
        client.get("sessions", year=2025)
    assert len(server.calls) == 3


def test_session_by_name_finds_the_session_of_a_meeting():
    sessions = [
        {"session_key": 1, "meeting_key": 7, "session_name": "Practice 1"},
        {"session_key": 2, "meeting_key": 7, "session_name": "Qualifying"},
        {"session_key": 3, "meeting_key": 8, "session_name": "Qualifying"},
    ]
    assert session_by_name(sessions, 7, "Qualifying")["session_key"] == 2
    assert session_by_name(sessions, 7, "Race") is None


def test_best_session_time_takes_the_quickest_part_of_a_qualifying_list():
    assert best_session_time([85.1, 84.7, None]) == pytest.approx(84.7)
    assert best_session_time([85.1, None, None]) == pytest.approx(85.1)


def test_best_session_time_of_a_plain_number_and_of_nothing():
    assert best_session_time(86.4) == pytest.approx(86.4)
    assert best_session_time(None) is None
    assert best_session_time([None, None, None]) is None
