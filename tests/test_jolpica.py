import json

import pytest

from f1predictor.data.jolpica import JolpicaClient, JolpicaHTTPError

KEYS = {"results": "Results", "qualifying": "QualifyingResults"}


def make_races(key, n_rounds=2, n_drivers=4):
    return [
        {
            "season": "2024",
            "round": str(r),
            "raceName": f"GP {r}",
            key: [
                {"position": str(i + 1), "Driver": {"driverId": f"driver_{r}_{i}"}}
                for i in range(n_drivers)
            ],
        }
        for r in range(1, n_rounds + 1)
    ]


class FakeServer:
    """Mimics the Jolpica API: pages over rows, so a race can be split across pages."""

    def __init__(self, races, key, failures=()):
        self.races = races
        self.key = key
        self.failures = list(failures)
        self.calls = []

    def __call__(self, url, params):
        self.calls.append((url, dict(params)))
        if self.failures:
            raise JolpicaHTTPError(self.failures.pop(0))
        rows = [(i, row) for i, race in enumerate(self.races) for row in race[self.key]]
        limit, offset = params["limit"], params["offset"]
        grouped = {}
        for i, row in rows[offset : offset + limit]:
            race = grouped.setdefault(
                i, {k: v for k, v in self.races[i].items() if k != self.key} | {self.key: []}
            )
            race[self.key].append(row)
        return {
            "MRData": {
                "total": str(len(rows)),
                "limit": str(limit),
                "offset": str(offset),
                "RaceTable": {"Races": list(grouped.values())},
            }
        }


def make_client(tmp_path, server, sleeps=None, **kwargs):
    sleeps = [] if sleeps is None else sleeps
    return JolpicaClient(
        tmp_path, fetch=server, sleep=sleeps.append, min_interval=0, page_size=3, **kwargs
    )


@pytest.mark.parametrize("kind", ["results", "qualifying"])
def test_race_split_across_pages_is_merged(tmp_path, kind):
    key = KEYS[kind]
    server = FakeServer(make_races(key), key)
    races = make_client(tmp_path, server).races(2024, kind)

    assert [r["round"] for r in races] == ["1", "2"]
    assert [len(r[key]) for r in races] == [4, 4]
    ids = [row["Driver"]["driverId"] for r in races for row in r[key]]
    assert len(ids) == len(set(ids)) == 8
    assert len(server.calls) == 3


def test_second_call_hits_cache_and_refresh_refetches(tmp_path):
    server = FakeServer(make_races("Results"), "Results")
    client = make_client(tmp_path, server)

    first = client.races(2024, "results")
    calls_after_first = len(server.calls)
    assert client.races(2024, "results") == first
    assert len(server.calls) == calls_after_first

    client.races(2024, "results", refresh=True)
    assert len(server.calls) == 2 * calls_after_first


def test_429_and_5xx_are_retried_with_backoff(tmp_path):
    server = FakeServer(make_races("Results", n_rounds=1), "Results", failures=[429, 503])
    sleeps = []
    races = make_client(tmp_path, server, sleeps).races(2024, "results")

    assert len(races) == 1
    assert len(sleeps) == 2
    assert sleeps[0] < sleeps[1]


def test_gives_up_after_max_retries(tmp_path):
    server = FakeServer(make_races("Results"), "Results", failures=[429] * 10)
    client = make_client(tmp_path, server, max_retries=3)

    with pytest.raises(JolpicaHTTPError) as excinfo:
        client.races(2024, "results")

    assert excinfo.value.status_code == 429
    assert len(server.calls) == 4


def test_other_http_errors_are_not_retried(tmp_path):
    server = FakeServer(make_races("Results"), "Results", failures=[404])
    sleeps = []

    with pytest.raises(JolpicaHTTPError):
        make_client(tmp_path, server, sleeps).races(2024, "results")

    assert sleeps == []
    assert len(server.calls) == 1


def test_unreadable_cache_file_is_refetched(tmp_path):
    server = FakeServer(make_races("Results"), "Results")
    client = make_client(tmp_path, server)
    path = client.cache_path(2024, "results")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")

    races = client.races(2024, "results")

    assert [r["round"] for r in races] == ["1", "2"]
    assert len(server.calls) > 0
    assert json.loads(path.read_text(encoding="utf-8")) == races


def test_cache_write_leaves_no_temp_files(tmp_path):
    server = FakeServer(make_races("Results"), "Results")
    make_client(tmp_path, server).races(2024, "results")

    assert list(tmp_path.rglob("*.tmp")) == []


def test_empty_season_is_not_cached(tmp_path):
    server = FakeServer([], "Results")
    client = make_client(tmp_path, server)

    assert client.races(2030, "results") == []
    assert not client.cache_path(2030, "results").exists()


def test_unknown_kind_is_rejected(tmp_path):
    client = make_client(tmp_path, FakeServer([], "Results"))
    with pytest.raises(ValueError):
        client.races(2024, "laps")
