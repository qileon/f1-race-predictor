import json
from pathlib import Path

import pandas as pd
import pytest

from f1predictor.data.build import build, load_race_table

FIXTURES = Path(__file__).parent / "fixtures"


class FakeClient:
    """Serves the 2024 fixtures for season 2024 and nothing for other seasons."""

    def __init__(self):
        self.calls = []

    def races(self, season, kind, refresh=False):
        self.calls.append((season, kind, refresh))
        if season != 2024:
            return []
        name = {"results": "results_sample.json", "qualifying": "qualifying_sample.json"}[kind]
        return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_build_writes_a_file_that_loads_back_identically(tmp_path):
    out = tmp_path / "race_table.parquet"
    built = build(2024, 2024, FakeClient(), out)

    assert out.exists()
    loaded = load_race_table(out)
    pd.testing.assert_frame_equal(loaded, built)
    assert len(loaded) == 8


def test_build_skips_seasons_without_results(tmp_path):
    table = build(2024, 2025, FakeClient(), tmp_path / "t.parquet")
    assert set(table["season"]) == {2024}


def test_build_passes_refresh_to_the_client(tmp_path):
    client = FakeClient()
    build(2024, 2024, client, tmp_path / "t.parquet", refresh=True)
    assert all(refresh for _, _, refresh in client.calls)


def test_build_names_the_failing_season(tmp_path):
    class Broken(FakeClient):
        def races(self, season, kind, refresh=False):
            raise ConnectionError("network down")

    with pytest.raises(RuntimeError, match="2024"):
        build(2024, 2024, Broken(), tmp_path / "t.parquet")


def test_load_race_table_default_path_uses_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("F1_DATA_DIR", str(tmp_path))
    built = build(2024, 2024, FakeClient(), tmp_path / "race_table.parquet")
    pd.testing.assert_frame_equal(load_race_table(), built)


def test_build_can_refresh_only_chosen_seasons(tmp_path):
    client = FakeClient()
    build(2023, 2024, client, tmp_path / "t.parquet", refresh_seasons={2024})
    assert {(season, refresh) for season, _, refresh in client.calls} == {(2023, False), (2024, True)}
