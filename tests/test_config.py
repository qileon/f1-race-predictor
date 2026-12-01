from pathlib import Path

from f1predictor.config import data_dir


def test_data_dir_respects_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("F1_DATA_DIR", str(tmp_path / "x"))
    assert data_dir() == tmp_path / "x"
    assert data_dir().is_dir()


def test_default_data_dir_is_outside_repo(monkeypatch):
    monkeypatch.delenv("F1_DATA_DIR", raising=False)
    repo_root = Path(__file__).resolve().parents[1]
    assert repo_root not in data_dir().resolve().parents
