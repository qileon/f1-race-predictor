"""Project-wide settings."""

import os
from pathlib import Path

FIRST_SEASON = 2014
FIRST_TEST_SEASON = 2018


def data_dir() -> Path:
    """Directory for cached and built data, created if missing.

    Set the F1_DATA_DIR environment variable to override the default,
    which lives under the user's home directory, outside the repository.
    """
    override = os.environ.get("F1_DATA_DIR")
    path = Path(override) if override else Path.home() / ".cache" / "f1-race-predictor" / "data"
    path.mkdir(parents=True, exist_ok=True)
    return path
