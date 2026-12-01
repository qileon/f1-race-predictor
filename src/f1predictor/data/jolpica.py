"""Client for the Jolpica-F1 API (the maintained successor of Ergast).

Whole seasons are downloaded page by page, merged into one list of races and
cached on disk, so each season is fetched at most once.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import requests

BASE_URL = "https://api.jolpi.ca/ergast/f1"
TABLE_KEYS = {"results": "Results", "qualifying": "QualifyingResults"}

Kind = Literal["results", "qualifying"]
Fetch = Callable[[str, dict], dict]


class JolpicaHTTPError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def _requests_fetch(url: str, params: dict) -> dict:
    response = requests.get(url, params=params, timeout=30)
    if response.status_code != 200:
        raise JolpicaHTTPError(response.status_code)
    # The API sends UTF-8 without declaring it; avoid garbled accents.
    response.encoding = "utf-8"
    return json.loads(response.text)


class JolpicaClient:
    def __init__(
        self,
        cache_dir: Path,
        fetch: Fetch | None = None,
        sleep: Callable[[float], None] = time.sleep,
        min_interval: float = 1.0,
        max_retries: int = 6,
        page_size: int = 100,
        backoff: float = 2.0,
    ):
        self._cache_dir = Path(cache_dir)
        self._fetch = fetch or _requests_fetch
        self._sleep = sleep
        self._min_interval = min_interval
        self._max_retries = max_retries
        self._page_size = page_size
        self._backoff = backoff
        self._last_call: float | None = None

    def cache_path(self, season: int, kind: Kind) -> Path:
        return self._cache_dir / "jolpica" / f"{season}_{kind}.json"

    def races(self, season: int, kind: Kind, refresh: bool = False) -> list[dict]:
        """All races of a season with their full result or qualifying lists."""
        if kind not in TABLE_KEYS:
            raise ValueError(f"kind must be one of {sorted(TABLE_KEYS)}, got {kind!r}")
        path = self.cache_path(season, kind)
        if not refresh:
            cached = self._read_cache(path)
            if cached is not None:
                return cached
        races = self._download(season, kind)
        if races:  # an empty season (not yet raced) must not be cached
            self._write_cache(path, races)
        return races

    def _download(self, season: int, kind: Kind) -> list[dict]:
        key = TABLE_KEYS[kind]
        url = f"{BASE_URL}/{season}/{kind}.json"
        by_round: dict[str, dict] = {}
        offset = 0
        while True:
            data = self._get(url, {"limit": self._page_size, "offset": offset})["MRData"]
            for race in data["RaceTable"]["Races"]:
                existing = by_round.get(race["round"])
                if existing is None:
                    by_round[race["round"]] = race
                else:  # a page boundary fell inside this race
                    existing[key].extend(race[key])
            offset += self._page_size
            if offset >= int(data["total"]):
                break
        return [by_round[r] for r in sorted(by_round, key=int)]

    def _get(self, url: str, params: dict) -> dict:
        for attempt in range(self._max_retries + 1):
            self._throttle()
            try:
                return self._fetch(url, params)
            except JolpicaHTTPError as error:
                retryable = error.status_code == 429 or 500 <= error.status_code < 600
                if not retryable or attempt == self._max_retries:
                    raise
                self._sleep(self._backoff * 2**attempt)
        raise AssertionError("unreachable")

    def _throttle(self) -> None:
        if self._min_interval > 0 and self._last_call is not None:
            wait = self._min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                self._sleep(wait)
        self._last_call = time.monotonic()

    @staticmethod
    def _read_cache(path: Path) -> list[dict] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, list) else None

    @staticmethod
    def _write_cache(path: Path, races: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8"
        ) as tmp:
            json.dump(races, tmp)
        try:
            os.replace(tmp.name, path)
        except BaseException:
            os.unlink(tmp.name)
            raise
