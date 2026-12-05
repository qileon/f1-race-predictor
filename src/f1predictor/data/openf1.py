"""Client for the OpenF1 API (api.openf1.org), used for the sessions of a race weekend.

OpenF1 needs no account. It has the practice and qualifying sessions of 2023 onwards,
usually within minutes of the session ending. Every answer is cached on disk by
endpoint and parameters; an empty answer is never cached, and `refresh=True` forces a
new download (needed for a session that was still running when it was cached).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import requests

BASE_URL = "https://api.openf1.org/v1"

Fetch = Callable[[str, dict], list]


class OpenF1HTTPError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def _requests_fetch(url: str, params: dict) -> list:
    response = requests.get(url, params=params, timeout=30)
    if response.status_code == 404:  # OpenF1 answers 404 when nothing matches
        return []
    if response.status_code != 200:
        raise OpenF1HTTPError(response.status_code)
    response.encoding = "utf-8"
    data = json.loads(response.text)
    return data if isinstance(data, list) else []


class OpenF1Client:
    def __init__(
        self,
        cache_dir: Path,
        fetch: Fetch | None = None,
        sleep: Callable[[float], None] = time.sleep,
        min_interval: float = 0.5,
        max_retries: int = 6,
        backoff: float = 2.0,
    ):
        self._cache_dir = Path(cache_dir)
        self._fetch = fetch or _requests_fetch
        self._sleep = sleep
        self._min_interval = min_interval
        self._max_retries = max_retries
        self._backoff = backoff
        self._last_call: float | None = None

    def get(self, endpoint: str, refresh: bool = False, **params) -> list[dict]:
        """Rows of an endpoint such as "sessions" or "session_result" for the given filters."""
        path = self._cache_path(endpoint, params)
        if not refresh:
            cached = self._read_cache(path)
            if cached is not None:
                return cached
        rows = self._request(f"{BASE_URL}/{endpoint}", params)
        if rows:
            self._write_cache(path, rows)
        return rows

    def sessions(self, year: int, refresh: bool = False) -> list[dict]:
        return self.get("sessions", refresh=refresh, year=year)

    def session_result(self, session_key: int, refresh: bool = False) -> list[dict]:
        return self.get("session_result", refresh=refresh, session_key=session_key)

    def drivers(self, session_key: int, refresh: bool = False) -> list[dict]:
        return self.get("drivers", refresh=refresh, session_key=session_key)

    def _request(self, url: str, params: dict) -> list[dict]:
        for attempt in range(self._max_retries + 1):
            self._throttle()
            try:
                return self._fetch(url, params)
            except OpenF1HTTPError as error:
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

    def _cache_path(self, endpoint: str, params: dict) -> Path:
        key = json.dumps(sorted(params.items()), default=str)
        digest = hashlib.sha1(key.encode()).hexdigest()[:12]
        label = "_".join(f"{k}{v}" for k, v in sorted(params.items()))[:60]
        return self._cache_dir / "openf1" / f"{endpoint}_{label}_{digest}.json"

    @staticmethod
    def _read_cache(path: Path) -> list[dict] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, list) else None

    @staticmethod
    def _write_cache(path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8"
        ) as tmp:
            json.dump(rows, tmp)
        try:
            os.replace(tmp.name, path)
        except BaseException:
            os.unlink(tmp.name)
            raise


def session_by_name(sessions: list[dict], meeting_key: int, name: str) -> dict | None:
    """The session called `name` (for example "Qualifying") of one race weekend."""
    for session in sessions:
        if session["meeting_key"] == meeting_key and session["session_name"] == name:
            return session
    return None


def best_session_time(duration) -> float | None:
    """Seconds of the best lap in a result row's `duration`.

    A qualifying row has a list of three times (Q1, Q2, Q3, None where the driver was
    out); a practice row has a single number. None when there is no time at all.
    """
    values = duration if isinstance(duration, list) else [duration]
    times = [float(v) for v in values if v is not None]
    return min(times) if times else None
