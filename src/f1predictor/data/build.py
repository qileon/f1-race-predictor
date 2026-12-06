"""Build the race table for a range of seasons and save it as parquet.

    python -m f1predictor.data.build --first 2014 --last 2026

Raw API responses are cached per season; pass --refresh to download them again
(needed for a season that was still in progress when it was cached).
"""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

import pandas as pd

from f1predictor.config import FIRST_SEASON, data_dir
from f1predictor.data.jolpica import JolpicaClient
from f1predictor.data.tables import build_race_table, validate_race_table
from f1predictor.schema import RACE_TABLE_COLUMNS, RACE_TABLE_DTYPES

TABLE_FILENAME = "race_table.parquet"


def default_table_path() -> Path:
    return data_dir() / TABLE_FILENAME


def build(
    first: int,
    last: int,
    client: JolpicaClient,
    out: Path,
    refresh: bool = False,
    refresh_seasons: set[int] | None = None,
) -> pd.DataFrame:
    """Download (or read from cache) seasons first..last, validate and save the table.

    `refresh` downloads every season again; `refresh_seasons` only the given ones, which is
    what a season in progress needs (new races and late qualifying times).
    """
    tables = []
    for season in range(first, last + 1):
        try:
            again = refresh or season in (refresh_seasons or set())
            results = client.races(season, "results", refresh=again)
            qualifying = client.races(season, "qualifying", refresh=again)
            tables.append(build_race_table(results, qualifying))
            print(f"season {season}: {len(tables[-1])} rows", file=sys.stderr, flush=True)
        except Exception as error:
            raise RuntimeError(f"building season {season} failed: {error}") from error

    non_empty = [t for t in tables if len(t)]
    table = (
        pd.concat(non_empty, ignore_index=True)
        if non_empty
        else pd.DataFrame(columns=RACE_TABLE_COLUMNS)
    )
    table = table.astype(RACE_TABLE_DTYPES)
    validate_race_table(table)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    return table


def load_race_table(path: Path | None = None) -> pd.DataFrame:
    """Read the saved race table, restoring the exact dtypes of the schema."""
    table = pd.read_parquet(path or default_table_path())
    return table.astype(RACE_TABLE_DTYPES)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the F1 race table.")
    parser.add_argument("--first", type=int, default=FIRST_SEASON)
    parser.add_argument("--last", type=int, default=datetime.date.today().year)
    parser.add_argument("--refresh", action="store_true", help="re-download cached seasons")
    parser.add_argument("--refresh-last", action="store_true", help="re-download only the last season")
    args = parser.parse_args(argv)

    out = default_table_path()
    table = build(
        args.first, args.last, JolpicaClient(data_dir()), out, refresh=args.refresh,
        refresh_seasons={args.last} if args.refresh_last else None,
    )

    per_season = table.groupby("season").agg(rows=("driver_id", "size"), rounds=("round", "nunique"))
    print(per_season.to_string())
    print(f"\n{len(table)} rows saved to {out}")


if __name__ == "__main__":
    main()
