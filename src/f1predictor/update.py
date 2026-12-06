"""Bring the data and the website files up to date in one command.

    python -m f1predictor.update            # after any session; quick
    python -m f1predictor.update --skill    # also refit the car and driver pace (slow)

It downloads the newest race results, qualifying times and practice sessions, then
rewrites the data files of the website, including the next race once its qualifying is over.
Sessions that already finished are read from the cache, so a run with nothing new is fast.
"""

from __future__ import annotations

import argparse
import datetime


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Update the data and the website files.")
    parser.add_argument("--skill", action="store_true", help="also refit the car and driver pace model")
    args = parser.parse_args(argv)

    from f1predictor import export_site
    from f1predictor.data import build, practice

    year = str(datetime.date.today().year)
    build.main(["--first", "2014", "--last", year, "--refresh-last"])
    practice.main(["--last", year])
    export_site.main(["--live"] + ([] if args.skill else ["--skip-skill"]))


if __name__ == "__main__":
    main()
