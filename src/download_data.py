"""
STAGE 1 — GET THE DATA
======================

A model is only as good as the data behind it. We use the free historical
archive at football-data.co.uk, which publishes one CSV per league per season.
Each row is a single match: the date, the two teams, the final score, plus
shots, cards and bookmaker odds.

The Premier League file for a season is always at a predictable URL:

    https://www.football-data.co.uk/mmz4281/<SEASON>/E0.csv

where <SEASON> is the two-year code, e.g. "2425" for the 2024/25 season and
"E0" is football-data's code for the English Premier League.

We download every completed season we can find, keep only the columns we care
about, tidy them up, and stitch them into one big table saved as a single CSV.

Run it with:   python3 src/download_data.py
"""

from __future__ import annotations
import io
import os
import sys
import urllib.request
import urllib.error

import pandas as pd

# --- Configuration -----------------------------------------------------------

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/E0.csv"

# Two-year season codes. We try them all; ones that don't exist yet are skipped.
SEASON_CODES = [
    "1516", "1617", "1718", "1819", "1920", "2021",
    "2122", "2223", "2324", "2425", "2526", "2627",
]

# Human-readable labels so the output is easy to read.
def season_label(code: str) -> str:
    start = int(code[:2])
    # Codes are 20xx for our range.
    return f"20{code[:2]}/{code[2:]}"

# The only columns we need from the 120-column raw files.
# FTHG = Full Time Home Goals, FTAG = Full Time Away Goals, FTR = result (H/D/A).
WANTED = {
    "Date": "date",
    "HomeTeam": "home",
    "AwayTeam": "away",
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "FTR": "result",
}

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
OUT_CSV = os.path.join(DATA_DIR, "matches.csv")


def fetch_season(code: str) -> pd.DataFrame | None:
    """Download one season, or return None if it isn't published yet."""
    url = BASE_URL.format(season=code)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
    except (urllib.error.HTTPError, urllib.error.URLError) as e:
        print(f"  {season_label(code)}: skipped ({e})")
        return None

    # A not-yet-started season redirects to a tiny HTML page, not a CSV.
    if len(raw) < 5000:
        print(f"  {season_label(code)}: skipped (not started yet)")
        return None

    # football-data files are latin-1 encoded and sometimes have stray blank cols.
    df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
    have = [c for c in WANTED if c in df.columns]
    df = df[have].rename(columns=WANTED)

    # Drop rows with no score (fixtures not yet played, or trailing blanks).
    df = df.dropna(subset=["home_goals", "away_goals"])
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)

    # Parse dates. football-data uses dd/mm/yyyy (sometimes 2-digit year).
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["date"])

    # VALIDATION: a real, completed Premier League season has 380 matches
    # played by exactly 20 teams. Anything else (an in-progress season, or a
    # redirect that landed on a different league's file) we skip, so the model
    # only ever trains on clean top-flight data.
    n_teams = len(set(df["home"]) | set(df["away"]))
    if len(df) < 380 or n_teams != 20:
        print(f"  {season_label(code)}: skipped (incomplete/not PL: "
              f"{len(df)} matches, {n_teams} teams)")
        return None

    df["season"] = season_label(code)
    print(f"  {season_label(code)}: {len(df)} matches")
    return df


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    print("Downloading Premier League seasons from football-data.co.uk ...")

    frames = []
    for code in SEASON_CODES:
        df = fetch_season(code)
        if df is not None and len(df):
            frames.append(df)

    if not frames:
        print("No data downloaded. Check your internet connection.")
        sys.exit(1)

    allmatches = pd.concat(frames, ignore_index=True)
    allmatches = allmatches.sort_values("date").reset_index(drop=True)
    allmatches.to_csv(OUT_CSV, index=False)

    print(f"\nSaved {len(allmatches)} matches across "
          f"{allmatches['season'].nunique()} seasons -> {os.path.relpath(OUT_CSV)}")
    print("Latest season in data:", allmatches["season"].iloc[-1])


if __name__ == "__main__":
    main()
