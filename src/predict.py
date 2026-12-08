"""
STAGE 4 — PUT IT ALL TOGETHER
=============================

This is the conductor. It:

  1. loads the cleaned match data,
  2. fits the Dixon-Coles model and computes ELO ratings,
  3. decides the 20-team roster for the season we're predicting,
  4. runs the Monte Carlo simulation for title / top-4 / relegation odds,
  5. builds a full 38-matchweek fixture calendar with a forecast per game,
  6. writes everything to web/data/*.json for the website to display.

Run:   python3 src/predict.py
"""

from __future__ import annotations
import json
import os
from datetime import datetime, date

import pandas as pd

from model import DixonColes, compute_elo
from simulate import simulate, match_forecasts

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(HERE, "..", "data", "matches.csv")
ROSTER_JSON = os.path.join(HERE, "..", "config", "roster.json")
ADJUST_JSON = os.path.join(HERE, "..", "config", "adjustments.json")
WEB_DATA = os.path.join(HERE, "..", "web", "data")

N_SIMS = 10000


# --- Roster ------------------------------------------------------------------
def load_roster(df: pd.DataFrame) -> tuple[list[str], str, str]:
    """
    Decide which 20 teams contest the season we're forecasting.

    If config/roster.json exists we use it (so you can plug in the real
    promoted/relegated teams). Otherwise we default to the line-up from the most
    recent completed season — the best data-driven guess.
    Returns (teams, season_label, source_note).
    """
    latest = df["season"].iloc[-1]
    start_year = int(latest[:4]) + 1
    next_season = f"{start_year}/{str(start_year + 1)[-2:]}"

    if os.path.exists(ROSTER_JSON):
        with open(ROSTER_JSON) as f:
            cfg = json.load(f)
        teams = cfg["teams"]
        note = cfg.get("note", "roster loaded from config/roster.json")
        season = cfg.get("season", next_season)
        promoted = cfg.get("promoted", [])
        return teams, season, note, promoted

    teams = sorted(set(df[df["season"] == latest]["home"]))
    note = (f"No config/roster.json found — using the {latest} line-up as a "
            f"stand-in for {next_season}. Edit config/roster.json to set the "
            f"real promoted/relegated teams.")
    return teams, next_season, note, []


def load_adjustments() -> dict:
    """Load the summer-transfer rating nudges, or an empty dict if absent."""
    if os.path.exists(ADJUST_JSON):
        with open(ADJUST_JSON) as f:
            return json.load(f).get("teams", {})
    return {}


# --- Simple round-robin fixture calendar ------------------------------------
def build_calendar(teams: list[str]) -> list[list[tuple[str, str]]]:
    """
    Turn the 380 fixtures into 38 match weeks of 10 games each using the classic
    'circle method'. This is only for presentation — the real Premier League
    calendar differs, but every (home, away) pairing appears exactly once, which
    is all the model needs. Home/away venues swap between the two halves.
    """
    ts = list(teams)
    if len(ts) % 2:
        ts.append(None)  # bye, shouldn't happen for 20 teams
    n = len(ts)
    rounds_first = []
    arr = ts[:]
    for r in range(n - 1):
        pairs = []
        for i in range(n // 2):
            a, b = arr[i], arr[n - 1 - i]
            if a is None or b is None:
                continue
            # Alternate who is home to keep venues balanced across the season.
            if (r + i) % 2 == 0:
                pairs.append((a, b))
            else:
                pairs.append((b, a))
        rounds_first.append(pairs)
        arr = [arr[0]] + [arr[-1]] + arr[1:-1]  # rotate, keeping first fixed

    # Second half: same pairings, reversed venues.
    rounds_second = [[(a, h) for (h, a) in rnd] for rnd in rounds_first]
    return rounds_first + rounds_second


def main() -> None:
    os.makedirs(WEB_DATA, exist_ok=True)
    df = pd.read_csv(DATA_CSV)

    print("Fitting Dixon-Coles model on", len(df), "matches ...")
    model = DixonColes().fit(df)
    print(f"  home advantage exp(gamma)={pow(2.718281828, model.home_adv):.3f}x, "
          f"rho={model.rho:.3f}, converged={model._converged}")

    elo = compute_elo(df)

    teams, season, note, promoted = load_roster(df)
    print(f"Forecasting season {season} with {len(teams)} teams.")
    print(" ", note)

    # Promoted / historyless teams get a 'promoted baseline' rating.
    filled = model.ensure_teams(teams, force_baseline=promoted)
    if filled:
        print("  Teams set to promoted baseline:", ", ".join(filled))

    # Apply this summer's transfer business on top of the history-based ratings.
    adjustments = load_adjustments()
    if adjustments:
        model.apply_adjustments(adjustments)
        movers = sorted(adjustments.items(),
                        key=lambda kv: kv[1].get("attack", 0) + kv[1].get("defence", 0))
        print("  Applied transfer adjustments. Biggest downgrades:",
              ", ".join(t for t, _ in movers[:3]),
              "| biggest upgrades:",
              ", ".join(t for t, _ in movers[-3:]))

    # --- Simulation ----------------------------------------------------------
    print(f"Running {N_SIMS:,} Monte Carlo seasons ...")
    summary = simulate(model, teams, n_sims=N_SIMS)

    # Attach model ratings + ELO to each team for the ratings screen.
    table = []
    for pos, row in enumerate(summary.itertuples(), start=1):
        t = row.team
        table.append({
            "team": t,
            "champion_pct": round(row.champion_pct, 1),
            "top4_pct": round(row.top4_pct, 1),
            "relegation_pct": round(row.relegation_pct, 1),
            "exp_points": round(row.exp_points, 1),
            "exp_rank": round(row.exp_rank, 1),
            # Post-adjustment ratings (transfers already baked in via the model).
            "attack": round(model.attack.get(t, 0.0), 3),
            "defence": round(model.defence.get(t, 0.0), 3),
            "elo": round(elo.get(t, 1500)),
            "transfer": adjustments.get(t),   # {grade, in, out, why, attack, defence} or None
        })

    # --- Fixture calendar with a forecast per game --------------------------
    forecast_lookup = {(f["home"], f["away"]): f for f in match_forecasts(model, teams)}
    calendar = build_calendar(teams)
    weeks = []
    for wk, rnd in enumerate(calendar, start=1):
        matches = []
        for (h, a) in rnd:
            if (h, a) in forecast_lookup:
                matches.append(forecast_lookup[(h, a)])
        weeks.append({"week": wk, "matches": matches})

    # --- Predicted final table (sorted by expected points) ------------------
    predicted_table = sorted(table, key=lambda r: r["exp_points"], reverse=True)

    champion = predicted_table[0]

    # --- Write JSON the website reads ---------------------------------------
    predictions = {
        "meta": {
            "season": season,
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "n_sims": N_SIMS,
            "seasons_trained": int(df["season"].nunique()),
            "matches_trained": int(len(df)),
            "home_advantage": round(pow(2.718281828, model.home_adv), 3),
            "roster_note": note,
            "predicted_champion": champion["team"],
        },
        "title_race": table,               # sorted by title probability
        "predicted_table": predicted_table  # sorted by expected points
    }

    with open(os.path.join(WEB_DATA, "predictions.json"), "w") as f:
        json.dump(predictions, f, indent=2)
    with open(os.path.join(WEB_DATA, "fixtures.json"), "w") as f:
        json.dump({"season": season, "weeks": weeks}, f, indent=2)

    print("\nDone. Predicted champion:", champion["team"],
          f"({champion['champion_pct']}% of simulations)")
    print("Top 5 title odds:")
    for r in table[:5]:
        print(f"  {r['team']:<16} {r['champion_pct']:>5}%   "
              f"(exp pts {r['exp_points']}, ELO {r['elo']})")
    print("\nWrote web/data/predictions.json and web/data/fixtures.json")


if __name__ == "__main__":
    main()
