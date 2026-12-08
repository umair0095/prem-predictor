"""
STAGE 3 — SIMULATE THE SEASON
=============================

The model tells us the probability of each result in a single match. But the
title isn't decided by one match — it's 38 games per team, 380 in total. Small
edges compound and luck matters. So we don't try to compute the champion
analytically; we press "play the whole season" thousands of times and count how
often each team finishes top. This is a MONTE CARLO simulation: answer a hard
probability question by random sampling.

STEPS
-----
1. Build the fixture list: every team plays every other team twice (home and
   away) = 380 fixtures.
2. For ONE simulated season: for every fixture, draw a random scoreline from the
   model's Poisson distribution, award points (3 win / 1 draw), and build the
   final table (ranked by points, then goal difference, then goals scored).
3. Repeat 10,000 times, recording each team's finishing position every time.
4. The fraction of simulations a team finishes 1st is its title probability;
   top 4 gives Champions-League odds; bottom 3 gives relegation odds.

We also compute, analytically, the win/draw/loss probability of every single
fixture (no randomness needed there — the model gives it directly). That powers
the "match forecasts" screen on the website.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from model import DixonColes


def build_fixtures(teams: list[str]) -> list[tuple[str, str]]:
    """Double round-robin: every ordered pair (home, away) exactly once."""
    return [(h, a) for h in teams for a in teams if h != a]


def _precompute(model: DixonColes, teams: list[str]):
    """
    For speed, cache each fixture's expected goals once. Simulating 10,000
    seasons means 3.8 million matches — we don't want to touch the model that
    many times, so we pull out the Poisson rates up front.
    """
    idx = {t: i for i, t in enumerate(teams)}
    fixtures = build_fixtures(teams)
    lam = np.empty(len(fixtures))   # expected home goals
    mu = np.empty(len(fixtures))    # expected away goals
    hi = np.empty(len(fixtures), dtype=int)
    ai = np.empty(len(fixtures), dtype=int)
    for k, (h, a) in enumerate(fixtures):
        lh, la = model.expected_goals(h, a)
        lam[k], mu[k] = lh, la
        hi[k], ai[k] = idx[h], idx[a]
    return fixtures, hi, ai, lam, mu


def simulate(model: DixonColes, teams: list[str], n_sims: int = 10000,
             seed: int = 42) -> pd.DataFrame:
    """
    Run the season `n_sims` times. Returns a per-team summary DataFrame with
    title / top-4 / relegation probabilities and average finishing stats.
    """
    rng = np.random.default_rng(seed)
    n = len(teams)
    fixtures, hi, ai, lam, mu = _precompute(model, teams)
    n_fix = len(fixtures)

    # Accumulators across all simulations.
    title = np.zeros(n)
    top4 = np.zeros(n)
    releg = np.zeros(n)
    points_sum = np.zeros(n)
    rank_sum = np.zeros(n)

    for _ in range(n_sims):
        # Draw every match's scoreline at once (vectorised Poisson sampling).
        hg = rng.poisson(lam)
        ag = rng.poisson(mu)

        pts = np.zeros(n)
        gf = np.zeros(n)
        ga = np.zeros(n)

        # Award points. home win -> +3 home; draw -> +1 each; away win -> +3 away.
        home_win = hg > ag
        away_win = ag > hg
        draw = hg == ag

        np.add.at(pts, hi[home_win], 3)
        np.add.at(pts, ai[away_win], 3)
        np.add.at(pts, hi[draw], 1)
        np.add.at(pts, ai[draw], 1)

        # Goals for / against, for goal-difference tie-breaking.
        np.add.at(gf, hi, hg)
        np.add.at(ga, hi, ag)
        np.add.at(gf, ai, ag)
        np.add.at(ga, ai, hg)

        gd = gf - ga

        # Rank the table: points first, then goal difference, then goals for.
        # We build a single sortable key and argsort it (descending).
        order = np.lexsort((gf, gd, pts))[::-1]   # best team first
        ranks = np.empty(n, dtype=int)
        ranks[order] = np.arange(1, n + 1)         # 1 = champion, 20 = bottom

        title[order[0]] += 1
        top4[order[:4]] += 1
        releg[order[-3:]] += 1
        points_sum += pts
        rank_sum += ranks

    summary = pd.DataFrame({
        "team": teams,
        "champion_pct": 100 * title / n_sims,
        "top4_pct": 100 * top4 / n_sims,
        "relegation_pct": 100 * releg / n_sims,
        "exp_points": points_sum / n_sims,
        "exp_rank": rank_sum / n_sims,
    }).sort_values("champion_pct", ascending=False).reset_index(drop=True)
    return summary


def match_forecasts(model: DixonColes, teams: list[str]) -> list[dict]:
    """
    Analytic win/draw/loss probability + most likely score for every fixture,
    grouped later into 'match weeks' for display. No simulation needed here —
    the model gives these directly.
    """
    out = []
    for (h, a) in build_fixtures(teams):
        p = model.outcome_probabilities(h, a)
        out.append({
            "home": h, "away": a,
            "p_home": round(p["p_home"], 3),
            "p_draw": round(p["p_draw"], 3),
            "p_away": round(p["p_away"], 3),
            "exp_home": round(p["exp_home"], 2),
            "exp_away": round(p["exp_away"], 2),
            "likely_score": p["likely_score"],
        })
    return out
