"""
STAGE 2 — THE MODEL
===================

We want a number for how good each team is at SCORING and how good they are at
NOT CONCEDING, plus a general "home advantage". From those we can work out the
expected goals in any match-up, and from expected goals we get probabilities of
every scoreline — and therefore win / draw / loss probabilities.

The engine is the classic DIXON-COLES model (Dixon & Coles, 1997), the model
that essentially founded modern football forecasting.

THE IDEA
--------
For a match where team i plays at home against team j, we model the two scores
as (nearly) independent Poisson random variables:

    home goals ~ Poisson(lambda),   lambda = exp( attack_i - defence_j + home )
    away goals ~ Poisson(mu),       mu     = exp( attack_j - defence_i )

* attack_i   : how many goals team i tends to score (higher = better attack)
* defence_j  : how many goals team j tends to concede (higher = better defence,
               because it is SUBTRACTED in the exponent)
* home       : a single number capturing the well-known home-field boost

The Poisson distribution is the natural choice for "count of rare events in a
fixed window" — exactly what goals in a match are.

TWO REFINEMENTS DIXON-COLES ADDS
--------------------------------
1. A low-score correction (parameter `rho`). Real football has slightly more
   0-0 and 1-1 draws than two independent Poissons predict. `rho` nudges the
   probabilities of 0-0, 1-0, 0-1 and 1-1 to fix this.
2. Time decay (parameter `xi`). A 2016 result should matter less than a 2025
   one. We weight each match by exp(-xi * days_ago), so recent form dominates
   while older matches still contribute a little.

HOW WE FIT IT
-------------
We choose the parameter values that make the actual historical scorelines as
likely as possible — "maximum likelihood estimation". Concretely we minimise
the negative weighted log-likelihood using scipy's L-BFGS-B optimiser.

As a second, simpler, intuition-building rating we also compute ELO ratings
(the chess system, adapted for football). The web page shows both.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


# ---------------------------------------------------------------------------
# Time decay: half-life of one year. A match one year old counts for half as
# much as a match today; two years old, a quarter; and so on.
# xi is derived from the half-life:  exp(-xi * 365) = 0.5  ->  xi = ln2 / 365.
HALF_LIFE_DAYS = 365.0
XI = np.log(2) / HALF_LIFE_DAYS


class DixonColes:
    """A time-weighted Dixon-Coles Poisson model for football scores."""

    def __init__(self, xi: float = XI):
        self.xi = xi
        self.teams: list[str] = []
        self.attack: dict[str, float] = {}
        self.defence: dict[str, float] = {}
        self.home_adv: float = 0.0
        self.rho: float = 0.0

    # -- Dixon-Coles low-score correction ----------------------------------
    @staticmethod
    def _tau(hg, ag, lam, mu, rho):
        """Multiplier applied to the probability of the four lowest scorelines."""
        tau = np.ones_like(lam, dtype=float)
        tau = np.where((hg == 0) & (ag == 0), 1 - lam * mu * rho, tau)
        tau = np.where((hg == 0) & (ag == 1), 1 + lam * rho, tau)
        tau = np.where((hg == 1) & (ag == 0), 1 + mu * rho, tau)
        tau = np.where((hg == 1) & (ag == 1), 1 - rho, tau)
        return tau

    # -- Fitting -----------------------------------------------------------
    def fit(self, matches: pd.DataFrame) -> "DixonColes":
        """
        `matches` needs columns: home, away, home_goals, away_goals, date.
        The most recent match's date is treated as "today" for time-weighting.
        """
        df = matches.copy()
        df["date"] = pd.to_datetime(df["date"])
        self.teams = sorted(set(df["home"]) | set(df["away"]))
        index = {t: k for k, t in enumerate(self.teams)}
        n = len(self.teams)

        hi = df["home"].map(index).to_numpy()
        ai = df["away"].map(index).to_numpy()
        hg = df["home_goals"].to_numpy()
        ag = df["away_goals"].to_numpy()

        # Time weights: newest match -> weight 1, older -> exponentially smaller.
        today = df["date"].max()
        days_ago = (today - df["date"]).dt.days.to_numpy().astype(float)
        weights = np.exp(-self.xi * days_ago)

        # Parameter vector layout: [attack(n), defence(n), home_adv, rho]
        def unpack(p):
            return p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1]

        def neg_log_likelihood(p):
            attack, defence, home, rho = unpack(p)
            lam = np.exp(attack[hi] - defence[ai] + home)   # expected home goals
            mu = np.exp(attack[ai] - defence[hi])           # expected away goals
            tau = self._tau(hg, ag, lam, mu, rho)
            # log P(scoreline) = log tau + log Pois(hg|lam) + log Pois(ag|mu)
            ll = (np.log(np.clip(tau, 1e-10, None))
                  + poisson.logpmf(hg, lam)
                  + poisson.logpmf(ag, mu))
            # Identifiability: the average attack rating is pinned to 0 so the
            # scale is fixed. A quadratic penalty enforces it softly.
            penalty = 1e6 * attack.mean() ** 2
            return -np.sum(weights * ll) + penalty

        # Sensible starting point and light bounds (rho must stay small).
        x0 = np.concatenate([np.zeros(n), np.zeros(n), [0.25], [-0.05]])
        bounds = [(-3, 3)] * (2 * n) + [(-1, 1), (-0.2, 0.2)]

        res = minimize(
            neg_log_likelihood, x0, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 5000, "maxfun": 200000, "ftol": 1e-11,
                     "gtol": 1e-8},
        )

        attack, defence, home, rho = unpack(res.x)
        self.attack = dict(zip(self.teams, attack))
        self.defence = dict(zip(self.teams, defence))
        self.home_adv = float(home)
        self.rho = float(rho)
        self._converged = bool(res.success)
        return self

    def ensure_teams(self, teams: list[str],
                     force_baseline: list[str] | None = None) -> list[str]:
        """
        Guarantee every team in `teams` has a rating. Newly-promoted sides with
        no Premier League history get a 'promoted baseline' = the average of the
        six weakest teams the model knows about (roughly relegation-battle level,
        which is where promoted teams usually land).

        `force_baseline` teams are reset to that baseline even if they DO have
        history — used for promoted clubs whose only top-flight data is so old
        (e.g. Hull's last season was a decade ago) that time-decay has made it
        meaningless and left them with an unreliably-average rating.

        Returns the list of teams that were given the baseline, so callers can
        flag them.
        """
        force = set(force_baseline or [])
        # Baseline is computed from teams we actually trust (exclude the forced).
        known = [t for t in self.teams if t in self.attack and t not in force]
        weakest = sorted(known, key=lambda t: self.attack[t] + self.defence[t])[:6]
        base_atk = float(np.mean([self.attack[t] for t in weakest]))
        base_def = float(np.mean([self.defence[t] for t in weakest]))
        filled = []
        for t in teams:
            if t not in self.attack or t in force:
                self.attack[t] = base_atk
                self.defence[t] = base_def
                if t not in self.teams:
                    self.teams.append(t)
                filled.append(t)
        return filled

    def apply_adjustments(self, adjustments: dict[str, dict]) -> None:
        """
        Nudge the history-based ratings by expert-judgment deltas that capture
        this summer's transfer business — signings and departures the match data
        cannot possibly know about yet. `adjustments` maps team -> {"attack":..,
        "defence":..}. Everything else about the model is unchanged.
        """
        for t, adj in adjustments.items():
            if t in self.attack:
                self.attack[t] += float(adj.get("attack", 0.0))
                self.defence[t] += float(adj.get("defence", 0.0))

    # -- Using the fitted model -------------------------------------------
    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        """Expected (home goals, away goals) for a given fixture."""
        lam = np.exp(self.attack[home] - self.defence[away] + self.home_adv)
        mu = np.exp(self.attack[away] - self.defence[home])
        return float(lam), float(mu)

    def score_matrix(self, home: str, away: str, max_goals: int = 10) -> np.ndarray:
        """
        Full probability grid: entry [h, a] is P(home scores h, away scores a).
        Sum it different ways to get win/draw/loss and the most likely score.
        """
        lam, mu = self.expected_goals(home, away)
        h = np.arange(0, max_goals + 1)
        # Outer product of the two independent Poisson vectors...
        m = np.outer(poisson.pmf(h, lam), poisson.pmf(h, mu))
        # ...then apply the Dixon-Coles correction to the 2x2 low-score corner.
        m[0, 0] *= 1 - lam * mu * self.rho
        m[0, 1] *= 1 + lam * self.rho
        m[1, 0] *= 1 + mu * self.rho
        m[1, 1] *= 1 - self.rho
        return m / m.sum()

    def outcome_probabilities(self, home: str, away: str) -> dict:
        """Win/draw/loss probabilities and the single most likely scoreline."""
        m = self.score_matrix(home, away)
        p_home = float(np.tril(m, -1).sum())   # home goals > away goals
        p_away = float(np.triu(m, 1).sum())    # away goals > home goals
        p_draw = float(np.trace(m))            # equal
        hg, ag = np.unravel_index(np.argmax(m), m.shape)
        lam, mu = self.expected_goals(home, away)
        return {
            "p_home": p_home, "p_draw": p_draw, "p_away": p_away,
            "exp_home": lam, "exp_away": mu,
            "likely_score": f"{int(hg)}-{int(ag)}",
        }

    def ratings_table(self) -> pd.DataFrame:
        """One row per team: attack, defence, and an overall strength score."""
        rows = []
        for t in self.teams:
            a, d = self.attack[t], self.defence[t]
            rows.append({"team": t, "attack": a, "defence": d, "overall": a + d})
        return pd.DataFrame(rows).sort_values("overall", ascending=False)


# ---------------------------------------------------------------------------
# BONUS MODEL — ELO ratings
# ---------------------------------------------------------------------------
def compute_elo(matches: pd.DataFrame, k: float = 20.0, home_adv: float = 60.0,
                start: float = 1500.0, regression: float = 0.10) -> dict[str, float]:
    """
    ELO is the chess rating system. Everyone starts at 1500. After each match
    the winner takes points from the loser; how many depends on how surprising
    the result was (beating a much stronger team earns more).

    * k          : how fast ratings move after each game
    * home_adv   : rating points added to the home side when computing the
                   expected result (the home-field edge)
    * regression : between seasons we pull every rating 10% back toward 1500,
                   because squads change over the summer

    Returns the final rating for every team. It's a great, transparent sanity
    check against the Poisson model's attack/defence numbers.
    """
    df = matches.sort_values("date")
    rating: dict[str, float] = {}
    prev_season = None

    for _, row in df.iterrows():
        h, a = row["home"], row["away"]
        rating.setdefault(h, start)
        rating.setdefault(a, start)

        # New season -> regress everyone toward the mean.
        if prev_season is not None and row["season"] != prev_season:
            for t in rating:
                rating[t] = start + (rating[t] - start) * (1 - regression)
        prev_season = row["season"]

        # Expected score for the home team (a number between 0 and 1).
        exp_home = 1 / (1 + 10 ** (-((rating[h] + home_adv) - rating[a]) / 400))

        # Actual score: 1 win, 0.5 draw, 0 loss.
        if row["home_goals"] > row["away_goals"]:
            actual = 1.0
        elif row["home_goals"] == row["away_goals"]:
            actual = 0.5
        else:
            actual = 0.0

        change = k * (actual - exp_home)
        rating[h] += change
        rating[a] -= change

    return rating
