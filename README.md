# ⚽ Premier League Predictor

A from-scratch machine-learning system that predicts the winner of the upcoming
Premier League season, plus a web interface to explore the forecasts match by
match. It is built to be **read and understood** — every file is heavily
commented and this README teaches the ideas behind it.

**Current forecast (2026/27):** **Arsenal 66.6%** to retain the title, ahead of
**Man City 28.1%**. Everyone else is a long shot after a brutal summer for the
chasing pack — Liverpool sold Salah, City lost their defensive spine, Newcastle
were gutted. This forecast uses the **real 2026/27 roster** (Coventry, Ipswich &
Hull up; Wolves, Burnley & West Ham down) and **hand-coded summer-2026 transfer
adjustments** — see the *Transfers* tab and `config/adjustments.json`.

---

## Quickstart

```bash
# 1. (optional) install the three libraries — you likely already have them
pip3 install -r requirements.txt

# 2. download 11 seasons of match data (~2 MB)
python3 src/download_data.py

# 3. fit the model + run 10,000 simulated seasons (~40 s)
python3 src/predict.py

# 4. view the web interface
python3 web/serve.py       # then open http://localhost:5173
```

Steps 2–3 write JSON into `web/data/`; step 4 serves the site that reads it.

---

## What "predicting the league" actually means

You **cannot** know who will win — football is genuinely random. What you *can*
do is estimate a **probability** for each team. Our claim is not "Man City will
win"; it's "if this season were played 10,000 times, Man City would finish top
in about 46% of them." That honest, probabilistic framing is what every serious
forecaster (FiveThirtyEight, Opta, betting markets) uses.

We get there in four moves:

1. **Rate every team** at attacking and defending, from history.
2. **Turn ratings into match probabilities** (who beats whom, and by how much).
3. **Simulate the whole 380-game season** thousands of times.
4. **Count** how often each team finishes first.

---

## The pipeline, stage by stage

The code mirrors these stages one-to-one, so you can read a file per idea.

### Stage 1 — Data  ·  `src/download_data.py`

Every model needs history to learn from. We pull the free CSVs from
**football-data.co.uk**, one per season. Each row is a match: date, both teams,
the final score, plus shots and bookmaker odds. We keep 11 completed seasons
(2015/16 → 2025/26 = **4,180 matches**), validate that each is a real 380-game,
20-team top-flight season, and save one tidy `data/matches.csv`.

> **Teaching point — garbage in, garbage out.** The single biggest lever on a
> model's quality is clean, relevant data. Notice the validation step that
> throws away a season whose file turned out to be a different league. Half of
> real ML work is this kind of janitorial care.

### Stage 2 — The model  ·  `src/model.py`

We want two numbers per team — an **attack** rating and a **defence** rating —
and one **home-advantage** number shared by everyone. From those, the expected
goals in any fixture are:

```
expected home goals  λ = exp( attack_home − defence_away + home_advantage )
expected away goals  μ = exp( attack_away − defence_home )
```

Goals are then modelled as a **Poisson distribution** — the standard
distribution for "how many rare events happen in a fixed window", which is
exactly what goals in 90 minutes are. Knowing λ and μ, we can compute the
probability of *any* scoreline, and adding those up gives win / draw / loss
probabilities.

This is the **Dixon–Coles model** (1997), the foundation of modern football
forecasting. It adds two refinements over plain Poisson:

- **`rho` — a low-score correction.** Real football has slightly more 0-0 and
  1-1 draws than two independent Poissons predict. `rho` nudges those exact
  scores. Our fitted value is `-0.081`.
- **`xi` — time decay.** A 2016 result shouldn't count as much as a 2025 one.
  Every match is weighted by `exp(-xi · days_ago)`, tuned to a **one-year
  half-life** (a game 12 months old counts half as much as today's).

**How the ratings are found — maximum likelihood.** We search for the attack/
defence/home/rho values that make the *actual* historical scorelines as
probable as possible. `scipy.optimize.minimize` (the L-BFGS-B algorithm) does
the searching. This "pick the parameters that best explain what we saw" recipe
is the beating heart of most of statistics and ML.

The file also computes **ELO ratings** (the chess system, adapted for football)
as a simple, transparent second opinion shown on the website.

### Stage 3 — Simulation  ·  `src/simulate.py`

One match's probabilities don't tell you who wins a 38-game marathon — small
edges compound and luck intervenes. So we use a **Monte Carlo simulation**:

1. Build the fixture list (every team plays every other twice → 380 games).
2. For each game, draw a random scoreline from its Poisson distribution.
3. Add up points (3 for a win, 1 for a draw), build the final table.
4. Do that for the whole season, then **repeat 10,000 times**.

A team's **title probability** is simply the fraction of those 10,000 seasons it
finished first. Same idea gives top-4 (Champions League) and bottom-3
(relegation) odds. The simulation is vectorised with numpy so all 3.8 million
simulated matches run in well under a minute.

### Stage 4 — Orchestration  ·  `src/predict.py`

Glues it together: fit the model, pick the 20-team roster, run the simulation,
build a 38-week fixture calendar with a forecast per game, and write two files:

- `web/data/predictions.json` — ratings + title/top-4/relegation probabilities.
- `web/data/fixtures.json` — every fixture's win/draw/loss odds and likely score.

### Stage 5 — Web interface  ·  `web/`

A dependency-free site (plain HTML/CSS/JS) that reads those JSON files:

- **Title Race** — bar chart of championship odds + a full probability table.
- **Predicted Table** — the expected final standings with each team's attack,
  defence and ELO ratings.
- **Match Forecasts** — browse all 38 match weeks; each game shows a win/draw/
  loss bar and the single most likely scoreline.
- **How It Works** — the method, in plain language, generated from the results.

---

## Every technology used, and what it did

| Technology | Role in this project |
|---|---|
| **Python** | The whole modelling pipeline. The default language for data/ML because of its libraries and readability. |
| **pandas** | Loading, cleaning and joining the season CSVs. A `DataFrame` is a spreadsheet you can program. |
| **numpy** | Fast array maths. The model's parameters and the 3.8M-match simulation live in numpy arrays, which run C-speed loops for you. |
| **scipy.optimize** | `minimize` (L-BFGS-B) does the maximum-likelihood fit — the "learning" step that finds the best attack/defence numbers. |
| **scipy.stats.poisson** | The Poisson probability distribution: turns expected goals into scoreline probabilities. |
| **Monte Carlo method** | Answers "who wins the league?" by random sampling instead of intractable exact maths. |
| **Dixon–Coles model** | The specific, football-tuned statistical model at the core. |
| **ELO** | A simple, transparent rating system used as a sanity check. |
| **HTML / CSS / JavaScript** | The web interface — no framework, no build step, runs in any browser. |
| **`fetch` + JSON** | How the browser loads the Python-generated forecasts. JSON is the universal data-interchange format between a backend and a frontend. |
| **Python `http.server`** | A one-line static web server (`web/serve.py`) to view the site locally. |

---

## Build your own — the mental checklist

If you wanted to recreate this from a blank folder:

1. **Find data.** Anything with one row per event and an outcome. Sports
   results, but also sales, weather, elections. Clean it ruthlessly.
2. **Pick a target.** Here: goals per team per match. Be specific.
3. **Choose a model that matches the data's shape.** Counts → Poisson.
   Yes/no → logistic regression. Continuous → linear regression. Don't reach
   for a neural network until a simple model has failed you.
4. **Fit it** by maximum likelihood / least squares — let an optimiser find the
   parameters that best explain history.
5. **Simulate forward** if the question is about a season/tournament, not a
   single event. Monte Carlo turns per-event probabilities into
   end-of-competition odds.
6. **Show it honestly.** Probabilities, not certainties. A good interface makes
   the uncertainty legible.

---

## How to make it better (roadmap)

The current model is deliberately simple so it's teachable. Real accuracy gains,
roughly in order of bang-for-buck:

1. ✅ **Real roster + transfers (done).** `config/roster.json` sets the true
   2026/27 line-up (promoted sides get a "relegation-battle" baseline), and
   `config/adjustments.json` nudges each team's ratings for their summer-2026
   business. Both were researched from live sources and are easy to edit and
   re-run. *Refinement:* the transfer nudges are expert judgment — you could
   derive them automatically from player-level ratings (e.g. FBref/Transfermarkt
   value) instead of by hand.
2. **Add expected goals (xG)** instead of, or alongside, actual goals. xG
   measures chance *quality* and is less noisy than the scoreline — it usually
   improves forecasts noticeably. football-data.co.uk carries shots; richer xG
   feeds (Understat, FBref) carry the real thing.
3. **Model attack/defence as time-varying** (a state-space / Kalman approach)
   rather than one fixed rating per team over the window.
4. **Include transfers, injuries and squad value** — the model currently can't
   know a club sold its striker or that a key player is out.
5. **Account for European/cup fixture congestion**, which drags on league form.
6. **Blend models.** Average the Poisson model, ELO, and the bookmakers' implied
   odds — ensembles beat any single model surprisingly often.
7. **Back-test properly.** Re-fit using only data available before each past
   season and score the predictions (log-loss / Brier score / RPS). This is how
   you *prove* a change helped instead of guessing.
8. **Auto-update.** A scheduled job that re-downloads results weekly and
   re-runs the forecast keeps it live all season.

---

## Project layout

```
prem-predictor/
├── README.md                 ← you are here
├── requirements.txt
├── data/
│   └── matches.csv           ← generated by download_data.py
├── config/
│   ├── roster.json           ← the real 2026/27 twenty teams (+ promoted list)
│   ├── roster.example.json   ← template if you want to start over
│   └── adjustments.json      ← per-team summer-2026 transfer rating nudges
├── src/
│   ├── download_data.py      ← Stage 1: get + clean the data
│   ├── model.py              ← Stage 2: Dixon-Coles model + ELO
│   ├── simulate.py           ← Stage 3: Monte Carlo season simulation
│   └── predict.py            ← Stage 4: orchestrates + writes JSON
└── web/
    ├── index.html            ← Stage 5: the interface
    ├── styles.css
    ├── app.js
    ├── serve.py              ← tiny local web server
    └── data/                 ← generated JSON the site reads
```

---

## A note on honesty

These are probabilistic forecasts from historical scorelines. They know nothing
about this summer's transfers, a manager's sacking, or a striker's hamstring.
Treat them as an informed baseline — the same one bookmakers start from before
they add the human news — not a crystal ball. That gap between "what the numbers
say" and "what actually happens" is exactly what makes football worth watching.

*Data: football-data.co.uk. Not affiliated with the Premier League.*
