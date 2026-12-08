// ---------------------------------------------------------------------------
// Front-end logic. It fetches the two JSON files the Python pipeline produced
// (web/data/predictions.json and web/data/fixtures.json) and renders them.
// No frameworks, no build step — just the browser.
// ---------------------------------------------------------------------------

// A small, stable colour per team so bars/dots are recognisable at a glance.
function teamColor(name) {
  let h = 0;
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) % 360;
  return `hsl(${h}, 65%, 60%)`;
}

const state = { predictions: null, fixtures: null, week: 1 };

async function load() {
  try {
    const [p, f] = await Promise.all([
      fetch("data/predictions.json").then((r) => r.json()),
      fetch("data/fixtures.json").then((r) => r.json()),
    ]);
    state.predictions = p;
    state.fixtures = f;
    render();
  } catch (e) {
    document.getElementById("season-title").textContent =
      "Could not load data — run  python3 src/predict.py  first.";
    console.error(e);
  }
}

function render() {
  const { meta, title_race, predicted_table } = state.predictions;

  // Hero
  document.getElementById("season-title").textContent =
    `Premier League ${meta.season} — Season Forecast`;
  document.getElementById("meta-line").textContent =
    `${meta.n_sims.toLocaleString()} simulated seasons · trained on ${meta.matches_trained.toLocaleString()} matches ` +
    `over ${meta.seasons_trained} seasons · home advantage ×${meta.home_advantage} · generated ${meta.generated}`;

  const champ = title_race[0];
  document.getElementById("champion-card").innerHTML = `
    <span class="trophy">🏆</span>
    <div>
      <div class="label">Model's favourite</div>
      <div class="name">${champ.team}</div>
    </div>
    <div class="pct"><div class="label">wins the title in</div><b>${champ.champion_pct}%</b><div class="label">of simulations</div></div>`;

  renderTitleBars(title_race);
  renderTitleTable(title_race);
  renderPredictedTable(predicted_table);
  renderTransfers(title_race);
  renderHow(meta);
  renderWeek();
}

function renderTransfers(rows) {
  // Order teams by the size of their transfer nudge: upgrades first, then downgrades.
  const withT = rows.filter((r) => r.transfer);
  withT.sort((a, b) => netDelta(b.transfer) - netDelta(a.transfer));
  document.getElementById("transfers-list").innerHTML = withT
    .map((r) => {
      const t = r.transfer;
      const net = netDelta(t);
      const dir = net > 0.001 ? "up" : net < -0.001 ? "down" : "";
      const sign = net > 0 ? "+" : "";
      return `
      <div class="tcard ${dir}">
        <div class="thead">
          <span class="tname">${r.team}</span>
          <span class="grade">Window grade ${t.grade ?? "–"}</span>
          <span class="delta ${dir}">${sign}${net.toFixed(2)} rating</span>
        </div>
        <div class="io"><b class="in">IN</b> ${t.in || "—"} &nbsp;·&nbsp; <b class="out">OUT</b> ${t.out || "—"}</div>
        <div class="why">${t.why || ""}</div>
      </div>`;
    })
    .join("");
}

function netDelta(t) {
  return (t.attack || 0) + (t.defence || 0);
}

function renderTitleBars(rows) {
  const top = rows.filter((r) => r.champion_pct >= 0.1).slice(0, 10);
  const max = Math.max(...top.map((r) => r.champion_pct), 1);
  document.getElementById("title-bars").innerHTML = top
    .map(
      (r) => `
    <div class="bar-row">
      <div class="team" title="${r.team}">${r.team}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${(r.champion_pct / max) * 100}%"></div></div>
      <div class="val">${r.champion_pct}%</div>
    </div>`
    )
    .join("");
}

function renderTitleTable(rows) {
  const body = document.querySelector("#title-table tbody");
  body.innerHTML = rows
    .map(
      (r, i) => `
    <tr>
      <td class="pos">${i + 1}</td>
      <td class="l"><span class="team-cell"><span class="dot" style="background:${teamColor(r.team)}"></span>${r.team}</span></td>
      <td>${pill(r.champion_pct, "good")}</td>
      <td>${r.top4_pct}%</td>
      <td>${r.relegation_pct >= 15 ? pill(r.relegation_pct, "bad") : r.relegation_pct + "%"}</td>
      <td>${r.exp_points}</td>
      <td>${r.elo}</td>
    </tr>`
    )
    .join("");
}

function pill(v, cls) {
  return `<span class="pill ${cls}">${v}%</span>`;
}

function renderPredictedTable(rows) {
  const body = document.querySelector("#predicted-table tbody");
  body.innerHTML = rows
    .map((r, i) => {
      let cls = "";
      if (i === 4) cls = "rowline"; // Champions League line under top 4
      if (i === 17) cls = "rowline-releg"; // relegation line
      return `
    <tr class="${cls}">
      <td class="pos">${i + 1}</td>
      <td class="l"><span class="team-cell"><span class="dot" style="background:${teamColor(r.team)}"></span>${r.team}</span></td>
      <td><b>${r.exp_points}</b></td>
      <td>${r.attack ?? "—"}</td>
      <td>${r.defence ?? "—"}</td>
      <td>${r.elo}</td>
      <td>${r.champion_pct}%</td>
    </tr>`;
    })
    .join("");
}

// --- Fixtures ---------------------------------------------------------------
function renderWeek() {
  const weeks = state.fixtures.weeks;
  const wk = weeks[state.week - 1];
  document.getElementById("week-label").textContent = `Match Week ${state.week}`;
  document.getElementById("fixtures-list").innerHTML = wk.matches
    .map((m) => {
      const w = Math.round(m.p_home * 100);
      const d = Math.round(m.p_draw * 100);
      const l = Math.round(m.p_away * 100);
      return `
      <div class="fixture">
        <div class="fx-top">
          <div class="h">${m.home}</div>
          <div class="fx-score">${m.likely_score}</div>
          <div class="a">${m.away}</div>
        </div>
        <div class="wdl">
          <span class="w" style="width:${w}%"></span>
          <span class="d" style="width:${d}%"></span>
          <span class="l" style="width:${l}%"></span>
        </div>
        <div class="wdl-legend">
          <span class="w">${m.home} ${w}%</span>
          <span>Draw ${d}%</span>
          <span class="l">${l}% ${m.away}</span>
        </div>
      </div>`;
    })
    .join("");
}

function renderHow(meta) {
  const cards = [
    ["1 · The data", `We download 11 seasons of results (${meta.matches_trained.toLocaleString()} matches) from football-data.co.uk. Every row is one match: teams, final score, date.`],
    ["2 · Attack &amp; defence ratings", `A <b>Dixon-Coles Poisson model</b> learns an attack and a defence number for each team, plus a shared home advantage. Recent games count more (a 1-year half-life).`],
    ["3 · Expected goals", `For any fixture we compute expected goals <code>λ = exp(attack_home − defence_away + home)</code>, then the full grid of scoreline probabilities.`],
    ["4 · Simulate the season", `We play all 380 matches at random from those probabilities and build the final table — then repeat <b>${meta.n_sims.toLocaleString()} times</b>. How often a team finishes 1st is its title probability.`],
    ["5 · Summer transfers", `History can't know who was bought or sold this summer, so we hand-adjust each team's ratings from their 2026 window (see the <b>Transfers</b> tab). Losing Salah drags Liverpool down; a strengthened Arsenal squad and weakened rivals push the champions clear.`],
    ["6 · This forecast", `Home advantage came out at ×${meta.home_advantage} more goals. The model's favourite is <b>${meta.predicted_champion}</b>. ${meta.roster_note}`],
  ];
  document.getElementById("how-grid").innerHTML = cards
    .map(([h, p]) => `<div class="how-card"><h4>${h}</h4><p>${p}</p></div>`)
    .join("");
}

// --- Nav wiring -------------------------------------------------------------
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

document.getElementById("prev-week").addEventListener("click", () => {
  if (state.week > 1) { state.week--; renderWeek(); }
});
document.getElementById("next-week").addEventListener("click", () => {
  if (state.week < state.fixtures.weeks.length) { state.week++; renderWeek(); }
});

load();
