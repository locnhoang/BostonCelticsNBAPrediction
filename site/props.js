"use strict";

// Player Props (#/props), the player projections on a game page, and the props backtest on About.
// Loaded after home.js as a plain script, so it registers its view before main() runs.

const PROPS_PATH = "data/props.json";
const PROPS_BACKTEST_PATH = "data/props_backtest.json";

const MARKET_LABEL = {
  pts: "PTS", reb: "REB", ast: "AST", fg3m: "3PM", stl: "STL", blk: "BLK",
  pts_reb: "PTS+REB", pts_ast: "PTS+AST", ast_reb: "AST+REB", pra: "PRA",
};
const marketLabel = (m) => MARKET_LABEL[m] ?? m.toUpperCase();

// Game-page projection columns: [stat key, header].
const PROJ_COLS = [["pts", "PTS"], ["reb", "REB"], ["ast", "AST"], ["fg3m", "3PM"], ["stl", "STL"], ["blk", "BLK"], ["pra", "PRA"]];

const PROPS_COPY = {
  disclaimer: "Model experiment, not betting advice. 21+. Please gamble responsibly.",
  noLines: "No prop lines available yet. Picks appear once DraftKings posts them.",
  noPicks: "No prop clears the model's minimum edge tonight.",
};

// "+5.8" / "-1.2"; never "-0.0".
function signedUnits(u, digits) {
  const r = Number(u.toFixed(digits));
  return `${r < 0 ? "-" : "+"}${Math.abs(r).toFixed(digits)}`;
}

const americanOdds = (o) => (o > 0 ? `+${o}` : String(o));

// "5:02 PM" in the visitor's time zone, or null for a missing or unreadable time.
function clockTime(iso) {
  const d = iso ? new Date(iso) : null;
  if (!d || Number.isNaN(d.getTime())) return null;
  return d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
}

function recordBanner(rec) {
  return el(
    "div",
    { class: "props-record" },
    el("div", { class: "props-record-line" }, `Record: ${rec.wins}-${rec.losses}-${rec.pushes} · ${signedUnits(rec.units, 1)} units`),
    el("div", { class: "muted props-record-since" }, `since ${shortDate(rec.since)}`),
  );
}

function pickItem(p, i) {
  const where = p.home ? "vs" : "@";
  const edge = Math.round(p.edge * 100);
  return el(
    "li",
    { class: "prop-pick" },
    el("span", { class: "prop-rank" }, String(i + 1)),
    el(
      "div",
      { class: "prop-body" },
      el(
        "div",
        { class: "prop-main" },
        el("span", { class: "prop-player" }, el("b", {}, p.player_name), ` (${p.team}) ${where} ${p.opp}`),
        el("span", { class: "prop-bet" }, `${p.side.toUpperCase()} ${p.line} ${marketLabel(p.market)}`),
        el("span", { class: "prop-odds" }, americanOdds(p.odds)),
      ),
      el(
        "div",
        { class: "prop-nums" },
        `proj ${p.proj.toFixed(1)} · ${pct(p.p_model)} vs ${pct(p.p_implied)} · edge ${edge < 0 ? "-" : "+"}${Math.abs(edge)}`,
      ),
      p.why?.length ? el("div", { class: "prop-why muted" }, `Why: ${p.why.join(" · ")}`) : "",
    ),
  );
}

// ✓ / ✗ as on Home; push, void and not-yet-graded in words.
function propResult(p) {
  if (p.result === "win") return resultMark(true);
  if (p.result === "loss") return resultMark(false);
  return el("span", { class: "muted" }, p.result ?? "pending");
}

function yesterdayItem(p) {
  const actual = p.actual == null ? "" : ` · actual ${p.actual}`;
  return el(
    "li",
    { class: "prop-graded" },
    propResult(p),
    el(
      "span",
      {},
      el("b", {}, p.player_name),
      ` (${p.team}) ${p.side.toUpperCase()} ${p.line} ${marketLabel(p.market)} ${americanOdds(p.odds)}`,
      el("span", { class: "muted" }, actual),
    ),
  );
}

function renderPropsBody(props, view) {
  const title = el(
    "div",
    { class: "props-title" },
    el("h1", { class: "view-title" }, `Player Props · ${dayLabel(props.date)}`),
    recordBanner(props.record),
  );
  const notes = [el("p", { class: "muted props-note" }, PROPS_COPY.disclaimer)];
  const asOf = clockTime(props.lines_as_of);
  if (props.available && asOf) notes.push(el("p", { class: "muted props-note" }, `Lines: DraftKings via ESPN, as of ${asOf}.`));

  const tonight = el("section", { id: "props-picks", "aria-label": "Picks" });
  if (!props.available) tonight.append(el("p", { class: "muted props-empty" }, PROPS_COPY.noLines));
  else if (!props.picks.length) tonight.append(el("p", { class: "muted props-empty" }, PROPS_COPY.noPicks));
  else tonight.append(el("ol", { class: "prop-list" }, ...props.picks.map(pickItem)));

  const parts = [title, ...notes, tonight];
  const y = props.yesterday;
  if (y?.picks.length) {
    parts.push(
      el(
        "section",
        { id: "props-yesterday", "aria-labelledby": "h-props-yesterday" },
        el("h2", { id: "h-props-yesterday", class: "slate-head" }, `Yesterday · ${y.wins}-${y.losses}-${y.pushes} (${signedUnits(y.units, 2)})`),
        el("ul", { class: "prop-graded-list" }, ...y.picks.map(yesterdayItem)),
      ),
    );
  }
  view.replaceChildren(...parts);
}

async function renderProps() {
  const view = document.getElementById("view-props");
  let props;
  try {
    props = await loadJson(PROPS_PATH);
  } catch (err) {
    console.error("Could not load the props", err);
    view.replaceChildren(
      el("h1", { class: "view-title" }, "Player Props"),
      el("p", { class: "muted props-note" }, PROPS_COPY.disclaimer),
      el("p", { class: "muted" }, PROPS_COPY.noLines),
    );
    return;
  }
  renderPropsBody(props, view);
}

// ---------------------------------------------------------------------------
// Game page: one projections table per team. Stays empty without props.json or a projection for the game.

function projCell(s) {
  if (!s) return "—";
  const mean = el("span", {}, s.mean.toFixed(1));
  return s.line == null ? mean : el("span", { class: "proj-cell" }, mean, el("span", { class: "proj-line muted" }, `line ${s.line}`));
}

const PROJ_MIN_MINUTES = 10; // the game page lists rotation players only

function projTable(abbr, players) {
  const rows = players
    .filter((p) => p.team === abbr && p.min >= PROJ_MIN_MINUTES)
    .sort((a, b) => b.min - a.min)
    .map((p) => {
      const pra = p.stats.pra ?? null;
      return [
        el("span", { class: "proj-name" }, p.name, p.dtd ? el("span", { class: "chip chip-dtd", title: "Day-To-Day" }, "DTD") : ""),
        p.min.toFixed(1),
        ...PROJ_COLS.map(([k]) => projCell(k === "pra" ? pra : p.stats[k])),
      ];
    });
  return el(
    "div",
    { class: "proj-team" },
    el("h4", { class: "team" }, teamMark(abbr, 24), el("span", {}, teamName(abbr))),
    rows.length
      ? el("div", { class: "table-wrap" }, table(["Player", "MIN", ...PROJ_COLS.map(([, h]) => h)], rows))
      : el("p", { class: "muted" }, "No projections for this team."),
  );
}

async function renderGameProjections(gameId, container) {
  let props;
  try {
    props = await loadJson(PROPS_PATH);
  } catch (err) {
    console.error("Could not load the props", err);
    container.replaceChildren();
    container.hidden = true;
    return;
  }
  const proj = Array.isArray(props.projections)
    ? props.projections.find((p) => p && p.game_id === gameId)
    : null;
  if (!container.isConnected || !proj || !Array.isArray(proj.players) || !proj.players.length) {
    container.replaceChildren();
    container.hidden = true;
    return;
  }
  container.hidden = false;
  guarded("player projections", container.id, () =>
    container.replaceChildren(
      el("h2", {}, "Player projections"),
      el("p", { class: "subtitle" }, "Projected minutes and the model's mean for each stat. A DraftKings line is shown under the number where one exists."),
      projTable(proj.away, proj.players),
      projTable(proj.home, proj.players),
    ),
  );
}

// ---------------------------------------------------------------------------
// About: the props backtest. The section stays hidden if the file does not load.

function propsCalChart(t, series) {
  const marks = [Plot.line([[0, 0], [1, 1]], { stroke: t.rule })];
  for (const s of series) {
    marks.push(Plot.dot(s.bins, { x: "predicted", y: "observed", r: 5, fill: s.color, stroke: t.surface, strokeWidth: 2 }));
  }
  const all = series.flatMap((s) => s.bins.map((d) => ({ ...d, label: s.label })));
  marks.push(
    Plot.tip(all, Plot.pointer({
      x: "predicted",
      y: "observed",
      title: (d) => `${d.label}\nPredicted ${pct1(d.predicted)}\nActual ${pct1(d.observed)}\n${d.n.toLocaleString()} player-games`,
    })),
  );
  return Plot.plot({
    width: 380,
    height: 380,
    marginLeft: 44,
    style: plotStyle(t),
    x: { domain: [0, 1], label: "Predicted chance of the over", tickFormat: "%", grid: true },
    y: { domain: [0, 1], label: "Actual over rate", tickFormat: "%", grid: true },
    marks,
  });
}

const seasonLabel = (s) => `${s}-${String(s + 1).slice(2)}`;
const seasonSpan = (list) => (list.length === 1 ? seasonLabel(list[0]) : `${seasonLabel(list[0])} to ${seasonLabel(list.at(-1))}`);

function drawPropsMae(bt) {
  document.getElementById("props-note").textContent = bt.note;
  const markets = Object.keys(MARKET_LABEL).filter((m) => m in bt.mae);
  const offered = new Set(bt.enabled_markets);
  document.getElementById("props-mae").replaceChildren(
    table(
      ["Market", "Model", "Last-10 baseline", "Season baseline", "Offered"],
      markets.map((m) => {
        const r = bt.mae[m];
        return [marketLabel(m), r.model.toFixed(3), r.last10.toFixed(3), r.season.toFixed(3), offered.has(m) ? "✓" : "—"];
      }),
    ),
  );
  document.getElementById("props-mae-sub").textContent =
    `Mean absolute error per player-game, walk-forward over ${seasonSpan(bt.test_seasons)} (lower is better). A market is offered only when the model beats both baselines.`;
  document.getElementById("props-rate-models").textContent =
    `Rate models: ${Object.entries(bt.rate_models).map(([s, k]) => `${s} ${k}`).join(" · ")}`;
}

function drawPropsCalibration(bt, t) {
  const charts = [
    el(
      "figure",
      { class: "props-cal-fig" },
      propsCalChart(t, [{ bins: bt.calibration, color: t.accent, label: "All test seasons" }]),
      el("figcaption", { class: "muted" }, `Base stats pooled, ${seasonSpan(bt.test_seasons)}, before calibration.`),
    ),
  ];
  const h = bt.calibration_holdout;
  if (h) {
    charts.push(
      el(
        "figure",
        { class: "props-cal-fig" },
        propsCalChart(t, [
          { bins: h.before, color: t.neutral, label: "Before calibration" },
          { bins: h.after, color: t.accent, label: "After calibration" },
        ]),
        el(
          "figcaption",
          { class: "muted" },
          el("span", { class: "key", style: `background:${t.neutral}` }),
          " before · ",
          el("span", { class: "key", style: `background:${t.accent}` }),
          ` after calibration. Fit on ${seasonSpan(h.fit_seasons)}, scored on ${seasonSpan(h.eval_seasons)}.`,
        ),
      ),
    );
  }
  document.getElementById("chart-props-calibration").replaceChildren(...charts);
  const tables = [
    table(
      ["Bucket", "Predicted", "Actual", "Player-games"],
      bt.calibration.map((d) => [`${pct(d.bin_lo)}–${pct(d.bin_hi)}`, pct1(d.predicted), pct1(d.observed), d.n.toLocaleString()]),
    ),
  ];
  if (h) {
    const ms = Object.keys(MARKET_LABEL).filter((m) => m in h.error);
    tables.push(
      el("p", { class: "subtitle" }, `Held-out calibration error by market (${seasonSpan(h.eval_seasons)}).`),
      table(["Market", "Before", "After"], ms.map((m) => [marketLabel(m), h.error[m].before.toFixed(3), h.error[m].after.toFixed(3)])),
    );
  }
  document.getElementById("table-props-calibration").replaceChildren(...tables);
}

async function renderPropsBacktest(t) {
  const section = document.getElementById("props-backtest");
  let bt;
  try {
    bt = await loadJson(PROPS_BACKTEST_PATH);
  } catch (err) {
    console.error("Could not load the props backtest", err);
    section.hidden = true;
    return;
  }
  section.hidden = false;
  guarded("props backtest", "props-mae", () => drawPropsMae(bt));
  guarded("props calibration", "chart-props-calibration", () => drawPropsCalibration(bt, t));
}

registerView("props", renderProps);
