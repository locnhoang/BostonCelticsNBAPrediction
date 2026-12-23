"use strict";

// Nickname and primary color per team; the color backs the badge shown if a logo fails to load.
const TEAMS = {
  ATL: ["Hawks", "#E03A3E"], BKN: ["Nets", "#000000"], BOS: ["Celtics", "#007A33"], CHA: ["Hornets", "#1D1160"],
  CHI: ["Bulls", "#CE1141"], CLE: ["Cavaliers", "#860038"], DAL: ["Mavericks", "#00538C"], DEN: ["Nuggets", "#0E2240"],
  DET: ["Pistons", "#C8102E"], GSW: ["Warriors", "#1D428A"], HOU: ["Rockets", "#CE1141"], IND: ["Pacers", "#002D62"],
  LAC: ["Clippers", "#C8102E"], LAL: ["Lakers", "#552583"], MEM: ["Grizzlies", "#5D76A9"], MIA: ["Heat", "#98002E"],
  MIL: ["Bucks", "#00471B"], MIN: ["Timberwolves", "#0C2340"], NOP: ["Pelicans", "#0C2340"], NYK: ["Knicks", "#006BB6"],
  OKC: ["Thunder", "#007AC1"], ORL: ["Magic", "#0077C0"], PHI: ["76ers", "#006BB6"], PHX: ["Suns", "#1D1160"],
  POR: ["Trail Blazers", "#E03A3E"], SAC: ["Kings", "#5A2D81"], SAS: ["Spurs", "#000000"], TOR: ["Raptors", "#CE1141"],
  UTA: ["Jazz", "#002B5C"], WAS: ["Wizards", "#002B5C"],
};
const teamName = (abbr) => TEAMS[abbr]?.[0] ?? abbr;

// The place name each team goes by ("Boston" in "Boston Celtics").
const CITY = {
  ATL: "Atlanta", BKN: "Brooklyn", BOS: "Boston", CHA: "Charlotte", CHI: "Chicago", CLE: "Cleveland", DAL: "Dallas",
  DEN: "Denver", DET: "Detroit", GSW: "Golden State", HOU: "Houston", IND: "Indiana", LAC: "LA", LAL: "Los Angeles",
  MEM: "Memphis", MIA: "Miami", MIL: "Milwaukee", MIN: "Minnesota", NOP: "New Orleans", NYK: "New York",
  OKC: "Oklahoma City", ORL: "Orlando", PHI: "Philadelphia", PHX: "Phoenix", POR: "Portland", SAC: "Sacramento",
  SAS: "San Antonio", TOR: "Toronto", UTA: "Utah", WAS: "Washington",
};
const cityName = (abbr) => CITY[abbr] ?? abbr;

const EAST = ["ATL", "BKN", "BOS", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"];
const CONFERENCE_OF = Object.fromEntries(Object.keys(TEAMS).map((abbr) => [abbr, EAST.includes(abbr) ? "East" : "West"]));
const CONFERENCE_LONG = { East: "Eastern", West: "Western" };

const pct = (p) => (p == null ? "—" : `${Math.round(p * 100)}%`);
const pct1 = (p) => `${(p * 100).toFixed(1)}%`;
const signed = (m) => (m > 0 ? `+${m.toFixed(1)}` : m.toFixed(1));
// "Cavaliers'" but "Boston's".
const possessive = (name) => (name.endsWith("s") ? `${name}'` : `${name}'s`);
const ord = (n) => {
  const s = ["th", "st", "nd", "rd"];
  const v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
};
const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "style") node.style.cssText = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
}

function teamMark(abbr, size = 20) {
  const badge = () =>
    el(
      "span",
      {
        class: "badge",
        style: `background:${TEAMS[abbr]?.[1] ?? "#555555"};width:${size}px;height:${size}px;font-size:${Math.max(8, Math.round(size * 0.3))}px`,
        "aria-hidden": "true",
      },
      abbr,
    );
  const img = el("img", { class: "logo", src: `logos/${abbr}.png`, alt: "", width: size, height: size });
  img.addEventListener("error", () => img.replaceWith(badge()), { once: true });
  return img;
}

const teamLabel = (abbr, size = 20) => el("span", { class: "team" }, teamMark(abbr, size), el("span", {}, abbr));

function table(headers, rows, { highlighted = [], secondary = [] } = {}) {
  const cls = (j) => (secondary.includes(j) ? { class: "secondary" } : {});
  return el(
    "table",
    {},
    el("thead", {}, el("tr", {}, ...headers.map((h, j) => el("th", cls(j), h)))),
    el(
      "tbody",
      {},
      ...rows.map((cells, i) =>
        el("tr", highlighted[i] ? { class: "highlight" } : {}, ...cells.map((c, j) => el("td", cls(j), c))),
      ),
    ),
  );
}

function theme() {
  return {
    accent: token("--accent"),
    neutral: token("--neutral-bar"),
    surface: token("--surface"),
    ink: token("--text-secondary"),
    rule: token("--axis"),
  };
}

function plotStyle(t) {
  return { background: t.surface, color: t.ink, fontSize: "12px", fontFamily: "inherit" };
}

const nextGame = (pred) => pred.games.find((g) => !g.completed) ?? null;

function followButton(team) {
  const btn = el("button", { id: "hdr-follow", class: "follow", type: "button" });
  const paint = () => {
    const on = followed().includes(team);
    btn.textContent = on ? "★ Following" : "☆ Follow";
    btn.setAttribute("aria-pressed", String(on));
  };
  btn.addEventListener("click", () => {
    const mine = followed();
    setFollowed(mine.includes(team) ? mine.filter((a) => a !== team) : [...mine, team]);
    paint();
  });
  paint();
  return btn;
}

function renderHeader(pred) {
  const team = pred.team_summary.team;
  document.getElementById("hdr-logo").replaceChildren(teamMark(team, 64));
  document.getElementById("hdr-title").textContent = `${cityName(team)} ${teamName(team)} ${pred.season}`;
  document.getElementById("hdr-follow").replaceWith(followButton(team));
  const c = pred.team_context[team];
  if (!c) {
    document.getElementById("hdr-meta").textContent = "";
    return;
  }
  const started = c.wins + c.losses > 0;
  document.getElementById("hdr-meta").textContent = started
    ? `${c.wins}-${c.losses} · ${ord(c.conf_rank)} in the ${CONFERENCE_OF[team]}`
    : `${c.wins}-${c.losses}`;
}

function renderNextGame(pred, t) {
  const card = document.getElementById("next-card");
  const g = nextGame(pred);
  const team = pred.team_summary.team;
  if (!g) {
    card.replaceChildren(el("p", { class: "muted" }, "Regular season complete."));
    document.getElementById("injury-panel").replaceChildren();
    renderDrivers(null, t, cityName(team));
    return;
  }
  const ctx = pred.team_context;
  const side = (abbr) =>
    el(
      "div",
      { class: "side" },
      teamMark(abbr, 56),
      el("div", { class: "side-name" }, teamName(abbr)),
      el("div", { class: "side-rec" }, ctx[abbr] ? `${ctx[abbr].wins}-${ctx[abbr].losses}` : ""),
    );
  const [away, home] = g.home ? [g.opponent, team] : [team, g.opponent];
  const when = new Date(`${g.date}T12:00:00Z`).toLocaleDateString(undefined, {
    weekday: "short", month: "short", day: "numeric", timeZone: "UTC",
  });
  const opp = ctx[g.opponent];
  card.replaceChildren(
    el("div", { class: "matchup" }, side(away), el("div", { class: "at", "aria-hidden": "true" }, "@"), side(home)),
    el("div", { class: "next-meta" }, `${when} · ${g.home ? "Home" : "Away"}${g.b2b ? " · Back-to-back" : ""}`),
    el(
      "div",
      { class: "next-prob" },
      el("span", { class: "big" }, pct(g.win_prob)),
      el("span", { class: "sub" }, `${teamName(team)} win chance · projected margin ${signed(g.pred_margin)}`),
    ),
    el(
      "p",
      { class: "muted next-opp" },
      !opp
        ? teamName(g.opponent)
        : opp.wins + opp.losses === 0
          ? `${teamName(g.opponent)}: ${opp.wins}-${opp.losses}`
          : `${teamName(g.opponent)}: ${opp.wins}-${opp.losses}, net rating ${ord(opp.net_rank)} of 30, last 10 ${opp.last10}`,
    ),
  );
  // Drivers are stored from this team's side; the chart names the city, as in "Boston's projected margin".
  renderDrivers(g, t, cityName(team));
  guarded("injury report", "injury-panel", () => renderInjuries(pred, g));
}

const STATUS_CLASS = { Out: "out", "Day-To-Day": "dtd" };

function playerRow(p) {
  let tag = "";
  if (p.status === "Out") tag = p.return_date ? `back ~${p.return_date}` : "";
  else tag = `~${Math.round((p.p_out ?? 0) * 100)}% out`;
  return el(
    "li",
    { class: "player" },
    el(
      "div",
      { class: "prow" },
      el("span", { class: `chip chip-${STATUS_CLASS[p.status]}` }, p.status),
      el("span", { class: "pname" }, p.name),
      tag ? el("span", { class: "ptag muted" }, tag) : "",
    ),
    p.status === "Out" && p.comment ? el("div", { class: "pcomment muted" }, p.comment) : "",
  );
}

// One team's injury list, collapsed behind a toggle. Ids are unique so several columns can share a page.
let rosterSeq = 0;
function rosterColumn(abbr, players) {
  const byMinutes = (x, y) => (y.expected_minutes ?? 0) - (x.expected_minutes ?? 0);
  const listed = [
    ...players.filter((p) => p.status === "Out").sort(byMinutes),
    ...players.filter((p) => p.status === "Day-To-Day").sort(byMinutes),
  ];
  const col = el("div", { class: "inj-col" }, el("h4", { class: "team" }, teamMark(abbr, 24), el("span", {}, teamName(abbr))));
  if (!listed.length) {
    col.append(el("p", { class: "muted" }, "No injuries reported."));
    return col;
  }
  const list = el("ul", { class: "players", hidden: "" }, ...listed.map(playerRow));
  list.id = `inj-list-${abbr}-${++rosterSeq}`;
  const label = `Injury report (${listed.length})`;
  const btn = el("button", { class: "inj-toggle", type: "button", "aria-expanded": "false", "aria-controls": list.id }, `▸ ${label}`);
  btn.addEventListener("click", () => {
    list.hidden = !list.hidden;
    btn.setAttribute("aria-expanded", String(!list.hidden));
    btn.textContent = `${list.hidden ? "▸" : "▾"} ${label}`;
  });
  col.append(btn, list);
  return col;
}

// The source line under an injury report.
function injurySource(available, asOfIso) {
  if (!available) return "Injury report unavailable — prediction uses each team's usual availability.";
  const asOf = asOfIso ? new Date(asOfIso) : null;
  return asOf && !Number.isNaN(asOf.getTime())
    ? `Injury report as of ${asOf.toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })} (ESPN)`
    : "Injury report time unknown (ESPN)";
}

function renderInjuries(pred, g) {
  const box = document.getElementById("injury-panel");
  const rep = pred.injury_report;
  if (!rep) {
    box.replaceChildren();
    return;
  }
  const parts = [el("h3", {}, "Injury report")];
  if (rep.available && g.win_prob_healthy != null && Math.round(g.win_prob * 100) !== Math.round(g.win_prob_healthy * 100)) {
    parts.push(el("p", { class: "inj-line" }, `${pct(g.win_prob_healthy)} healthy roster → ${pct(g.win_prob)} after the injury report`));
  }
  const teams = Object.entries(rep.teams ?? {});
  if (teams.length) parts.push(el("div", { class: "inj-cols" }, ...teams.map(([abbr, players]) => rosterColumn(abbr, players))));
  parts.push(el("p", { class: "muted" }, injurySource(rep.available, rep.as_of)));
  box.replaceChildren(...parts);
}

// The "why" chart for one game. `g.drivers` must already be signed for `sideName`'s side.
// It fills `wrap` (default #drivers-wrap), which must be attached and visible so the chart can size itself.
function renderDrivers(g, t, sideName, wrap = document.getElementById("drivers-wrap")) {
  if (!wrap) return;
  if (!g || !g.drivers) {
    wrap.hidden = true;
    wrap.replaceChildren();
    return;
  }
  wrap.hidden = false;
  const box = el("div", { class: "chart" });
  const tableBox = el("div", { class: "table-wrap" });
  wrap.replaceChildren(
    el("h3", {}, "Why the model leans this way"),
    el("p", { class: "subtitle" }, `Points each factor adds to ${possessive(sideName)} projected margin. Green helps, gray hurts.`),
    box,
    el("details", {}, el("summary", {}, "Show as table"), tableBox),
  );
  const data = g.drivers;
  const minValue = Math.min(...data.map((d) => d.value));
  const maxValue = Math.max(...data.map((d) => d.value));
  box.replaceChildren(
    Plot.plot({
      width: box.clientWidth,
      height: 40 * data.length + 40,
      marginLeft: 160,
      marginRight: 16,
      style: plotStyle(t),
      x: { domain: [Math.min(-1, minValue * 1.3), Math.max(1, maxValue * 1.3)], label: `Points toward ${sideName}`, grid: true, ticks: 5, tickFormat: "d" },
      y: { domain: data.map((d) => d.label), label: null },
      marks: [
        Plot.barX(data, { x: "value", y: "label", fill: (d) => (d.value >= 0 ? t.accent : t.neutral), insetTop: 8, insetBottom: 8 }),
        Plot.ruleX([0], { stroke: t.rule }),
        Plot.text(data.filter((d) => d.value >= 0), { x: "value", y: "label", text: (d) => signed(d.value), textAnchor: "start", dx: 6, fill: t.ink }),
        Plot.text(data.filter((d) => d.value < 0), { x: "value", y: "label", text: (d) => signed(d.value), textAnchor: "end", dx: -6, fill: t.ink }),
        Plot.tip(data, Plot.pointerY({ x: "value", y: "label", title: (d) => `${d.label}: ${signed(d.value)} points` })),
      ],
    }),
  );
  tableBox.replaceChildren(
    table(["Factor", "Points"], [...data.map((d) => [d.label, signed(d.value)]), ["Projected margin", signed(g.pred_margin)]]),
  );
}

function change(cur, prev, kind) {
  if (prev == null) return "";
  const d = kind === "wins" ? Math.round(cur - prev) : Math.round((cur - prev) * 100);
  if (d === 0) return "No change since last update";
  const unit = kind === "wins" ? (Math.abs(d) === 1 ? "win" : "wins") : Math.abs(d) === 1 ? "pt" : "pts";
  return `${d > 0 ? "▲" : "▼"} ${Math.abs(d)} ${unit} since last update`;
}

function renderOutlook(pred, history) {
  const s = pred.team_summary;
  const prev = history.length >= 2 ? history[history.length - 2] : null;
  const median = Math.round(s.proj_wins_median);
  const tiles = [
    ["Projected record", `${median}-${82 - median}`, `80% range ${Math.round(s.proj_wins_p10)}–${Math.round(s.proj_wins_p90)} wins`, change(s.proj_wins_median, prev?.projected_wins_median, "wins")],
    ["Make playoffs", pct(s.p_playoffs), "includes the play-in", change(s.p_playoffs, prev?.playoff_prob, "pts")],
    [`#1 seed in ${CONFERENCE_OF[s.team]}`, pct(s.p_seed1), "", change(s.p_seed1, prev?.seed1_prob, "pts")],
  ];
  document.getElementById("outlook").replaceChildren(
    ...tiles.map(([label, value, note, delta]) =>
      el(
        "div",
        { class: "tile" },
        el("div", { class: "tile-label" }, label),
        el("div", { class: "tile-value" }, value),
        el("div", { class: "tile-note" }, note),
        delta ? el("div", { class: "tile-change" }, delta) : "",
      ),
    ),
  );
}

function rankStrip(rank, label) {
  return el(
    "div",
    { class: "rank-strip", role: "img", "aria-label": `${label}: ${ord(rank)} of 30 teams` },
    ...Array.from({ length: 30 }, (_, i) => el("span", i + 1 === rank ? { class: "on" } : {})),
  );
}

function renderContext(pred) {
  const team = pred.team_summary.team;
  const c = pred.team_context[team];
  if (!c) {
    document.getElementById("context").replaceChildren(el("p", { class: "muted" }, "League standings are unavailable right now."));
    return;
  }
  const started = c.wins + c.losses > 0;
  const games = (n) => `${n} ${n === 1 ? "game" : "games"}`;
  const gb = !started
    ? ""
    : c.conf_rank === 1
      ? "Leads the conference"
      : c.games_back > 0
        ? `${games(c.games_back)} back`
        : c.games_back === 0
          ? "Tied for 1st"
          : `${games(-c.games_back)} ahead of 1st`;
  const facts = [
    [`${CONFERENCE_OF[team]} standing`, started ? ord(c.conf_rank) : "—", started ? gb : "Season not started"],
    ["Last 10", c.last10, c.streak ? `Current streak: ${c.streak}` : ""],
  ];
  const ratings = [
    ["Offense", started ? c.off_rating.toFixed(1) : "—", c.off_rank, "Points scored per 100 possessions"],
    ["Defense", started ? c.def_rating.toFixed(1) : "—", c.def_rank, "Points allowed per 100 possessions"],
    ["Net rating", started ? signed(c.net_rating) : "—", c.net_rank, "Offense minus defense"],
  ];
  document.getElementById("context-sub").textContent = `Where ${cityName(team)} stands right now, from this season's games.`;
  document.getElementById("context").replaceChildren(
    el(
      "div",
      { class: "facts" },
      ...facts.map(([label, value, note]) =>
        el("div", { class: "fact" }, el("div", { class: "tile-label" }, label), el("div", { class: "fact-value" }, value), el("div", { class: "tile-note" }, note)),
      ),
    ),
    el(
      "div",
      { class: "ratings" },
      ...ratings.map(([label, value, rank, note]) =>
        el(
          "div",
          { class: "rating" },
          el("div", { class: "rating-head" }, el("span", { class: "tile-label" }, label), el("span", { class: "rating-rank" }, started ? `${ord(rank)} of 30` : "—")),
          el("div", { class: "fact-value" }, value),
          started ? rankStrip(rank, label) : "",
          el("div", { class: "tile-note" }, started ? `${note} · best on the left` : note),
        ),
      ),
    ),
  );
}

function probBar(p) {
  return el(
    "span",
    { class: "prob" },
    el("span", { class: "prob-track" }, el("span", { class: "prob-fill", style: `width:${Math.round(p * 100)}%` })),
    el("span", {}, pct(p)),
  );
}

const whereCell = (g) => el("span", { class: "team" }, el("span", { class: "muted" }, g.home ? "vs" : "@"), teamMark(g.opponent, 20), el("span", {}, g.opponent));
// The pick record counts games from metrics.record.since on (older files have no record).
const tracked = (pred, g) => pred.metrics.record != null && g.date >= pred.metrics.record.since;
const shortDate = (iso) =>
  new Date(`${iso}T12:00:00Z`).toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" });

function renderRecord(pred) {
  const box = document.getElementById("record");
  const rec = pred.metrics.record;
  if (!rec) {
    box.replaceChildren(el("p", { class: "muted" }, "The model's pick record appears once predicted games have been played."));
    return;
  }
  const n = rec.correct + rec.wrong;
  const since = shortDate(rec.since);
  box.replaceChildren(
    el(
      "div",
      { class: "record" },
      el("span", { class: "big" }, `${rec.correct}-${rec.wrong}`),
      el(
        "span",
        { class: "sub" },
        n
          ? `Right-wrong picking ${teamName(pred.team_summary.team)} games since ${since} · ${Math.round((100 * rec.correct) / n)}% correct`
          : `Right-wrong picking ${teamName(pred.team_summary.team)} games since ${since} · first pick graded after the next game`,
      ),
    ),
    el("p", { class: "muted record-note" }, "A pick is the side the model favored before tip-off."),
  );
}

function renderUpcoming(pred) {
  const rest = (g) => (g.b2b ? "Back-to-back" : `${Math.round(g.rest_days)}d rest`);
  const upcoming = pred.games.filter((g) => !g.completed);

  const up = document.getElementById("upcoming");
  if (!upcoming.length) {
    up.replaceChildren(el("p", { class: "muted" }, "Regular season complete."));
  } else {
    const head = el(
      "thead",
      {},
      el("tr", {}, el("th", {}, "Date"), el("th", {}, "Opponent"), el("th", { class: "secondary" }, "Rest"), el("th", {}, "Win chance"), el("th", { class: "secondary" }, "Proj. margin")),
    );
    const body = el("tbody");
    const rows = [];
    for (const g of upcoming) {
      const dateCell = el("td", {}, g.date);
      const row = el(
        "tr",
        g.drivers ? { class: "expandable" } : {},
        dateCell,
        el("td", {}, whereCell(g)),
        el("td", { class: "secondary" }, rest(g)),
        el("td", {}, probBar(g.win_prob)),
        el("td", { class: "secondary" }, signed(g.pred_margin)),
      );
      const group = [row];
      if (g.drivers) {
        const text = `${g.drivers.map((d) => `${d.label} ${signed(d.value)}`).join(" · ")} = ${signed(g.pred_margin)} projected margin`;
        const detail = el("tr", { class: "detail", id: `drv-${g.game_id}` }, el("td", { colspan: "5" }, text));
        detail.hidden = true;
        const chevron = el("span", { class: "chevron", "aria-hidden": "true" }, "▸");
        const button = el("button", { class: "expand", type: "button", "aria-expanded": "false", "aria-controls": `drv-${g.game_id}` }, chevron, g.date);
        dateCell.replaceChildren(button);
        const toggle = () => {
          detail.hidden = !detail.hidden;
          button.setAttribute("aria-expanded", String(!detail.hidden));
          chevron.textContent = detail.hidden ? "▸" : "▾";
        };
        button.addEventListener("click", (e) => {
          e.stopPropagation();
          toggle();
        });
        row.addEventListener("click", toggle);
        group.push(detail);
      }
      rows.push(group);
    }
    const LIMIT = 10;
    let showAll = false;
    const apply = () => {
      body.replaceChildren(...rows.slice(0, showAll ? rows.length : LIMIT).flat());
    };
    apply();
    const nodes = [el("table", {}, head, body)];
    if (rows.length > LIMIT) {
      const more = el("button", { class: "show-all", type: "button" }, `Show all ${rows.length} games`);
      more.addEventListener("click", () => {
        showAll = !showAll;
        more.textContent = showAll ? "Show fewer" : `Show all ${rows.length} games`;
        apply();
      });
      nodes.push(more);
    }
    up.replaceChildren(...nodes);
  }
}

function renderResults(pred) {
  const done = pred.games.filter((g) => g.completed).reverse();
  const mark = (g) => {
    // `correct` is the pipeline's grade of the pre-game pick; only games the record counts get a mark.
    if (g.correct == null || !tracked(pred, g)) return "";
    const ok = g.correct;
    const label = ok ? "Model favored the winner" : "Model favored the loser";
    return el("span", { title: label, "aria-label": label, role: "img" }, ok ? "✓" : "✗");
  };
  document.getElementById("completed").replaceChildren(
    done.length
      ? table(
          ["Date", "Opponent", "Result", "Pre-game win chance", "Model called it"],
          done.map((g) => [g.date, whereCell(g), g.result, pct(g.pregame_win_prob), mark(g)]),
          { secondary: [3] },
        )
      : el("p", { class: "muted" }, "No games played yet."),
  );
}

function setupTabs(root) {
  const tabs = [...root.querySelectorAll("[role=tab]")];
  const activate = (tab, focus) => {
    for (const other of tabs) {
      const on = other === tab;
      other.setAttribute("aria-selected", String(on));
      other.setAttribute("tabindex", on ? "0" : "-1");
      document.getElementById(other.getAttribute("aria-controls")).hidden = !on;
    }
    if (focus) tab.focus();
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => activate(tab, false));
    tab.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      const step = e.key === "ArrowRight" ? 1 : -1;
      activate(tabs[(i + step + tabs.length) % tabs.length], true);
    });
  });
}

function renderHistory(history, t) {
  const box = document.getElementById("chart-history");
  const data = history.map((d) => ({ ...d, day: new Date(`${d.date}T12:00:00Z`) }));
  const tableBox = document.getElementById("table-history");
  if (!data.length) {
    box.replaceChildren(el("p", { class: "muted" }, "The trend appears after the first daily updates."));
    tableBox.replaceChildren();
    return;
  }
  tableBox.replaceChildren(
    table(
      ["Date", "Record", "Median wins", "80% range", "Playoffs", "#1 seed"],
      data.map((d) => [d.date, d.record, String(d.projected_wins_median), `${d.p10}–${d.p90}`, pct(d.playoff_prob), pct(d.seed1_prob)]),
    ),
  );
  if (data.length < 2) {
    box.replaceChildren(el("p", { class: "muted" }, `Tracking started ${shortDate(data[0].date)}; the chart fills in daily`));
    return;
  }
  const tip = (d) =>
    `${d.date}\nMedian: ${d.projected_wins_median} wins\n80% range: ${d.p10}–${d.p90}\nPlayoffs: ${pct(d.playoff_prob)}`;
  box.replaceChildren(
    Plot.plot({
      width: box.clientWidth,
      height: 260,
      marginLeft: 40,
      style: plotStyle(t),
      x: { type: "utc", label: null, ticks: d3.utcDay.every(Math.max(1, Math.ceil(data.length / 8))), tickFormat: "%b %-d" },
      y: { label: "Projected wins", grid: true, nice: true },
      marks: [
        Plot.areaY(data, { x: "day", y1: "p10", y2: "p90", fill: t.accent, fillOpacity: 0.15 }),
        Plot.lineY(data, { x: "day", y: "projected_wins_median", stroke: t.accent, strokeWidth: 2 }),
        data.length < 5 ? Plot.dot(data, { x: "day", y: "projected_wins_median", fill: t.accent, r: 4 }) : null,
        Plot.ruleX(data, Plot.pointerX({ x: "day", stroke: t.rule })),
        Plot.dot(data, Plot.pointerX({ x: "day", y: "projected_wins_median", fill: t.accent, stroke: t.surface, strokeWidth: 2, r: 5 })),
        Plot.tip(data, Plot.pointerX({ x: "day", y: "projected_wins_median", title: tip })),
      ],
    }),
  );
}

function renderWins(pred, t) {
  const box = document.getElementById("chart-wins");
  const entries = Object.entries(pred.team_summary.win_distribution).map(([w, p]) => ({ wins: +w, p }));
  const byWins = new Map(entries.map((d) => [d.wins, d.p]));
  const lo = d3.min(entries, (d) => d.wins);
  const hi = d3.max(entries, (d) => d.wins);
  const data = d3.range(lo, hi + 1).map((w) => ({ wins: w, p: byWins.get(w) ?? 0 }));
  box.replaceChildren(
    Plot.plot({
      width: box.clientWidth,
      height: 240,
      marginLeft: 44,
      style: plotStyle(t),
      x: { type: "band", label: "Final wins", padding: 0.1, tickFormat: (w) => (w % 5 === 0 ? w : "") },
      y: { label: "Share of simulations", grid: true, tickFormat: "%" },
      marks: [
        Plot.barY(data, { x: "wins", y: "p", fill: t.accent }),
        Plot.ruleY([0], { stroke: t.rule }),
        Plot.tip(data, Plot.pointerX({ x: "wins", y: "p", title: (d) => `${d.wins} wins: ${pct1(d.p)}` })),
      ],
    }),
  );
  document.getElementById("table-wins").replaceChildren(
    table(["Wins", "Probability"], entries.map((d) => [String(d.wins), pct1(d.p)])),
  );
}

function renderSeeds(pred, t) {
  const box = document.getElementById("chart-seeds");
  const seedLabel = `${CONFERENCE_OF[pred.team_summary.team]} seed`;
  document.getElementById("h-seeds").textContent = seedLabel;
  const sp = pred.seed_probabilities;
  const data = d3.range(1, 11).map((k) => ({ label: String(k), p: sp[String(k)] }));
  data.push({ label: "11–15", p: d3.sum(d3.range(11, 16), (k) => sp[String(k)]) });
  box.replaceChildren(
    Plot.plot({
      width: box.clientWidth,
      height: 240,
      marginLeft: 44,
      style: plotStyle(t),
      x: { type: "band", label: seedLabel, padding: 0.2, domain: data.map((d) => d.label) },
      y: { label: "Probability", grid: true, tickFormat: "%" },
      marks: [
        Plot.barY(data, { x: "label", y: "p", fill: t.accent }),
        Plot.ruleY([0], { stroke: t.rule }),
        Plot.tip(data, Plot.pointerX({ x: "label", y: "p", title: (d) => `Seed ${d.label}: ${pct1(d.p)}` })),
      ],
    }),
  );
  document.getElementById("table-seeds").replaceChildren(
    table(["Seed", "Probability"], data.map((d) => [d.label, pct1(d.p)])),
  );
}

function renderConference(pred) {
  const conf = CONFERENCE_OF[pred.team_summary.team];
  document.getElementById("h-conf").textContent = `${CONFERENCE_LONG[conf]} Conference projection`;
  document.getElementById("conf-sub").textContent = `Current record and simulated outlook for every ${conf} team.`;
  const rows = pred.conference_table;
  document.getElementById("conf").replaceChildren(
    table(
      ["Team", "Record", "Proj. wins", "Playoffs", "#1 seed"],
      rows.map((r) => [teamLabel(r.team), `${r.wins}-${r.losses}`, r.proj_wins.toFixed(1), pct(r.p_playoffs), pct(r.p_seed1)]),
      { highlighted: rows.map((r) => r.team === pred.team_summary.team) },
    ),
  );
}

const MODEL_NAMES = { homecourt: "Home court only", elo: "Elo only", ridge: "Ridge regression", gbm: "Gradient boosting" };

function renderBacktest(backtest, t) {
  const note = document.getElementById("availability-note");
  note.textContent = backtest?.availability_note ?? "";
  note.hidden = !backtest?.availability_note;
  if (!backtest) {
    document.getElementById("backtest-note").textContent = "Backtest results not available yet.";
    return;
  }
  const seasons = backtest.test_seasons;
  const label = (s) => `${s}-${String(s + 1).slice(2)}`;
  document.getElementById("backtest-note").textContent =
    `Walk-forward backtest over the ${label(seasons[0])} through ${label(seasons.at(-1))} seasons. Lower log loss and Brier are better.`;
  const entries = Object.entries(backtest.models);
  document.getElementById("models").replaceChildren(
    table(
      ["Model", "Log loss", "Brier", "Accuracy", "Games"],
      entries.map(([k, m]) => [
        (MODEL_NAMES[k] ?? k) + (k === backtest.main_model ? " (live model)" : ""),
        m.log_loss.toFixed(4),
        m.brier.toFixed(4),
        pct1(m.accuracy),
        m.n.toLocaleString(),
      ]),
      { highlighted: entries.map(([k]) => k === backtest.main_model), secondary: [2, 4] },
    ),
  );
  // Rendered at a fixed size: the box sits inside a closed <details>, where clientWidth is 0.
  const cal = backtest.calibration;
  document.getElementById("chart-calibration").replaceChildren(
    Plot.plot({
      width: 380,
      height: 380,
      marginLeft: 44,
      style: plotStyle(t),
      x: { domain: [0, 1], label: "Predicted home win probability", tickFormat: "%", grid: true },
      y: { domain: [0, 1], label: "Actual home win rate", tickFormat: "%", grid: true },
      marks: [
        Plot.line([[0, 0], [1, 1]], { stroke: t.rule }),
        Plot.dot(cal, { x: "mean_pred", y: "observed", r: 5, fill: t.accent, stroke: t.surface, strokeWidth: 2 }),
        Plot.tip(cal, Plot.pointer({ x: "mean_pred", y: "observed", title: (d) => `Predicted ${pct1(d.mean_pred)}\nActual ${pct1(d.observed)}\n${d.n.toLocaleString()} games` })),
      ],
    }),
  );
  document.getElementById("table-calibration").replaceChildren(
    table(["Bucket", "Mean predicted", "Actual", "Games"], cal.map((d) => [`${pct(d.bin_lo)}–${pct(d.bin_hi)}`, pct1(d.mean_pred), pct1(d.observed), d.n.toLocaleString()])),
  );
}

function renderHowExample(pred) {
  const box = document.getElementById("how-example");
  const g = nextGame(pred);
  if (!g || !g.drivers) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const parts = g.drivers.map((d) => `${d.label.toLowerCase()} ${signed(d.value)}`).join(", ");
  box.textContent =
    `Take the next game (${g.home ? "vs" : "@"} ${teamName(g.opponent)}). The model adds up ${parts}, ` +
    `for a projected margin of ${signed(g.pred_margin)} points. Given how much NBA results vary from game to game, ` +
    `that margin works out to a win chance of ${pct(g.win_prob)} for the ${teamName(pred.team_summary.team)}.`;
}

// ---------------------------------------------------------------------------
// Data loading, storage and app state

// One fetch per path for the page's lifetime; a failed load is forgotten so a later call can retry.
const jsonCache = new Map();
function loadJson(path) {
  if (!jsonCache.has(path)) {
    const p = fetch(path, { cache: "no-store" }).then((resp) => {
      if (!resp.ok) throw new Error(`${path}: HTTP ${resp.status}`);
      return resp.json();
    });
    p.catch(() => jsonCache.delete(path));
    jsonCache.set(path, p);
  }
  return jsonCache.get(path);
}

// JSON values in localStorage. The site works without storage: reads fall back, writes are dropped.
const store = {
  get(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw == null ? fallback : JSON.parse(raw);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Storage unavailable (private mode, blocked): keep going without it.
    }
  },
};

// Followed teams, in the order they were followed.
function followed() {
  const list = store.get("followed", []);
  if (!Array.isArray(list)) return [];
  return [...new Set(list.filter((abbr) => typeof abbr === "string" && abbr in TEAMS))];
}

function setFollowed(list) {
  store.set("followed", [...new Set(list.filter((abbr) => abbr in TEAMS))]);
  renderNav(route());
}

const state = { league: null };

let failed = false;
let updatedBase = "";

// Run one section renderer on its own so a failure only blanks that section.
function guarded(name, containerId, fn) {
  try {
    fn();
  } catch (err) {
    console.error(`Section "${name}" failed to draw`, err);
    failed = true;
    document.getElementById(containerId)?.replaceChildren(el("p", { class: "muted" }, "This section could not be drawn."));
  }
}

function showStatus() {
  document.getElementById("updated").textContent = failed ? `${updatedBase} · some sections failed to draw` : updatedBase;
}

// ---------------------------------------------------------------------------
// Router

const views = new Map();

// Register a view. It renders into #view-{name}, which is created if index.html has none.
function registerView(name, render) {
  views.set(name, render);
  if (!document.getElementById(`view-${name}`)) {
    document.querySelector("main").append(el("div", { id: `view-${name}`, class: "view", hidden: "" }));
  }
}

function route() {
  let parts;
  try {
    parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(decodeURIComponent);
  } catch {
    return { view: "home", arg: null }; // malformed escape in the URL
  }
  const [view, arg] = parts;
  if (view === "team" && arg && arg.toUpperCase() in TEAMS) return { view: "team", arg: arg.toUpperCase() };
  if (view === "game" && arg) return { view: "game", arg };
  if (view === "about" && parts.length === 1) return { view: "about", arg: null };
  // Views added later (e.g. a picks page) route as #/{name} with an optional argument.
  if (view && !["home", "team", "game", "about"].includes(view) && views.has(view)) return { view, arg: arg ?? null };
  return { view: "home", arg: null };
}

function renderCurrent() {
  const r = route();
  for (const name of views.keys()) document.getElementById(`view-${name}`).hidden = name !== r.view;
  renderNav(r);
  failed = false;
  const t = theme();
  const done = () => showStatus();
  try {
    Promise.resolve(views.get(r.view)(r.arg, t))
      .catch((err) => viewFailed(r.view, err))
      .finally(done);
  } catch (err) {
    viewFailed(r.view, err);
    done();
  }
}

function viewFailed(name, err) {
  console.error(`View "${name}" failed to draw`, err);
  failed = true;
  document.getElementById(`view-${name}`).replaceChildren(el("p", { class: "muted" }, "This page could not be drawn."));
}

// ---------------------------------------------------------------------------
// Nav bar

// Fixed tabs around the followed teams. A new page is one entry here plus a registerView call.
const NAV_LEAD = [
  { view: "home", label: "Home", href: "#/" },
  { view: "props", label: "Player Props", href: "#/props" },
];
const NAV_TRAIL = [{ view: "about", label: "About", href: "#/about" }];

function navTab(href, current, ...children) {
  return el("a", { class: "navtab", href, ...(current ? { "aria-current": "page" } : {}) }, ...children);
}

function renderNav(r) {
  const fixed = (tab) => navTab(tab.href, r.view === tab.view, tab.label);
  const teams = followed().map((abbr) =>
    navTab(
      `#/team/${abbr}`,
      r.view === "team" && r.arg === abbr,
      teamMark(abbr, 22),
      el("span", {}, teamName(abbr)),
      el("span", { class: "fav", "aria-hidden": "true" }, "★"),
    ),
  );
  const add = el("button", { class: "navtab nav-add", type: "button", "aria-haspopup": "dialog" }, "+ Add team");
  add.addEventListener("click", openPicker);
  const box = document.getElementById("nav-tabs");
  // Re-rendering replaces the tabs; keep keyboard focus on the same link if it had it.
  const focusedHref = box.contains(document.activeElement) ? document.activeElement.getAttribute("href") : null;
  box.replaceChildren(...NAV_LEAD.map(fixed), ...teams, add, ...NAV_TRAIL.map(fixed));
  if (focusedHref) box.querySelector(`a[href="${focusedHref}"]`)?.focus();
  updateThemeButton();
}

function openPicker() {
  const dialog = document.getElementById("team-picker");
  const mine = followed();
  const group = (conf, title) => {
    const abbrs = Object.keys(TEAMS).filter((a) => CONFERENCE_OF[a] === conf).sort((a, b) => teamName(a).localeCompare(teamName(b)));
    return el(
      "div",
      { class: "picker-group" },
      el("h3", {}, title),
      el(
        "ul",
        { class: "picker-list" },
        ...abbrs.map((abbr) => {
          const btn = el(
            "button",
            { class: "picker-team", type: "button" },
            teamMark(abbr, 28),
            el("span", {}, teamName(abbr)),
            mine.includes(abbr) ? el("span", { class: "fav", title: "Following", "aria-label": "Following" }, "★") : "",
          );
          btn.addEventListener("click", () => {
            dialog.close();
            if (!mine.includes(abbr)) setFollowed([...mine, abbr]);
            location.hash = `#/team/${abbr}`;
            // The "+ Add team" button that opened the dialog was replaced; move focus to the new tab.
            document.querySelector(`#nav-tabs a[href="#/team/${abbr}"]`)?.focus();
          });
          return el("li", {}, btn);
        }),
      ),
    );
  };
  document.getElementById("picker-body").replaceChildren(group("East", "Eastern Conference"), group("West", "Western Conference"));
  dialog.showModal();
}

function setupPicker() {
  const dialog = document.getElementById("team-picker");
  document.getElementById("picker-close").addEventListener("click", () => dialog.close());
  // A click on the backdrop lands on the dialog element itself.
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) dialog.close();
  });
}

// ---------------------------------------------------------------------------
// Theme: a stored choice wins; without one the CSS follows the device setting.

const prefersDark = () => matchMedia("(prefers-color-scheme: dark)").matches;
const effectiveTheme = () => document.documentElement.dataset.theme ?? (prefersDark() ? "dark" : "light");

function applyStoredTheme() {
  const stored = store.get("theme", null);
  if (stored === "light" || stored === "dark") document.documentElement.dataset.theme = stored;
}

function updateThemeButton() {
  const btn = document.getElementById("theme-toggle");
  const next = effectiveTheme() === "dark" ? "light" : "dark";
  btn.textContent = next === "light" ? "☀" : "☾";
  btn.setAttribute("aria-label", `Switch to ${next} theme`);
  btn.title = `Switch to ${next} theme`;
}

function toggleTheme() {
  const next = effectiveTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  store.set("theme", next);
  renderCurrent();
}

// ---------------------------------------------------------------------------
// Views. Home and game detail live in home.js.

// The team whose page is on screen, so switching teams resets the schedule to Upcoming.
let shownTeam = null;

// One team's page: the former Celtics page with the team as a parameter.
async function renderTeam(abbr, t) {
  const view = document.getElementById("view-team");
  // The page is built once from its template and then redrawn in place, so a resize or theme change keeps
  // the open schedule tab. It is rebuilt if a failed load replaced it with an error message.
  if (!document.getElementById("team-page")) {
    view.replaceChildren(document.getElementById("team-template").content.cloneNode(true));
    setupTabs(view);
    shownTeam = null;
  }
  const [teamFile, history] = await Promise.all([
    loadJson(`data/teams/${abbr}.json`),
    loadJson(`data/history/${abbr}.json`).catch((err) => {
      console.error(`Could not load the ${abbr} history`, err);
      return [];
    }),
  ]);
  // The visitor may have moved on while the files loaded.
  const now = route();
  if (now.view !== "team" || now.arg !== abbr) return;
  if (shownTeam !== abbr) {
    document.getElementById("tab-upcoming").click();
    shownTeam = abbr;
  }
  const pred = { ...teamFile, team_context: state.league?.team_context ?? {} };
  const hist = Array.isArray(history) ? history : [];
  guarded("header", "hdr-meta", () => renderHeader(pred));
  guarded("report card", "record", () => renderRecord(pred));
  guarded("next game", "next-card", () => renderNextGame(pred, t));
  guarded("outlook", "outlook", () => renderOutlook(pred, hist));
  guarded("context", "context", () => renderContext(pred));
  guarded("upcoming games", "upcoming", () => renderUpcoming(pred));
  guarded("results", "completed", () => renderResults(pred));
  guarded("history", "chart-history", () => renderHistory(hist, t));
  guarded("wins", "chart-wins", () => renderWins(pred, t));
  guarded("seeds", "chart-seeds", () => renderSeeds(pred, t));
  guarded("conference", "conf", () => renderConference(pred));
}

registerView("team", renderTeam);

async function renderAbout(_arg, t) {
  const backtest = await loadJson("data/backtest.json").catch((err) => {
    console.error("Could not load the backtest", err);
    return null;
  });
  guarded("backtest", "models", () => renderBacktest(backtest, t));
  await renderPropsBacktest(t);
  // "How it works" walks through the Celtics' next game.
  let example = null;
  try {
    const bos = await loadJson("data/teams/BOS.json");
    example = { ...bos, team_context: state.league?.team_context ?? {} };
  } catch (err) {
    console.error("Could not load the example team", err);
  }
  guarded("how it works", "how-example", () => {
    if (example) renderHowExample(example);
    else document.getElementById("how-example").hidden = true;
  });
}

registerView("about", renderAbout);

// ---------------------------------------------------------------------------
// Bootstrap. Runs after every plain script on the page, so later scripts can register views first.

async function main() {
  applyStoredTheme();
  setupPicker();
  document.getElementById("theme-toggle").addEventListener("click", toggleTheme);
  renderNav(route());
  try {
    state.league = await loadJson("data/league.json");
    updatedBase = `Updated ${new Date(state.league.generated_at).toLocaleString()} · model ${state.league.model_version}`;
  } catch (err) {
    updatedBase = `Could not load league data (${err.message}).`;
  }
  window.addEventListener("hashchange", () => {
    window.scrollTo(0, 0);
    renderCurrent();
  });
  // Charts read colors from CSS, so a device theme change redraws the current view.
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", renderCurrent);
  let timer;
  let lastWidth = window.innerWidth;
  window.addEventListener("resize", () => {
    // Mobile browsers fire resize when the address bar shows or hides; re-render only on width change.
    if (window.innerWidth === lastWidth) return;
    lastWidth = window.innerWidth;
    clearTimeout(timer);
    timer = setTimeout(renderCurrent, 150);
  });
  renderCurrent();
}

document.addEventListener("DOMContentLoaded", main);
