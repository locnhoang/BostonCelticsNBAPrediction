"use strict";

// Home (the league slate: yesterday, today, tomorrow) and game detail (#/game/{id}).
// Loaded after app.js as a plain script, so it registers its views before main() runs.

const SLATE_PATH = "data/slate.json";
const RELATIVE_DAY = { "-1": "Yesterday", 0: "Today", 1: "Tomorrow" };

// The date the strip shows; the slate's today until the visitor picks another. Kept while the page is open.
let selectedDate = null;

const dayLabel = (iso) =>
  new Date(`${iso}T12:00:00Z`).toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric", timeZone: "UTC" });

// The slate's "today": the Eastern date of the run that wrote it, as the pipeline counts days.
// If that date is not in the window (e.g. a run for another --date), the middle day stands in.
function slateToday(slate) {
  const dates = slate.days.map((d) => d.date);
  const run = new Date(slate.generated_at);
  const eastern = Number.isNaN(run.getTime())
    ? null
    : run.toLocaleDateString("en-CA", { timeZone: "America/New_York" }); // en-CA formats as YYYY-MM-DD
  if (eastern && dates.includes(eastern)) return eastern;
  return dates[Math.floor((dates.length - 1) / 2)] ?? null;
}

// "Yesterday", "Today" or "Tomorrow" relative to the slate's today, else null.
function relativeDay(iso, today) {
  if (!today) return null;
  const diff = Math.round((Date.parse(`${iso}T12:00:00Z`) - Date.parse(`${today}T12:00:00Z`)) / 86400000);
  return RELATIVE_DAY[diff] ?? null;
}

const teamLink = (abbr, ...children) => el("a", { class: "team-link", href: `#/team/${abbr}` }, ...children);

// The pick's win chance: the logged pre-game number for a final, the current one otherwise.
function pickProb(g) {
  const pHome = g.completed ? g.pregame_home_win_prob : g.home_win_prob;
  if (pHome == null || !g.pick) return null;
  return g.pick === g.home ? pHome : 1 - pHome;
}

// A final shows its pick only with a logged pre-game probability and a result.
const hasGradedPick = (g) => g.correct != null && pickProb(g) != null;

const resultMark = (ok) =>
  el("b", { class: ok ? "ok" : "no", title: ok ? "Pick was right" : "Pick was wrong" }, ok ? "✓" : "✗");

function pickRecordBanner(record) {
  const y = record.yesterday;
  const tot = record.total;
  const n = tot.correct + tot.wrong;
  const tail = n ? `${Math.round((100 * tot.correct) / n)}%` : "first picks graded after tonight's games";
  return el(
    "p",
    { class: "slate-banner" },
    "Model pick record, all games: ",
    el("b", {}, `${y.correct}-${y.wrong}`),
    " yesterday · ",
    el("b", {}, `${tot.correct}-${tot.wrong}`),
    ` since ${shortDate(record.since)} (${tail})`,
  );
}

function gameCard(g, mine) {
  const pHome = g.home_win_prob;
  const row = (abbr, record, side) => {
    const isPick = g.pick === abbr;
    const name = el("span", { class: `gname${!g.completed && isPick ? " pk" : ""}` }, teamLink(abbr, teamName(abbr)));
    if (mine.includes(abbr)) name.append(" ", el("span", { class: "fav", title: "Following", "aria-label": "Following" }, "★"));
    let value;
    if (g.completed) {
      const pts = side === "home" ? g.home_pts : g.away_pts;
      const other = side === "home" ? g.away_pts : g.home_pts;
      const won = pts > other;
      if (won) name.classList.add("pk");
      value = el("span", { class: `gnum${won ? " pk" : ""}` }, String(pts));
    } else {
      const p = side === "home" ? pHome : 1 - pHome;
      value = el("span", { class: `gnum${isPick ? " pk" : ""}` }, pct(p));
    }
    return el("div", { class: "grow" }, teamMark(abbr, 26), name, el("span", { class: "grec" }, record), value);
  };

  const matchup = `${teamName(g.away)} at ${teamName(g.home)}`;
  let footer;
  let spoken;
  if (!g.completed) {
    footer = ["Model pick: ", el("b", {}, teamName(g.pick))];
    spoken = `${matchup}. Model pick: ${teamName(g.pick)}`;
  } else if (hasGradedPick(g)) {
    const p = pct(pickProb(g));
    footer = [`Final · Model picked ${teamName(g.pick)} (${p}) `, resultMark(g.correct)];
    spoken = `${matchup}. Final · Model picked ${teamName(g.pick)} (${p}), ${g.correct ? "right" : "wrong"}`;
  } else {
    footer = ["Final"];
    spoken = `${matchup}. Final`;
  }

  const parts = [row(g.away, g.away_record, "away"), row(g.home, g.home_record, "home")];
  if (!g.completed) {
    const away = Math.round((1 - pHome) * 100);
    parts.push(
      el(
        "div",
        { class: "gbar", role: "img", "aria-label": `${teamName(g.away)} ${away}%, ${teamName(g.home)} ${100 - away}%` },
        el("span", { style: `width:${away}%` }),
      ),
    );
  }
  // The footer link covers the whole card (see .card-link::after); team links sit above it.
  parts.push(el("a", { class: "gft card-link", href: `#/game/${encodeURIComponent(g.game_id)}`, "aria-label": spoken }, ...footer));
  return el("li", { class: "gcard" }, ...parts);
}

function daySection(title, games, mine) {
  const head = el("h2", { class: "slate-head" }, title);
  if (!games.length) return [head, el("p", { class: "muted" }, "No games")];
  return [head, el("ul", { class: "slate-grid" }, ...games.map((g) => gameCard(g, mine)))];
}

// The selected day's cards. With today selected, yesterday's finals follow (as in the mockup).
function renderSlateDay(slate, box) {
  const today = slateToday(slate);
  const day = slate.days.find((d) => d.date === selectedDate);
  const mine = followed();
  if (!day) {
    box.replaceChildren(el("p", { class: "muted" }, "No games"));
    return;
  }
  const n = day.games.length;
  const name = relativeDay(day.date, today) ?? dayLabel(day.date);
  const parts = daySection(`${name} · ${n} ${n === 1 ? "game" : "games"}`, day.games, mine);
  if (day.date === today) {
    const yesterday = slate.days.find((d) => relativeDay(d.date, today) === "Yesterday");
    if (yesterday?.games.length) parts.push(...daySection("Yesterday · Final", yesterday.games, mine));
  }
  box.replaceChildren(...parts);
}

function dayButton(day, today) {
  const rel = relativeDay(day.date, today);
  const label = rel
    ? [el("span", {}, rel), el("span", { class: "day-date" }, ` · ${dayLabel(day.date)}`)]
    : [dayLabel(day.date)];
  return el("button", { class: "day-btn", type: "button", "aria-pressed": String(day.date === selectedDate) }, ...label);
}

async function renderHome() {
  const view = document.getElementById("view-home");
  let slate;
  try {
    slate = await loadJson(SLATE_PATH);
  } catch (err) {
    console.error("Could not load the slate", err);
    view.replaceChildren(el("p", { class: "muted" }, "Today's games could not be loaded."));
    return;
  }
  const today = slateToday(slate);
  if (!slate.days.some((d) => d.date === selectedDate)) selectedDate = today;
  const dayBox = el("div", { class: "slate-day", id: "slate-day" });
  const buttons = slate.days.map((day) => {
    const b = dayButton(day, today);
    b.addEventListener("click", () => {
      selectedDate = day.date;
      buttons.forEach((other, j) => other.setAttribute("aria-pressed", String(slate.days[j].date === day.date)));
      guarded("games", "slate-day", () => renderSlateDay(slate, dayBox));
    });
    return b;
  });
  view.replaceChildren(
    el(
      "div",
      { class: "slate-bar" },
      buttons.length ? el("div", { class: "day-strip", role: "group", "aria-label": "Day" }, ...buttons) : "",
      slate.record ? pickRecordBanner(slate.record) : "",
    ),
    dayBox,
  );
  guarded("games", "slate-day", () => renderSlateDay(slate, dayBox));
}

// ---------------------------------------------------------------------------
// Game detail

function gameSide(abbr, record, score) {
  return el(
    "div",
    { class: "side" },
    teamMark(abbr, 56),
    el("div", { class: "side-name" }, teamLink(abbr, teamName(abbr))),
    el("div", { class: "side-rec" }, record),
    score == null ? "" : el("div", { class: `side-score${score.won ? " pk" : ""}` }, String(score.pts)),
  );
}

function renderGameBody(g, slate, t, view) {
  const final = g.completed;
  const score = (side) =>
    final ? { pts: g[`${side}_pts`], won: g[`${side}_pts`] > g[side === "home" ? "away_pts" : "home_pts"] } : null;
  const card = el("section", { class: "game-card" });
  view.replaceChildren(el("p", { class: "back" }, el("a", { href: "#/" }, "← All games")), card);
  card.append(
    el(
      "div",
      { class: "matchup" },
      gameSide(g.away, g.away_record, score("away")),
      el("div", { class: "at", "aria-hidden": "true" }, "@"),
      gameSide(g.home, g.home_record, score("home")),
    ),
    el("div", { class: "next-meta" }, final ? `${dayLabel(g.date)} · Final` : dayLabel(g.date)),
  );

  if (final) {
    const line = hasGradedPick(g)
      ? el("p", { class: "next-opp" }, `Model picked ${teamName(g.pick)} (${pct(pickProb(g))}) before tip-off `, resultMark(g.correct))
      : el("p", { class: "muted next-opp" }, "No pre-game pick was logged for this game.");
    card.append(line);
    return;
  }

  const home = teamName(g.home);
  card.append(
    el(
      "div",
      { class: "next-prob" },
      el("span", { class: "big" }, pct(g.home_win_prob)),
      el("span", { class: "sub" }, `${home} win chance · projected margin ${signed(g.pred_margin)}`),
    ),
  );
  if (g.home_win_prob_healthy != null && Math.round(g.home_win_prob * 100) !== Math.round(g.home_win_prob_healthy * 100)) {
    card.append(el("p", { class: "inj-line next-opp" }, `Healthy rosters ${pct(g.home_win_prob_healthy)} → ${pct(g.home_win_prob)} after the injury report`));
  }
  const drivers = el("div", { id: "game-drivers" });
  const injuries = el("div", { id: "game-injuries" });
  card.append(drivers, injuries);
  const projections = el("section", { id: "game-projections", hidden: "" });
  view.append(projections);
  renderGameProjections(g.game_id, projections);
  guarded("drivers", "game-drivers", () => renderDrivers(g, t, home, drivers));
  guarded("injury report", "game-injuries", () => {
    const inj = g.injuries ?? {};
    const rep = slate.injury_report ?? { available: false, as_of: null };
    injuries.replaceChildren(
      el("h3", {}, "Injury report"),
      el("div", { class: "inj-cols" }, rosterColumn(g.away, inj.away ?? []), rosterColumn(g.home, inj.home ?? [])),
      el("p", { class: "muted" }, injurySource(rep.available, rep.as_of)),
    );
  });
}

async function renderGame(id, t) {
  const view = document.getElementById("view-game");
  let slate;
  try {
    slate = await loadJson(SLATE_PATH);
  } catch (err) {
    console.error("Could not load the slate", err);
    view.replaceChildren(el("p", { class: "muted" }, "This game could not be loaded."), el("p", {}, el("a", { href: "#/" }, "Back to Home")));
    return;
  }
  const g = slate.days.flatMap((d) => d.games).find((x) => x.game_id === id);
  if (!g) {
    view.replaceChildren(
      el("p", { class: "muted not-found" }, "This game is not in the current three-day window"),
      el("p", {}, el("a", { href: "#/" }, "Back to Home")),
    );
    return;
  }
  renderGameBody(g, slate, t, view);
}

registerView("home", renderHome);
registerView("game", renderGame);
