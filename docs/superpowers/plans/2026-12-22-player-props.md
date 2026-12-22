# Player Props Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Project every rotation player in every slate game. Each night, pick the 10 player props where the model beats DraftKings' no-vig price by the most. Grade them the next day and show the results in a new "Player Props" tab, with its own running record.

**Architecture:**
- **Data:** the player-log parser gains 3-pointers, and a new ESPN module reads DraftKings prop lines.
- **Features:** a point-in-time feature builder turns box scores into one row per (player, game). The same function builds historical training rows and tonight's rows.
- **Models:** a minutes model plus per-minute rate models feed a seeded Monte Carlo. The Monte Carlo gives P(over) for each market.
- **Backtest:** walk-forward, writing `props_backtest.json` with the markets that pass the gate.
- **Picks:** a pure export module prices, picks, locks and grades.
- **Pipeline:** the full daily run and a new `--props-only` run both write `props.json` and `props_log.json`.
- **Site:** a new `site/props.js` registers the `#/props` view, and adds projections to the game page and the props backtest to About.

**Tech Stack:** Python 3.12, uv, pandas, numpy, scikit-learn (`HistGradientBoostingRegressor`, `Ridge`), pydantic 2, requests, pytest, ruff. Vanilla JS with Observable Plot 0.6.16. No build step.

**Spec:** `docs/superpowers/specs/2026-12-22-player-props-design.md`. It builds on `2026-11-18-league-wide-design.md`.

**Starts after** `feature/league-wide` is merged to `main`. Branch `feature/player-props` from that `main`.

## Global Constraints

**Markets:** ESPN `type.name` → market key → stats:

| ESPN `type.name` | Market key | Stats |
|---|---|---|
| Total Points | `pts` | pts |
| Total Rebounds | `reb` | reb = oreb + dreb |
| Total Assists | `ast` | ast |
| Total 3-Point Field Goals | `fg3m` | fg3m |
| Total Steals | `stl` | stl |
| Total Blocks | `blk` | blk |
| Total Points and Rebounds | `pts_reb` | pts, reb |
| Total Points and Assists | `pts_ast` | pts, ast |
| Total Assists and Rebounds | `ast_reb` | ast, reb |
| Total Points, Rebounds, and Assists | `pra` | pts, reb, ast |

Everything else is ignored: "… Milestones", quarters, halves, team totals, double-doubles, first basket.

**ESPN feed facts** (verified against the live feed on 2026-12-22):
- **Prop items:** DraftKings is provider `100`. Each item has `type.name`, `athlete.$ref` (the athlete id is the path segment after `/athletes/`), `odds.american.value` (a string such as `"-119"`, `"+176"`, possibly `"EVEN"`) and `current.target.value` (a float line).
- **Over and under:** the items for one (market, athlete, line) come as an adjacent pair. **The first item is Over and the second is Under.** This was established from line moves: when a line moved up, the first item's odds lengthened. A run that isn't an exact adjacent pair is skipped.
- **Paging:** the response has `pageCount`. Every page must be fetched. If any page fails, the whole game has no lines, never partial lines.
- **Names:** an athlete's name comes from `GET {athlete.$ref}` → `displayName`. Names are cached in `data/props/espn_athletes.json` (`{id: name}`) so each athlete is fetched once.
- **Scoreboard:** `site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates=YYYYMMDD` (an Eastern date) gives the event id, `competitions[0].competitors[].homeAway` and `team.displayName` (mapped with `injuries.ESPN_TEAM`), `status.type.state` (`pre`/`in`/`post`) and the `date` (UTC tip time).
- **Game ids:** an event maps to an NBA `game_id` by (date, home, away) in the games frame. An event that doesn't map is skipped.

**Pricing:**
- `q(odds) = 100/(odds+100)` if odds > 0, else `-odds/(-odds+100)`. `"EVEN"` = +100.
- `p_implied_over = q_over/(q_over+q_under)`.
- Model P(over) = draws > line ÷ (draws > line + draws < line). Draws exactly on the line are pushes and excluded.
- `edge = p_model − p_implied` for the chosen side, which is the side with the larger edge.
- `payout = odds/100` if odds > 0, else `100/−odds`.
- `ev = p_model × payout − (1 − p_model)`.

**Pick rules:**
- Candidates must meet all of these:
  - an enabled market
  - both sides priced
  - matched to an NBA player id on one of the two teams
  - projected minutes ≥ 20
  - not Day-To-Day and not Out
  - game state `pre`
- Each night: edge ≥ `PROPS_MIN_EDGE = 0.05`, `PROPS_MAX_PER_PLAYER = 1`, `PROPS_MAX_PER_GAME = 3`, `PROPS_MAX_PICKS = 10`.
- Never pad the list: if fewer than 10 candidates qualify, show fewer.

**Locking and grading:**
- **Key:** `{date}:{game_id}:{player_id}:{market}`, where `date` is the Eastern game date.
- **Locked when first shown:** the line, odds, side and probabilities are frozen. A later run keeps every locked pick, and those picks count toward all caps. A later run only adds picks for games still `pre`. Picks for past dates are never added.
- **Results:** `win`/`loss`/`push`/`void`. Push means the stat equals the line. Void means one of:
  - the game is final, it has box-score rows, and the player has no row or 0 minutes
  - the game is still not final `PROPS_VOID_AFTER_DAYS = 2` days after its date (postponed)
- **Pending:** a final game with no box-score rows yet stays ungraded.
- **Units:** +payout for a win, −1 for a loss, 0 for a push or void.
- **Separate record:** the props record has its own start date `PROPS_TRACK_FROM`, which Task 9 sets to the launch date. It is never combined with game picks.

**Backtest:**
- Walk-forward over test seasons `BACKTEST_SEASONS` (2018–2025). Each test season trains on seasons `PROPS_FIRST_SEASON = 2016` … s−1.
- **Ship gate:** a base stat is enabled only if the model MAE is below both baselines:
  - last-10 average × (projected minutes ÷ last-10 average minutes)
  - season-to-date average
- A combination market is enabled only if all its stats are.
- Calibration is reported, not gated.

**Data files** under `site/data/`, all validated by pydantic before any write:
- `props.json`: compact.
- `props_log.json`: indented.
- `props_backtest.json`: indented.
- `league.json` stays the last file written.

**Failure isolation:** an ESPN prop-feed failure, or any exception in the props step, never blocks the full daily update. It publishes `props.json` with `available: false` and no new picks. Existing locked picks and the log are kept.

**Exact copy:**
- **Disclaimer:** "Model experiment, not betting advice. 21+. Please gamble responsibly."
- **Lines source:** "Lines: DraftKings via ESPN, as of {h:mm AM/PM}."
- **No lines:** "No prop lines available yet. Picks appear once DraftKings posts them."
- **Lines but no picks:** "No prop clears the model's minimum edge tonight."
- **Record banner:** "Record: {W}-{L}-{P} · {±u.u} units".
- **About note:** "There are no historical prop lines, so the pick record starts on launch day ({date}) and is never back-filled. The backtest measures projections only."

**Runner:**
- **Second launchd job:** `com.celtics.props` runs `scripts/run_update.sh --props-only` daily at 17:00 local.
- **"Already updated today" guard:** applies only to the full run.
- **`--props-only`:**
  - It doesn't refetch NBA history and doesn't run the season simulation.
  - It writes only `props.json` and `props_log.json`.
  - It must finish in a few minutes.

**Never:** `git add .claude/` or `nba_logos_2026-27/`. CI never calls ESPN or NBA.com, so tests use fixtures.

## Review Focus

These failure modes aren't covered by the spec's test list. Each has a test pinned in the owning task.
1. **A game postponed after a pick was locked.** The pick must become `void` 2 days after its date and must not stay pending forever. *(Task 6, `test_grade_postponed_voids_after_two_days`)*
2. **The 5 PM run after early tip-offs.** Picks locked for a game now `in` must stay. No new pick may be added for a started game. *(Task 6, `test_select_skips_started_games_keeps_locked`)*
3. **Box-score lag.** A game marked final whose player rows haven't arrived must stay pending, not void. *(Task 6, `test_grade_pending_without_box_rows`)*
4. **A rookie or a player new to his team with no prior games.** All features must be finite (prior-based), and the projection must not be NaN. *(Task 3, `test_first_career_game_has_finite_features`)*
5. **One prop page failing mid-pagination.** That game gets no lines, never a partial set. The other games are unaffected. *(Task 2, `test_fetch_game_lines_page_failure_drops_game`)*

---

## File Structure

| File | Responsibility |
|---|---|
| `src/celtics/data/parse.py` (modify) | `fg3m`, `fg3a` in `PLAYER_COLUMNS` |
| `src/celtics/data/cache.py` (modify) | refetch cached past seasons that lack `fg3m`; legacy files load with NaN |
| `src/celtics/data/espn_props.py` (create) | ESPN scoreboard + prop-bet fetch and parse, athlete name cache, athlete → player matching |
| `src/celtics/features/props.py` (create) | market constants, team form, out-of-sample margins, point-in-time player-game rows, tonight's roster rows |
| `src/celtics/models/props.py` (create) | minutes + rate models, dispersion, Monte Carlo draws, P(over), save/load |
| `src/celtics/evaluate/props_backtest.py` (create) | walk-forward projections, baselines, MAE table, gate, h2h tuning, calibration |
| `src/celtics/export/props.py` (create) | pricing, candidates, why-lines, selection with locks, grading, record, `props.json` builder |
| `src/celtics/export/schema.py` (modify) | `PropPick`, `PropsFile`, `PropsLog`, `PropsBacktest` |
| `src/celtics/config.py` (modify) | `PROPS_*` constants, `Paths.props_dir` |
| `src/celtics/pipeline.py` (modify) | `_props_step`, `run_props_update`, props in `run_update` and `run_backtest` |
| `src/celtics/cli.py` (modify) | `update --props-only`, `backtest --props` |
| `scripts/run_update.sh`, `scripts/com.celtics.props.plist.template` (create), `scripts/install_launchd.sh` | the 5 PM run |
| `site/props.js` (create), `site/index.html`, `site/app.js`, `site/home.js`, `site/styles.css` | Player Props tab, game projections, About section |
| `tests/fixtures/espn_props.json`, `tests/fixtures/espn_scoreboard.json` (create) | feed fixtures |
| `tests/synth.py` (modify) | `make_players` synthetic box scores |
| `tests/test_espn_props.py`, `tests/test_prop_features.py`, `tests/test_prop_model.py`, `tests/test_props_backtest.py`, `tests/test_props_export.py` (create); `tests/test_parse.py`, `tests/test_cache.py`, `tests/test_pipeline.py` (modify) | tests |

---

### Task 1: 3-pointers in the player logs

**Files:**
- Modify: `src/celtics/data/parse.py`, `src/celtics/data/cache.py`, `tests/factories.py`
- Test: `tests/test_parse.py`, `tests/test_cache.py`

**Interfaces:**
- Produces:
  - `PLAYER_COLUMNS` gains `"fg3m", "fg3a"` right after `"fga"` (float, from raw `FG3M`/`FG3A`).
  - `refresh_players(...)` refetches every past-season file whose parquet lacks `fg3m` (same completeness check and `pause` as a missing file).
  - `load_all_players(raw_dir)` returns NaN `fg3m`/`fg3a` for legacy files instead of failing.
  - `factories.player_rows` defaults `FG3M`/`FG3A` to 0.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_parse.py
def test_playerlog_has_threes():
    raw = pd.DataFrame([player_rows("0022500001", "2025-10-21", "BOS", 1, "A B", 30, pts=12, fg3m=2, fg3a=5)])
    out = playerlog_to_frame(raw, 2025)
    assert out.columns.tolist() == PLAYER_COLUMNS
    assert out.loc[0, "fg3m"] == 2.0 and out.loc[0, "fg3a"] == 5.0

# tests/test_cache.py
def test_refresh_players_refetches_legacy_season_without_threes(tmp_path):
    legacy = <a valid full-size past-season frame> .drop(columns=["fg3m", "fg3a"])
    legacy.to_parquet(player_season_path(tmp_path, 2014))
    calls = []
    refresh_players(tmp_path, date(2015, 11, 1), fetch=<fake recording season into calls>, pause=0)
    assert 2014 in calls
    assert "fg3m" in pd.read_parquet(player_season_path(tmp_path, 2014)).columns

def test_load_all_players_tolerates_legacy_file(tmp_path):
    <write one legacy parquet without fg3m/fg3a>
    out = load_all_players(tmp_path)
    assert out["fg3m"].isna().all() and out.columns.tolist() == PLAYER_COLUMNS
```

Build the full-size frame the way the existing `test_cache.py` refresh tests do: at least `MIN_PAST_TEAMS` teams and `MIN_PAST_GAMES` games.

- [ ] **Step 2: Run them and confirm they fail**

Run: `uv run pytest tests/test_parse.py tests/test_cache.py -q`
Expected: FAIL. `fg3m` is not in the columns, and 2014 is not refetched.

- [ ] **Step 3: Implement**

- Add the two columns to `PLAYER_COLUMNS`, `_PLAYER_STATS`, `empty_players` and the factory.
- In `refresh_players`, treat `not path.exists() or "fg3m" not in pq.read_schema(path).names` as needing a fetch. Use `pyarrow.parquet.read_schema` so the file isn't loaded.
- `load_all_players` reindexes each file to `PLAYER_COLUMNS` before concatenating.

- [ ] **Step 4: Run the whole suite**

Run: `uv run pytest -q && uv run ruff check .`
Expected: all pass. Fix any existing test that builds `PLAYER_COLUMNS` frames by hand.

- [ ] **Step 5: Commit**

```bash
git add src/celtics/data/parse.py src/celtics/data/cache.py tests/factories.py tests/test_parse.py tests/test_cache.py
git commit -m "feat(data): 3-pointers in player logs, refetch legacy seasons"
```

---

### Task 2: ESPN prop lines

**Files:**
- Create: `src/celtics/data/espn_props.py`, `tests/fixtures/espn_props.json`, `tests/fixtures/espn_scoreboard.json`, `tests/test_espn_props.py`
- Modify: `src/celtics/config.py` (`Paths.props_dir` = `root/data/props`)

**Interfaces:**
- Consumes:
  - `with_retries` and `FetchBlockedError` from `data/fetch.py`
  - `ESPN_TEAM` and `normalize_name` from `injuries.py`
  - `MARKETS` from Task 3. To avoid an ordering problem, **this task creates `features/props.py` holding only the market constants below**, and Task 3 extends it.
- Produces:
  - In `features/props.py`:
    - `BASE_STATS = ["pts", "reb", "ast", "fg3m", "stl", "blk"]`
    - `MARKETS: dict[str, tuple[str, ...]]`: key → stats, in the Global Constraints order
    - `ESPN_MARKETS: dict[str, str]`: ESPN `type.name` → key
  - `@dataclass(frozen=True) class EspnEvent: event_id: str; home: str; away: str; state: str; start: str`
  - `parse_scoreboard(raw: dict) -> list[EspnEvent]`: skips events whose teams don't map
  - `parse_prop_bets(items: list[dict]) -> pd.DataFrame`, with columns `athlete_id: str, market: str, line: float, over_odds: int, under_odds: int, updated: str`. Supported markets only. One row per (athlete, market): the main line, meaning the pair whose `|q_over − q_under|` is smallest.
  - `fetch_game_lines(event_id: str, get_json: Callable[[str], dict]) -> pd.DataFrame | None`: all pages, parsed. `None` if any page fails.
  - `athlete_names(ids: list[str], cache_path: Path, get_json) -> dict[str, str]`: reads, fills and writes the cache. A failed lookup is left out and not cached.
  - `match_athletes(lines: pd.DataFrame, names: dict[str, str], home: str, away: str, players: pd.DataFrame, season: int) -> pd.DataFrame`: adds `player_id: int`, `player_name: str` and `team: str`. Rows that can't be matched to exactly one current-season player whose latest team is `home` or `away` are dropped.
  - `@dataclass class PropsFeed: events: list[EspnEvent]; lines: dict[str, pd.DataFrame]  # event_id -> lines; as_of: str | None`
  - `fetch_props_feed(day: date, names_cache: Path, get_json=_get_json) -> PropsFeed | None`: `None` if the scoreboard fails. A game whose lines fail is simply absent from `lines`. `as_of` is the max `updated` across lines.
  - `_get_json(url: str) -> dict`: `requests.get(url, timeout=30)`, `raise_for_status`, wrapped in `with_retries(attempts=3)`.

- [ ] **Step 1: Write the fixtures**

`tests/fixtures/espn_props.json`: `{"count": 9, "pageIndex": 1, "pageSize": 1000, "pageCount": 1, "items": [...]}`. Build the items in the live shape shown in the spec's Constraints. `athlete.$ref` is `http://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/seasons/2027/athletes/{id}?lang=en&region=us`. In order:

1. "Total Points", athlete 6583, line 22.5, `-119` (over)
2. the same, `-107` (under)
3. "Total Steals", athlete 6583, line 1.5, `+176`
4. the same, `-238`
5. "Total Points", athlete 6583, line 24.5, `+150`. This is an alt line.
6. the same, `-190`
7. "Points Milestones", athlete 6583, line 25, `+200`. Unsupported.
8. "Total Assists", athlete 4277905, line 4.5, `EVEN`. An unpaired single, to be skipped.
9. "Team Total Points", no `athlete` key, `team.$ref` set, line 110.5, `-110`

`tests/fixtures/espn_scoreboard.json`: two events trimmed from a real scoreboard.
- `"401910169"`: Toronto Raptors @ Washington Wizards, state `pre`.
- `"401910171"`: Dallas Mavericks @ Golden State Warriors, state `in`.
- Keep only `id`, `date`, `competitions[0].competitors[].{homeAway, team.displayName}` and `competitions[0].status.type.state`.

- [ ] **Step 2: Write the failing tests**

```python
def test_parse_scoreboard():
    ev = parse_scoreboard(load("espn_scoreboard.json"))
    assert [(e.event_id, e.home, e.away, e.state) for e in ev] == [
        ("401910169", "WAS", "TOR", "pre"), ("401910171", "GSW", "DAL", "in")]

def test_parse_prop_bets_pairs_and_main_line():
    df = parse_prop_bets(load("espn_props.json")["items"])
    assert sorted(map(tuple, df[["athlete_id", "market"]].values)) == [("6583", "pts"), ("6583", "stl")]
    pts = df[df.market == "pts"].iloc[0]
    assert (pts.line, pts.over_odds, pts.under_odds) == (22.5, -119, -107)   # closest to even, not the 24.5 alt
    stl = df[df.market == "stl"].iloc[0]
    assert (stl.over_odds, stl.under_odds) == (176, -238)                    # first of pair = over

def test_even_odds_parse_as_plus_100():
    items = [<"Total Assists" pair, athlete 9, line 4.5, "EVEN" then "-120">]
    assert parse_prop_bets(items).iloc[0].over_odds == 100

def test_fetch_game_lines_reads_every_page():
    pages = {1: {"pageCount": 2, "items": items[:4]}, 2: {"pageCount": 2, "items": items[4:6]}}
    df = fetch_game_lines("1", get_json=<returns pages[N] by the page= param>)
    assert set(df.market) == {"pts", "stl"}

def test_fetch_game_lines_page_failure_drops_game():           # Review Focus 5
    def get(url): if "page=2" in url: raise FetchBlockedError("x"); return {"pageCount": 2, "items": items[:4]}
    assert fetch_game_lines("1", get_json=get) is None

def test_athlete_names_cached(tmp_path):
    calls = []
    get = lambda url: calls.append(url) or {"displayName": "Anthony Davis"}
    assert athlete_names(["6583"], tmp_path / "a.json", get) == {"6583": "Anthony Davis"}
    athlete_names(["6583"], tmp_path / "a.json", get)
    assert len(calls) == 1

def test_match_athletes_within_two_teams():
    players = <player log rows: 1 "Anthony Davis" latest team WAS; 2 "Jalen Smith" latest team CHI>
    lines = <rows for athlete "6583" (Anthony Davis) and "99" (Jalen Smith)>
    out = match_athletes(lines, {"6583": "Anthony Davis", "99": "Jalen Smith"}, "WAS", "TOR", players, 2026)
    assert out[["player_id", "team"]].values.tolist() == [[1, "WAS"]]
```

- [ ] **Step 3: Run them and confirm they fail**

Run: `uv run pytest tests/test_espn_props.py -q`
Expected: FAIL with ImportError.

- [ ] **Step 4: Implement `src/celtics/data/espn_props.py` and the market constants**

URLs:
- prop bets: `https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{id}/competitions/{id}/odds/100/propBets?limit=1000&page={n}`
- athletes: the `$ref` with `http://` replaced by `https://`

`match_athletes` uses `normalize_name` against current-season names, and the team is the player's latest `team` in the log.

- [ ] **Step 5: Run the tests and lint**

Run: `uv run pytest tests/test_espn_props.py -q && uv run ruff check .`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/celtics/data/espn_props.py src/celtics/features/props.py src/celtics/config.py tests/fixtures/espn_props.json tests/fixtures/espn_scoreboard.json tests/test_espn_props.py
git commit -m "feat(props): ESPN DraftKings prop line parser"
```

---

### Task 3: Point-in-time player-game features

**Files:**
- Modify: `src/celtics/features/props.py`, `src/celtics/config.py`, `tests/synth.py`
- Test: `tests/test_prop_features.py`

**Interfaces:**
- Consumes:
  - `build_features`, `FEATURES`, `make_model` and `MODEL_NAME` (team model)
  - `player_states` from `features/availability.py` (its `rotation`/`played` per game and team)
  - `p_out` and `match_players` from `injuries.py`
  - `current_player_values`
- Produces (config):
  - `PROPS_FIRST_SEASON = 2016`
  - `PROPS_RATE_PRIOR_MINUTES = 200.0`
  - `PROPS_H2H_SEASONS = 3`
  - `PROPS_DEFAULT_H2H_SHRINK = 300.0` (minutes)
  - `PROPS_H2H_SHRINK_GRID = [100.0, 300.0, 1000.0]`
  - `PROPS_WOWY_MIN_GAMES = 5`
- Produces (features/props.py):
  - `team_form(games) -> pd.DataFrame`, with columns `game_id, team, poss_pre, ortg_pre, drtg_pre`. These are decayed pre-game averages using `NET_DECAY`, and a season starts from the league average.
  - `pregame_margins(feats: pd.DataFrame, model_name: str = MODEL_NAME) -> pd.Series`: game_id → home predicted margin. For season s, it is fit on completed seasons `FIRST_TRAIN_SEASON`…s−1 (out of sample). It is NaN where there is no training data. **The live path does not use it**: it uses `model.predict_margin` on the live features.
  - `prop_rows(games, players, margins: pd.Series, upcoming: pd.DataFrame | None = None) -> pd.DataFrame`:
    - **Rows:** one per (game_id, player_id).
    - **Historical rows:** every player with `min > 0` in a completed game, seasons ≥ `PROPS_FIRST_SEASON`.
    - **Upcoming rows:** every `upcoming` player with `p_out < 1`.
    - **`upcoming` columns:** `game_id, team, player_id, player_name, p_out`. It lists the full rotation of both teams, so it also supplies tonight's absences.
    - **Meta columns:** `game_id, season, date, team, opp, home (bool), player_id, player_name, role ("guard"|"wing"|"big"), dtd (bool: 0 < p_out < 1), top_out_name (str | None)`.
    - **Targets:** `min` and `BASE_STATS`. They are NaN for upcoming rows.
    - **Features:** `MIN_FEATURES` and the per-stat `RATE_FEATURES[stat]`, listed below.
    - **Raw history-vs-opponent columns:** `h2h_minutes` and `h2h_rate_{stat}` (the raw per-minute rate vs this opponent over the last `PROPS_H2H_SEASONS` seasons, before shrinkage).
    - **Helper columns:** `rate_{stat}` (the shrunk rate), `min_l10`, `avg_l10_{stat}`, `avg_season_{stat}`, `opp_allow_{stat}`, `exp_poss`.
  - `with_h2h(rows: pd.DataFrame, shrink: float | None) -> pd.DataFrame`: adds `h2h_{stat}` = `((h2h_minutes·h2h_rate + shrink·rate)/(h2h_minutes + shrink)) / rate − 1`. It is 0 when `shrink is None` (ablation) or `rate == 0`.
  - `upcoming_players(games, players, game_ids: list[str], matched_injuries: pd.DataFrame, season: int, today: date, p_dtd: float) -> pd.DataFrame`. Each team's players come from `current_player_values` with `expected_minutes > 0`. `p_out` comes from `injuries.p_out` with `next_game=True`.

Feature families (exact definitions are the builder's call within these lines; every value uses only games strictly before the row's game):

| Column(s) | Definition |
|---|---|
| `min_l5`, `min_l10` | mean minutes over the player's last 5 / 10 appearances |
| `min_ewm` | exponentially weighted minutes, decay `VALUE_DECAY` per game |
| `min_season` | season-to-date mean minutes (falls back to last season, then 0) |
| `starter` | 1 if top-5 on his team in mean minutes over the team's last 10 games |
| `games_since_return` | his appearances since he last missed a team game, capped at 10 |
| `rest_days`, `b2b` | days since his team's previous game (capped `REST_CAP`); back-to-back flag |
| `team_margin`, `abs_margin` | pre-game margin from his team's side; its absolute value |
| `rate_{stat}` | minutes-weighted per-minute rate, decay `VALUE_DECAY`, shrunk with `PROPS_RATE_PRIOR_MINUTES` toward last season's rate (league role average if none) |
| `season_rate_{stat}` | season-to-date per-minute rate |
| `out_min_share`, `out_fga_share`, `out_reb_share`, `out_ast_share` | missing rotation teammates' recent per-game totals ÷ team per-game totals. History: `player_states` rotation & not played. Live: weighted by `p_out` |
| `wowy_min`, `wowy_pts` | his minutes / pts-per-minute without vs with the highest-minutes missing teammate this + last season, ratio − 1; 0 unless ≥ `PROPS_WOWY_MIN_GAMES` each way |
| `opp_drtg`, `opp_pace` | opponent `drtg_pre`, `poss_pre` from `team_form` |
| `opp_allow_{stat}` | opponent's decayed per-minute allowance to players of his `role`, ÷ the league average for that role |
| `opp_out_min_share`, `opp_out_reb_share` | as `out_*` for the opponent |
| `exp_poss`, `exp_total` | mean of both `poss_pre`; `exp_poss × (ortg_team + drtg_opp + ortg_opp + drtg_team) / 200` |
| `h2h_{stat}` | from `with_h2h` |
| `home` | 1 at home |

`role`: guard if the shrunk `rate_ast ≥ 0.15`, otherwise big if `rate_reb ≥ 0.22`, otherwise wing.
`MIN_FEATURES` covers the minutes, rest, margin, out-share, `wowy_min`, `opp_pace`, `exp_poss` and `home` columns. `RATE_FEATURES[stat]` = `rate_{stat}`, `season_rate_{stat}`, the out-shares, `wowy_pts` (pts only), `opp_drtg`, `opp_allow_{stat}`, `opp_out_*`, `exp_poss`, `exp_total`, `abs_margin`, `h2h_{stat}`, `home`, `starter`.

**Performance:** `prop_rows` over 12 seasons (~330k rows) must finish in under 2 minutes. Use groupby/shift/ewm where possible. The live path passes only seasons ≥ current−`PROPS_H2H_SEASONS`.

- [ ] **Step 1: Add `make_players(games, seed=0) -> pd.DataFrame` to `tests/synth.py`**

- **Rosters:** 10 players per team, ids `team_index*100 + k`. Player k has base minutes `[36,34,32,30,28,20,16,12,10,8][k]` + noise.
- **Rates:** fixed per-minute rates per player, such as pts 0.3–0.8, with `fg3m`/`fg3a` included.
- **Absences:** each player sits out a completed game with probability 0.05.
- **Output:** completed games only, with `PLAYER_COLUMNS`.

- [ ] **Step 2: Write the failing tests**

```python
@pytest.fixture(scope="module")
def league():  # 2015..2017, 2017 current with 15 completed rounds
    games = make_league([2015, 2016, 2017], current=2017); players = make_players(games)
    margins = pregame_margins(build_features(games, players), "ridge")
    return games, players, margins

def test_features_are_point_in_time(league):
    games, players, margins = league
    rows = prop_rows(games, players, margins)
    target = rows[rows.season == 2016].iloc[500]
    bumped = players.copy()
    hit = (bumped.game_id == target.game_id)
    bumped.loc[hit, ["min", "pts", "oreb", "dreb", "ast", "fg3m", "stl", "blk"]] *= 3
    again = prop_rows(games, bumped, margins).set_index(["game_id", "player_id"]).loc[(target.game_id, target.player_id)]
    cols = MIN_FEATURES + sorted({c for f in RATE_FEATURES.values() for c in f if not c.startswith("h2h_")})
    pd.testing.assert_series_equal(again[cols], target[cols], check_names=False)
    assert again["pts"] != target["pts"]                       # the target itself did change

def test_upcoming_rows_have_features_and_no_targets(league):
    games, players, margins = league
    nxt = games[games.home_pts.isna()].iloc[0]
    up = <rows for all 10 players of nxt.home_team and nxt.away_team, p_out 0, except one home player p_out 1 and one p_out 0.5>
    rows = prop_rows(games, players, margins, up)
    tonight = rows[rows.game_id == nxt.game_id]
    assert len(tonight) == 19 and tonight["pts"].isna().all()
    assert tonight.loc[tonight.dtd, "player_id"].tolist() == [<the p_out 0.5 id>]
    assert tonight.loc[tonight.team == nxt.home_team, "out_min_share"].gt(0).all()

def test_first_career_game_has_finite_features(league):        # Review Focus 4
    games, players, margins = league
    nxt = games[games.home_pts.isna()].iloc[0]
    up = <the home rotation plus a new player id 999999, "New Guy", p_out 0>
    row = prop_rows(games, players, margins, up).query("player_id == 999999").iloc[0]
    assert np.isfinite(row[MIN_FEATURES + [f"rate_{s}" for s in BASE_STATS]].astype(float)).all()

def test_with_h2h_shrinks_toward_overall():
    rows = pd.DataFrame({"h2h_minutes": [100.0], "h2h_rate_pts": [0.8], "rate_pts": [0.5], **<other stats 0>})
    assert with_h2h(rows, 300.0)["h2h_pts"].iloc[0] == pytest.approx((100*0.8 + 300*0.5) / 400 / 0.5 - 1)
    assert with_h2h(rows, None)["h2h_pts"].iloc[0] == 0.0

def test_pregame_margins_out_of_sample(league):
    games, players, margins = league
    assert margins[games[games.season == 2015].game_id].isna().all()
    assert margins[games[(games.season == 2016)].game_id].notna().all()
```

- [ ] **Step 3: Run them and confirm they fail**

Run: `uv run pytest tests/test_prop_features.py -q`
Expected: FAIL with ImportError.

- [ ] **Step 4: Implement the functions and config above**

- [ ] **Step 5: Run the tests, then time the real data**

Run: `uv run pytest tests/test_prop_features.py -q && uv run ruff check .`
Expected: PASS.

Run: `uv run python -c "import time;from pathlib import Path;from celtics.data.cache import load_all,load_all_players;from celtics.features.build import build_features;from celtics.features.props import pregame_margins,prop_rows;g=load_all(Path('data/raw'));p=load_all_players(Path('data/raw'));t=time.time();r=prop_rows(g,p,pregame_margins(build_features(g,p)));print(len(r),round(time.time()-t))"`
Expected: about 250k–350k rows in under 120 s. If `data/raw` has no `fg3m` yet, run `uv run celtics fetch` first. That is online, about 15 calls.

- [ ] **Step 6: Commit**

```bash
git add src/celtics/features/props.py src/celtics/config.py tests/synth.py tests/test_prop_features.py
git commit -m "feat(props): point-in-time player-game features"
```

---

### Task 4: Minutes and rate models, Monte Carlo

**Files:**
- Create: `src/celtics/models/props.py`, `tests/test_prop_model.py`
- Modify: `src/celtics/config.py`

**Interfaces:**
- Consumes: `prop_rows` and `with_h2h` columns, `MIN_FEATURES`, `RATE_FEATURES`, `BASE_STATS`, `MARKETS` (Task 3).
- Produces (config): `PROPS_DRAWS = 2000`, `PROPS_GAME_FACTOR_SHAPE = 25.0`.
- Produces (models/props.py):
  - `@dataclass class PropModel`, with these fields:
    - `minutes`: an HGB regressor
    - `min_resid: dict[str, np.ndarray]`: residual samples by bucket `"<15" | "15-25" | "25-32" | "32+"` of predicted minutes
    - `rates: dict[str, object]`: a fitted pipeline per stat
    - `rate_kinds: dict[str, str]`
    - `dispersion: dict[str, float]`: negative-binomial `r` per count stat, and normal `c` for pts where sd = c·√mean
    - `h2h_shrink: float | None`
    - `trained_on: str`
  - `fit_prop_model(rows: pd.DataFrame, rate_kinds: dict[str, str], h2h_shrink: float | None, trained_on: str) -> PropModel`:
    - Trains on rows with `min > 0`.
    - Rate targets are `stat / min`, with weight `min`.
    - `"ridge"` = `StandardScaler`+`Ridge(alpha=1.0)`. `"gbm"` = `HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)`.
  - `PropModel.predict(rows) -> pd.DataFrame`: same index as `rows`, with columns `min_pred` (clipped to [0, 48]), `rate_pred_{stat}` (≥ 0) and `mean_{stat} = min_pred × rate_pred`.
  - `simulate_props(model, rows, n_draws: int = PROPS_DRAWS, seed: int = 0) -> dict[str, np.ndarray]`:
    - **Keys:** `"min"`, each base stat and each `MARKETS` key.
    - **Shape:** each array is (len(rows), n_draws).
    - **Algorithm:**
      - Minutes = `min_pred` + a residual resampled from its bucket, clipped to [0, 48].
      - Game factor `g ~ Gamma(PROPS_GAME_FACTOR_SHAPE, 1/PROPS_GAME_FACTOR_SHAPE)`, shared by all stats in a draw.
      - mean = minutes·rate·g.
      - reb, ast, fg3m, stl and blk are negative binomial with the fitted `r`.
      - pts is `round(max(0, Normal(mean, c·√mean)))`.
      - Combos are sums of the same draws.
      - Everything comes from `np.random.default_rng(seed)`.
  - `p_over(draws: np.ndarray, line: float) -> np.ndarray`: per row, `#(>line)/(#(>line)+#(<line))`. It is 0.5 when every draw is a push.
  - `draw_summary(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: mean, p10, p90 per row.
  - `save_prop_model(model, path)` and `load_prop_model(path)` (joblib, like `models/margin.py`).
- The dispersion fit is the builder's call. Spec: "the negative-binomial dispersion fitting" is left to the builder. Use a method-of-moments fit on training residuals, then check it in Task 5's calibration.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.fixture(scope="module")
def fitted():  # league fixture as in Task 3 (move it to tests/conftest.py as `prop_league`)
    rows = with_h2h(prop_rows(games, players, margins), 300.0)
    train = rows[rows.season == 2016]
    return fit_prop_model(train, {s: "ridge" for s in BASE_STATS}, 300.0, "2017-01-01"), rows[rows.season == 2017].head(50)

def test_draws_reproducible_with_seed(fitted):
    model, rows = fitted
    a, b = simulate_props(model, rows, 500, seed=7), simulate_props(model, rows, 500, seed=7)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["pts"], simulate_props(model, rows, 500, seed=8)["pts"])

def test_combos_are_sums_of_components(fitted):
    model, rows = fitted
    d = simulate_props(model, rows, 300, seed=1)
    for key, stats in MARKETS.items():
        assert np.array_equal(d[key], sum(d[s] for s in stats))

def test_stats_positively_correlated_within_player(fitted):
    model, rows = fitted
    d = simulate_props(model, rows.head(5), 4000, seed=2)
    assert np.corrcoef(d["pts"][0], d["ast"][0])[0, 1] > 0

def test_p_over_excludes_pushes():
    draws = np.array([[3, 3, 4, 2, 5]])
    assert p_over(draws, 3.0)[0] == pytest.approx(2 / 3)
    assert p_over(np.array([[3, 3]]), 3.0)[0] == 0.5

def test_predict_means_match_draw_means(fitted):
    model, rows = fitted
    pred = model.predict(rows)
    d = simulate_props(model, rows, 4000, seed=3)
    assert np.allclose(d["min"].mean(1), pred["min_pred"], atol=1.5)
    assert np.allclose(d["reb"].mean(1), pred["mean_reb"], rtol=0.15, atol=0.3)
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `uv run pytest tests/test_prop_model.py -q`
Expected: FAIL with ImportError.

- [ ] **Step 3: Implement `src/celtics/models/props.py`**

- [ ] **Step 4: Run the tests and lint**

Run: `uv run pytest tests/test_prop_model.py tests/test_prop_features.py -q && uv run ruff check .`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/celtics/models/props.py src/celtics/config.py tests/test_prop_model.py tests/conftest.py tests/test_prop_features.py
git commit -m "feat(props): minutes and rate models with Monte Carlo draws"
```

---

### Task 5: Props backtest and ship gate

**Files:**
- Create: `src/celtics/evaluate/props_backtest.py`, `tests/test_props_backtest.py`
- Modify: `src/celtics/export/schema.py`, `src/celtics/pipeline.py`, `src/celtics/cli.py`, `src/celtics/config.py`

**Interfaces:**
- Consumes: Tasks 3–4.
- Produces (config): `PROPS_CALIBRATION_SAMPLE = 20_000`.
- Produces (evaluate/props_backtest.py):
  - `walk_forward_props(rows, test_seasons, rate_kinds, h2h_shrink) -> pd.DataFrame`:
    - **Scope:** one row per test-season player-game with `min > 0` and at least 3 earlier appearances that season.
    - **Columns:** `season, game_id, player_id`, plus for every `MARKETS` key: `actual_{m}, pred_{m}, l10_{m}, season_{m}`.
    - **Combos:** each column is the sum of its stats' columns.
    - **Baselines:** `l10` = `avg_l10 × min_pred/min_l10` (just `avg_l10` when `min_l10 == 0`). `season` = `avg_season`.
  - `mae_table(preds) -> dict[str, dict]`: market → `{"model", "last10", "season", "n"}`.
  - `enabled_markets(mae) -> list[str]`: base stats whose model MAE is below both baselines, plus combos whose stats all pass, in `MARKETS` order.
  - `choose_rate_kinds(rows, test_seasons) -> tuple[dict[str, str], dict]`: runs the walk-forward with every stat on `"ridge"` and then on `"gbm"`, using `PROPS_DEFAULT_H2H_SHRINK`. For each stat it picks the lower-MAE kind, and returns the per-kind MAE too.
  - `choose_h2h(rows, test_seasons, rate_kinds) -> tuple[float | None, list[dict]]`: tries `None` and each value in `PROPS_H2H_SHRINK_GRID`, scored by the mean over base stats of model MAE ÷ season-baseline MAE. It picks the lowest score; ties go to the larger shrink, and `None` counts as the largest. It returns `[{"shrink": k, "mae": {stat: v}}]`.
  - `calibration(rows, test_seasons, rate_kinds, h2h_shrink, seed=0) -> list[dict]`:
    - **Sample:** `PROPS_CALIBRATION_SAMPLE` test rows, chosen with `seed`.
    - **Synthetic line:** `round(avg_l10*2)/2`.
    - **Markets:** base stats only.
    - **Binning:** `p_over` from `PROPS_DRAWS` draws, put in 10-point bins.
    - **Output:** `[{"bin_lo", "bin_hi", "n", "predicted", "observed"}]`. "observed" is the over rate excluding pushes. Bins with n = 0 are dropped.
- Produces (schema): `PropsBacktest` with these fields:
  - `generated_at: str`
  - `test_seasons: list[int]`
  - `train_from: int`
  - `rate_models: dict[str, Literal["ridge", "gbm"]]` (keys = `BASE_STATS`)
  - `h2h_shrink_minutes: float | None`
  - `h2h: list[{shrink: float | None, mae: dict[str, float]}]`
  - `mae: dict[str, {model, last10, season: float; n: int}]`
  - `enabled_markets: list[str]` (each in `MARKETS`)
  - `calibration: list[CalibrationBin-like {bin_lo, bin_hi, n, predicted, observed}]`
  - `note: str`
- Produces (pipeline):
  - `run_props_backtest(paths, today, offline=False, test_seasons=BACKTEST_SEASONS, now=None) -> dict`: writes `site/data/props_backtest.json` (indented).
  - `read_props_config(paths) -> tuple[list[str], dict[str, str], float | None]`: returns (enabled markets, rate kinds, h2h shrink). With no file it is `([], {s: "gbm"}, PROPS_DEFAULT_H2H_SHRINK)`.
- Produces (CLI):
  - `celtics backtest` runs both backtests.
  - `celtics backtest --props` runs only the props backtest and prints one line per market: `pts  model=4.91 last10=5.20 season=5.35 ON`.

- [ ] **Step 1: Write the failing tests**

```python
def test_enabled_markets_gate():
    mae = {m: {"model": 1.0, "last10": 2.0, "season": 2.0, "n": 10} for m in MARKETS}
    mae["ast"]["model"] = 2.5                          # ast fails
    assert enabled_markets(mae) == ["pts", "reb", "fg3m", "stl", "blk", "pts_reb"]   # pts_ast, ast_reb, pra drop

def test_walk_forward_props_is_out_of_sample(prop_league):
    rows = <prop_rows on the synthetic league>
    out = walk_forward_props(rows, [2017], {s: "ridge" for s in BASE_STATS}, 300.0)
    assert set(out.season) == {2017}
    assert (out["actual_pra"] == out["actual_pts"] + out["actual_reb"] + out["actual_ast"]).all()
    # the model fit for 2017 never saw 2017: refit on rows without 2017 gives identical predictions
    assert <predictions equal to fit_prop_model(rows[rows.season < 2017], ...).predict(test rows)>

def test_calibration_bins_shape(prop_league):
    bins = calibration(rows, [2017], {s: "ridge" for s in BASE_STATS}, 300.0, seed=0)
    assert all(0 <= b["bin_lo"] < b["bin_hi"] <= 1 and b["n"] > 0 for b in bins)

# this one goes in tests/test_pipeline.py, which owns the repo_players fixture
def test_run_props_backtest_writes_valid_file(repo_players):
    report = run_props_backtest(repo_players, <today>, offline=True, test_seasons=[<last completed synthetic season>])
    PropsBacktest.model_validate(json.loads((repo_players.site_data / "props_backtest.json").read_text()))
    assert set(report["rate_models"]) == set(BASE_STATS)
```

Make sure the `repo_players` fixture in `tests/test_pipeline.py` writes `make_players` box scores with `fg3m`. If it uses its own player builder, add `fg3m`/`fg3a` there.

- [ ] **Step 2: Run them and confirm they fail**

Run: `uv run pytest tests/test_props_backtest.py -q`
Expected: FAIL with ImportError.

- [ ] **Step 3: Implement the module, schema, pipeline functions and CLI flag**

The `note` text is the "About note" from the Global Constraints, with `{date}` set to `PROPS_TRACK_FROM`. Add `PROPS_TRACK_FROM = "2027-01-01"` to config as a placeholder; Task 9 sets the real value.

- [ ] **Step 4: Run the tests and lint**

Run: `uv run pytest -q && uv run ruff check .`
Expected: PASS.

- [ ] **Step 5: Run the real backtest (local data, not committed yet)**

Run: `uv run celtics backtest --props --offline`
Expected: it prints 10 market lines. Record in the task report which markets are ON and the calibration bins with n ≥ 200 that miss by more than 3 points. Don't commit `site/data/props_backtest.json` here; Task 9 regenerates it.

If **no** base stat passes, stop and report: the gate would ship nothing, and that is the user's decision.

- [ ] **Step 6: Commit**

```bash
git add src/celtics/evaluate/props_backtest.py src/celtics/export/schema.py src/celtics/pipeline.py src/celtics/cli.py src/celtics/config.py tests/test_props_backtest.py tests/test_pipeline.py
git commit -m "feat(props): walk-forward backtest and market gate"
```

---

### Task 6: Pricing, picks, locking, grading

**Files:**
- Create: `src/celtics/export/props.py`, `tests/test_props_export.py`
- Modify: `src/celtics/export/schema.py`, `src/celtics/config.py`

**Interfaces:**
- Consumes: `MARKETS`, `p_over` and `draw_summary`.
- Produces (config):
  - `PROPS_MIN_EDGE = 0.05`
  - `PROPS_MAX_PICKS = 10`
  - `PROPS_MAX_PER_GAME = 3`
  - `PROPS_MAX_PER_PLAYER = 1`
  - `PROPS_MIN_MINUTES = 20.0`
  - `PROPS_VOID_AFTER_DAYS = 2`
- Produces (schema):
  - `PropPick` fields:
    - `key, date, game_id: str`
    - `player_id: int`
    - `player_name, team, opp: str`
    - `home: bool`
    - `market: str` (a `MARKETS` key)
    - `side: Literal["over", "under"]`
    - `line: float`
    - `odds: int`
    - `p_model, p_implied, edge, ev, proj: float`
    - `why: list[str]`
    - `shown_at: str`
    - `result: Literal["win", "loss", "push", "void"] | None`
    - `actual: float | None`
    - `units: float | None`
  - `PropsLog = TypeAdapter(list[PropPick])`.
  - `PropsRecord`: `since: str; wins, losses, pushes, voids: int; units: float`.
  - `PropsFile` fields:
    - `generated_at: str`
    - `date: str`
    - `lines_as_of: str | None`
    - `available: bool`
    - `enabled_markets: list[str]`
    - `picks: list[PropPick]`
    - `projections: list[GameProjection]`
    - `record: PropsRecord`
    - `yesterday: {date: str, picks: list[PropPick], wins, losses, pushes: int, units: float}`
  - `GameProjection` fields:
    - `game_id, home, away: str`
    - `players: list[{player_id: int, name, team: str, min: float, dtd: bool, stats: dict[str, {mean, p10, p90: float, line: float | None, p_over: float | None}]}]`
    - `stats` keys are `MARKETS` keys.
- Produces (export/props.py):
  - `implied(odds: int) -> float`, `payout(odds: int) -> float`, `no_vig(over_odds, under_odds) -> tuple[float, float]`
  - `price(p_model_over: float, over_odds: int, under_odds: int) -> dict`: keys `side, p_model, p_implied, edge, ev, odds`, for the better side.
  - `pick_key(date: str, game_id: str, player_id: int, market: str) -> str`
  - `candidates(table: pd.DataFrame, enabled: list[str]) -> pd.DataFrame`:
    - **Input:** one row per (game, player, market) with a line. Columns:
      - `date, game_id, player_id, player_name, team, opp, home, market`
      - `line, over_odds, under_odds`
      - `p_over, proj, min_pred, dtd, state, why`
    - **Output:** the rows passing the candidate filters, priced with `price(...)`, plus columns `side, p_model, p_implied, edge, ev, odds`.
  - `select_picks(cands: pd.DataFrame, locked: list[dict], shown_at: str) -> list[dict]`:
    - Returns only the **new** picks.
    - Ranks by edge, descending; ties break by `key`.
    - Applies `PROPS_MIN_EDGE`.
    - The caps count the locked picks for the same date.
    - Total picks = locked + new ≤ `PROPS_MAX_PICKS`.
  - `grade_picks(log: list[dict], games: pd.DataFrame, players: pd.DataFrame, today: date) -> list[dict]`: grades the ungraded picks per the Global Constraints and returns a new list.
  - `props_record(log, since: str) -> dict` and `yesterday_block(log, today: date) -> dict`.
  - `why_lines(row: pd.Series, side: str, league: pd.DataFrame) -> list[str]`, the top factors:
    - **Inputs:** `row` is a `prop_rows` row joined with predictions. `league` holds the same-date rows, which are used to rank opponents.
    - **Candidate factors:**
      - **minutes:** "minutes {min_pred:.0f} ({top_out_name} out)" if `top_out_name`, otherwise "minutes {x} (usual {min_l10:.0f})". Shown when |Δ| ≥ 2.
      - **opponent:** "{OPP} allows {nth}-most to {role}s", or "-fewest". Shown when the ratio is off 1 by ≥ 5%.
      - **pace:** "pace {±n}", the possessions vs the league average. Shown when |Δ| ≥ 2.
      - **history vs the opponent:** "{h2h:+.0%} vs {OPP} in recent seasons". Shown when |h2h| ≥ 0.10.
      - **back-to-back:** "back-to-back".
    - **Effect sizes:**
      - minutes: Δmin·rate_pred
      - opponent and history: (ratio−1)·proj
      - pace: Δposs/avg·proj
      - back-to-back: −0.05·proj
    - **Selection:** keep the 2 or 3 factors with the largest |effect| whose sign agrees with the side.
  - `props_file(...) -> dict`: assembles the `PropsFile` dict. The pipeline passes `generated_at, today, lines_as_of, available, enabled, picks_today, projections, log`.

- [ ] **Step 1: Write the failing tests**

```python
def test_no_vig_and_edge():
    po, pu = no_vig(-110, -110)
    assert po == pytest.approx(0.5) and pu == pytest.approx(0.5)
    p = price(0.60, -110, -110)
    assert p["side"] == "over" and p["edge"] == pytest.approx(0.10)
    assert p["ev"] == pytest.approx(0.60 * (100 / 110) - 0.40)
    assert price(0.30, +150, -190)["side"] == "under"

def test_candidate_filters():
    t = _table([  # helper builds full rows; defaults pass every filter
        dict(player_id=1), dict(player_id=2, min_pred=19.9), dict(player_id=3, dtd=True),
        dict(player_id=4, market="ast"), dict(player_id=5, state="in"), dict(player_id=6, under_odds=None)])
    assert candidates(t, enabled=["pts"]).player_id.tolist() == [1]

def test_select_caps_and_min_edge():
    c = _cands([dict(player_id=1, game_id="A", market="pts", edge=.20),
                dict(player_id=1, game_id="A", market="reb", edge=.19),                                  # 1 per player
                dict(player_id=2, game_id="G", edge=.18), dict(player_id=3, game_id="G", edge=.17),
                dict(player_id=4, game_id="G", edge=.16), dict(player_id=5, game_id="G", edge=.15),     # 3 per game
                dict(player_id=6, game_id="B", edge=.049)])                                              # below min
    picks = select_picks(c, [], "t")
    assert [(p["player_id"], p["market"]) for p in picks] == [(1, "pts"), (2, "pts"), (3, "pts"), (4, "pts")]  # edge order

def test_fewer_than_ten_is_not_padded():
    assert len(select_picks(_cands([dict(player_id=i, game_id=f"G{i}", edge=.06) for i in range(4)]), [], "t")) == 4

def test_locked_picks_hold_slots_and_caps():
    locked = [_pick(player_id=i, game_id=f"G{i}") for i in range(9)] + [_pick(player_id=99, game_id="G")]
    c = _cands([dict(player_id=50, game_id="X", edge=.3), dict(player_id=51, game_id="Y", edge=.2),
                dict(player_id=99, market="reb", game_id="G", edge=.4)])  # 99 already picked
    assert [p["player_id"] for p in select_picks(c, locked, "t")] == []   # 10 already: no room

def test_select_skips_started_games_keeps_locked():             # Review Focus 2
    locked = [_pick(player_id=1, game_id="E")]
    c = candidates(_table([dict(player_id=2, game_id="E", state="in"), dict(player_id=3, game_id="L")]), ["pts"])
    new = select_picks(c, locked, "t")
    assert [p["player_id"] for p in new] == [3]

def test_grade_win_loss_push_void():
    games = make_games([("G", 2026, "2026-12-22", "BOS", "NYK", 110, 100)])
    players = <rows for G: pid 1 pts 30 min 35; pid 2 pts 20 min 30; pid 3 min 0>
    log = [_pick(player_id=1, line=27.5, side="over", odds=-110), _pick(player_id=2, line=20.0, side="over"),
           _pick(player_id=3, line=10.5), _pick(player_id=4, line=10.5)]
    g = grade_picks(log, games, players, date(2026, 12, 23))
    assert [p["result"] for p in g] == ["win", "push", "void", "void"]
    assert g[0]["units"] == pytest.approx(100 / 110) and g[0]["actual"] == 30
    assert props_record(g, "2026-12-01") == {"since": "2026-12-01", "wins": 1, "losses": 0, "pushes": 1, "voids": 2, "units": pytest.approx(100 / 110)}

def test_grade_combo_market_uses_sum():
    <pid 1 pts 20 reb 8 ast 5; pick market "pra" line 32.5 over → win with actual 33>

def test_grade_pending_without_box_rows():                      # Review Focus 3
    games = make_games([("G", 2026, "2026-12-22", "BOS", "NYK", 110, 100)])
    assert grade_picks([_pick()], games, empty_players(), date(2026, 12, 23))[0]["result"] is None

def test_grade_postponed_voids_after_two_days():                # Review Focus 1
    games = make_games([("G", 2026, "2026-12-22", "BOS", "NYK", None, None)])
    assert grade_picks([_pick()], games, empty_players(), date(2026, 12, 23))[0]["result"] is None
    assert grade_picks([_pick()], games, empty_players(), date(2026, 12, 24))[0]["result"] == "void"

def test_why_lines_agree_with_side():
    row = <min_pred 37, min_l10 33, top_out_name "Jaylen Brown", rate_pred_pts .8, opp_allow_pts 1.12, ... proj 31>
    assert why_lines(row, "over", league)[0] == "minutes 37 (Jaylen Brown out)"
    assert all("Brown" not in w for w in why_lines(row, "under", league))

def test_props_file_validates():
    PropsFile.model_validate(props_file(<generated_at, today, None, False, [], [], [], []>))
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `uv run pytest tests/test_props_export.py -q`
Expected: FAIL with ImportError.

- [ ] **Step 3: Implement `src/celtics/export/props.py`, the schema models and the config**

- [ ] **Step 4: Run the tests and lint**

Run: `uv run pytest tests/test_props_export.py -q && uv run ruff check .`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/celtics/export/props.py src/celtics/export/schema.py src/celtics/config.py tests/test_props_export.py
git commit -m "feat(props): pricing, picks with locking, grading and record"
```

---

### Task 7: Pipeline, `--props-only` and the 5 PM run

**Files:**
- Modify: `src/celtics/pipeline.py`, `src/celtics/cli.py`, `scripts/run_update.sh`, `scripts/install_launchd.sh`, `tests/test_pipeline.py`
- Create: `scripts/com.celtics.props.plist.template`

**Interfaces:**
- Consumes: everything above. `fetch_props_feed` is imported into `celtics.pipeline` so tests can monkeypatch `celtics.pipeline.fetch_props_feed`.
- Produces (pipeline.py):
  - `load_or_train_props(rows, paths, today, rate_kinds, h2h_shrink, force=False) -> PropModel`:
    - **Cache:** `data/models/props.joblib`.
    - **Retrains when** any of these holds:
      - the model is older than `RETRAIN_DAYS`
      - its `rate_kinds` or `h2h_shrink` differ from the config
      - `force` is set
    - **Training rows:** completed rows, seasons ≥ `PROPS_FIRST_SEASON`.
  - `_props_step(paths, today, season, games, players, feats, model, matched, p_dtd, generated_at) -> tuple[dict, list[dict]]`. It returns `(props, props_log)`. In order:
    1. Read and grade `props_log.json`.
    2. Read the config.
    3. Fetch the feed for `today`.
    4. Build `upcoming_players` for today's events that map to game_ids.
    5. Take margins from `model.predict_margin` on those games' rows in `feats`.
    6. Build the props rows (from seasons ≥ season − `PROPS_H2H_SEASONS`).
    7. Predict, then simulate with seed `int(today.strftime("%Y%m%d"))`.
    8. Build the projections for every today game.
    9. Build candidates from the matched lines, then select and lock.
    10. Assemble `props_file`.
    - **Feed `None` or no lines:** `available=False`, no new picks, projections still built.
    - **Any exception after grading:** log it, then return `props_file` with `available=False`, `projections=[]`, today's locked picks and the graded log.
  - `run_update(..., props_only: bool = False)`. With `props_only=True` it calls `run_props_update` and returns its props dict.
    - The full run validates `PropsFile` and `PropsLog` with the other outputs.
    - It writes `props.json` (compact) and `props_log.json` before `league.json`.
  - `run_props_update(paths, today, now=None) -> dict`:
    - Uses cached data only: `load_all`, `load_all_players`, no refresh.
    - Loads the injury feed.
    - Loads the team model with `load_model`, with no training. If the team model is missing, it raises `DataValidationError("no trained team model; run a full update first")`.
    - Builds features and applies live availability, as `run_update` does.
    - Runs `_props_step`, validates, and writes only `props.json` and `props_log.json`.
- Produces (CLI): `celtics update --props-only` prints `props: {n} picks ({available|no lines})`.
- Produces (runner):
  - `run_update.sh [--force] [--props-only]`, flags in any order. With `--props-only`, it:
    - skips the "already updated today" guard
    - runs `uv run celtics update --props-only`
    - commits with `data: props update $(date +%F)`
  - `com.celtics.props.plist.template`: a copy of the update template with label `com.celtics.props`, an extra `--props-only` argument, Hour 17, Minute 0, and the log at `~/Library/Logs/celtics-props.log`.
  - `install_launchd.sh` installs both plists.

- [ ] **Step 1: Write the failing tests** (in `tests/test_pipeline.py`, reusing the `repo_players` fixture)

```python
def _feed_for(repo, lines_ok=True):
    <PropsFeed with one EspnEvent mapping to the first unplayed game (state "pre"), lines for its two
     highest-minute home players on market "pts" (line 10.5, -110/-110) if lines_ok else {}>

def test_full_update_writes_props(repo_players, monkeypatch):
    monkeypatch.setattr("celtics.pipeline.fetch_props_feed", lambda day, cache, **k: _feed_for(repo_players))
    <write a props_backtest.json enabling all markets>
    run_update(repo_players, TODAY, offline=True, n_sims=50)
    props = json.loads((repo_players.site_data / "props.json").read_text())
    PropsFile.model_validate(props)
    assert props["available"] is True and props["projections"]
    assert all(p["key"] in {q["key"] for q in json.loads((repo_players.site_data / "props_log.json").read_text())} for p in props["picks"])

def test_feed_failure_still_publishes(repo_players, monkeypatch):
    monkeypatch.setattr("celtics.pipeline.fetch_props_feed", lambda *a, **k: None)
    run_update(repo_players, TODAY, offline=True, n_sims=50)
    props = json.loads((repo_players.site_data / "props.json").read_text())
    assert props["available"] is False and props["picks"] == []
    assert (repo_players.site_data / "league.json").exists()

def test_props_exception_does_not_block_update(repo_players, monkeypatch):
    monkeypatch.setattr("celtics.pipeline.upcoming_players", <raises RuntimeError>)
    run_update(repo_players, TODAY, offline=True, n_sims=50)
    assert json.loads((repo_players.site_data / "props.json").read_text())["available"] is False

def test_props_only_does_not_touch_season_files(repo_players, monkeypatch):
    monkeypatch.setattr("celtics.pipeline.fetch_props_feed", lambda day, cache, **k: _feed_for(repo_players))
    run_update(repo_players, TODAY, offline=True, n_sims=50)
    before = {p: p.read_bytes() for p in repo_players.site_data.rglob("*.json") if p.name not in ("props.json", "props_log.json")}
    monkeypatch.setattr("celtics.pipeline.refresh", <raises AssertionError("refetched")>)
    run_update(repo_players, TODAY, props_only=True)
    assert {p: p.read_bytes() for p in before} == before

def test_props_only_keeps_locked_picks(repo_players, monkeypatch):
    <first run with lines → k picks; second props_only run whose feed has different odds → same keys, same odds as first run>
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `uv run pytest tests/test_pipeline.py -q -k props`
Expected: FAIL.

- [ ] **Step 3: Implement the pipeline and CLI**

Network access goes only through a `props_fetch: Callable[[date, Path], PropsFeed | None] | None = None` keyword on `run_update` and `run_props_update`, which is passed down to `_props_step`.
- **Default (`None`):** use `fetch_props_feed(today, paths.props_dir / "espn_athletes.json")`. When `offline=True`, use no feed.
- **Tests:** pass `props_fetch=` explicitly. Read the `monkeypatch.setattr("celtics.pipeline.fetch_props_feed", f)` lines in Step 1 as `props_fetch=f` on the `run_update` call.
- **`test_props_exception_does_not_block_update`:** this one still monkeypatches `celtics.pipeline.upcoming_players`.

- [ ] **Step 4: Update the runner scripts and check them**

Run: `bash -n scripts/run_update.sh && bash -n scripts/install_launchd.sh && plutil -lint <(sed -e 's|__REPO__|/x|g' -e 's|__HOME__|/y|g' scripts/com.celtics.props.plist.template)`
Expected: no syntax errors, and `OK` from plutil.

- [ ] **Step 5: Run the full suite and lint**

Run: `uv run pytest -q && uv run ruff check .`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/celtics/pipeline.py src/celtics/cli.py scripts/run_update.sh scripts/install_launchd.sh scripts/com.celtics.props.plist.template tests/test_pipeline.py
git commit -m "feat(props): daily props step, --props-only run, 5 PM launchd job"
```

---

### Task 8: Player Props tab, game projections, About

**Files:**
- Create: `site/props.js`
- Modify: `site/index.html` (load `props.js` after `home.js`; add an About section), `site/app.js` (a `NAV_LEAD` entry), `site/home.js` (the projections table on the game page), `site/styles.css`

**Interfaces:**
- Consumes:
  - `registerView`, `loadJson`, `el`, `guarded`, `pct`, `teamName`, `teamMark` and `NAV_LEAD` from `app.js`
  - `props.json` and `props_backtest.json` (Tasks 5–6 schemas)
- Produces:
  - `NAV_LEAD = [Home, { view: "props", label: "Player Props", href: "#/props" }]`
  - `registerView("props", renderProps)`
  - `renderGameProjections(gameId, container)` in `props.js`, called by `home.js` `renderGameBody` for games that aren't final
  - `renderPropsBacktest(t)`, called by `renderAbout`

**Player Props view** (`#/props`), top to bottom:
1. **Title row:** "Player Props · {weekday, Mon D}", with the record banner on the right ("Record: W-L-P · ±u.u units", since `record.since`).
2. **Disclaimer line**, then the lines-source line. Use the exact copy from the Global Constraints. Show the time from `lines_as_of` in local h:mm AM/PM.
3. **Picks list:**
   - **Each pick:** rank, player (team abbr) vs/@ opp, `OVER|UNDER {line} {MARKET LABEL}`, odds, `proj {proj:.1f} · {p_model%} vs {p_implied%} · edge +{edge×100:.0f}`.
   - **Why line:** `Why: ` followed by `why.join(" · ")`.
   - **Market labels:** PTS, REB, AST, 3PM, STL, BLK, PTS+REB, PTS+AST, AST+REB, PRA.
   - **Empty states:** `available=false` shows the no-lines copy. `available` with no picks shows the "Lines but no picks" copy.
4. **"Yesterday · W-L-P (±u.uu)" section:** each graded pick with ✓ / ✗ / push / void and `actual`, reusing the existing `resultMark` look.

**Game page:**
- A "Player projections" section with one table per team.
- **Columns:** Player, MIN, PTS, REB, AST, 3PM, STL, BLK, PRA.
- **Cells:** the mean to 1 decimal. Where a DraftKings line exists, add a muted `line {x}` under it.
- **Day-To-Day players:** marked "DTD".
- **Hidden when** `props.json` fails to load or has no projection for the game.

**About:**
- A new section "Player props backtest" after the existing backtest.
- **Note:** `props_backtest.note`.
- **MAE table:** Market, Model, Last-10 baseline, Season baseline, Offered (✓/—).
- **Rate-model line:** "Rate models: pts ridge · reb gbm …".
- **Calibration:** a Plot chart in the same style as the existing calibration chart.
- **Hidden** when the file fails to load.

- [ ] **Step 1: Make sample data for the renders**

Make a scratch copy of `site/` with:
- a hand-written `data/props.json` holding 3 picks, 1 yesterday pick of each result, and projections for one slate game id
- `data/props_backtest.json`
- a no-lines variant at `data/props-empty.json`

Per R6, there are no test hooks in production code. Swap the files in the scratch copy.

- [ ] **Step 2: Implement `props.js` and the hooks**

- [ ] **Step 3: Verify**

Run: `node --check site/props.js site/app.js site/home.js`
Expected: no output.

Render headless with Chrome (`--headless --screenshot --window-size=1280,2000`) from the scratch copy served on a free port:
- `#/props` with picks, light and dark
- `#/props` with the no-lines file
- `#/game/{id}` with projections, dark
- `#/about`, light

Expected: none says "could not be drawn", and the copy matches the Global Constraints. Check the dark/light toggle through `localStorage` `theme` via a scratch `seed.html`.

- [ ] **Step 4: Commit**

```bash
git add site/props.js site/index.html site/app.js site/home.js site/styles.css
git commit -m "feat(site): Player Props tab, game projections, props backtest on About"
```

---

### Task 9: Launch

**Files:**
- Modify: `src/celtics/config.py` (`PROPS_TRACK_FROM`), `README.md`, `site/data/*`

- [ ] **Step 1: Set the launch date**

Set `PROPS_TRACK_FROM` to the date this step runs (ISO). Update the matching test expectations if any assert the placeholder.

- [ ] **Step 2: Refresh the data and run the backtest online**

Run: `uv run celtics fetch && uv run celtics backtest --props`
Expected:
- every `data/raw/players_*.parquet` has `fg3m`
- `site/data/props_backtest.json` is written
- ≥ 1 market is enabled

If none is enabled, stop and ask the user.

- [ ] **Step 3: Run the full update and a props-only update online**

Run: `uv run celtics update && uv run celtics update --props-only`
Expected: both exit 0, and `props.json` has `available` true if DraftKings has posted lines, with picks ≤ 10. Check:
- `du -ch site/data/props*.json`: the total is under 300 KB
- the picks respect the caps (≤ 3 per game, 1 per player)

- [ ] **Step 4: Rewrite the README section**

Add "Player props" to the README:
- what is projected
- the gate
- the separate record
- the 5 PM run
- the disclaimer

- [ ] **Step 5: Run the full suite, lint and renders**

Run: `uv run pytest -q && uv run ruff check . && node --check site/*.js`
Expected: PASS. Repeat Task 8's headless renders against the real `site/data`.

- [ ] **Step 6: Commit and push**

```bash
git add src/celtics/config.py README.md site/data tests
git commit -m "data: player props launch"
git push -u origin feature/player-props
```

- [ ] **Step 7: Install the 5 PM job, which needs the user**

After the merge to `main`, the runner clone `~/celtics-runner` must pull `main` and run `scripts/install_launchd.sh`. That adds `com.celtics.props`. Ask the user before installing.
