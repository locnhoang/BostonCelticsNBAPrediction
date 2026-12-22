# Player Props — Design

**Date:** 2026-12-22
**Status:** Approved 2026-12-22, pending implementation plan
**Builds on:**
- `2026-11-18-league-wide-design.md`: Home slate, game detail, the extension point for new top-bar tabs, the Mac daily runner.
- `2026-11-13-injury-adjustments-design.md`: player logs, rotation/absence detection, ESPN injury feed, name matching.

This project starts after the league-wide site is merged to `main`.

## Intent

Recommend the **10 strongest player-prop picks each night** across the NBA slate. The model also projects every rotation player in every game. Each pick is the model's view against the real DraftKings line, graded the next day, with a public running record.

The user wants it for three reasons: their own use, fans visiting the site, and the portfolio. They asked for the most accurate picks possible, weighing recent form, history against the opponent, and anything else that matters.

## Goals

1. **Projections:** for every rotation player in every slate game, a projected distribution for each supported stat.
2. **Picks:** each night, the 10 props where the model's probability beats DraftKings' no-vig probability by the most. Each pick is over or under, with line, odds, projection, probability and edge.
3. **Grading:** every pick is graded the next morning (win/loss/push/void). The tab shows a running record and units won or lost at the listed odds.
   - This props record is **separate** from the game-pick record on Home and the team pages (user's decision). It has its own W-L-P, its own start date (props launch day), and its own place at the top of the Player Props tab. The two records are never combined.
4. **Validation:** the model is tested on past seasons before launch. Each stat is offered only if it beats simple baselines.

## Non-goals

- Milestones, double-doubles, first basket, quarter and half markets, and team totals.
- Player-vs-defender matchup data. The user chose history vs teams, not individual defenders.
- Parlays, bet sizing beyond flat 1-unit grading, and any betting integration.
- Live or in-game updates.

## Anti-goals

- **Picks that look backtested but aren't.** There are no historical prop lines. The pick record starts on launch day and is never back-filled. Past-season tests measure projections only, and the site says so.
- **Picks on players whose minutes are a coin flip.** Players listed Day-To-Day on the ESPN feed are never picked. (The feed only has Out and Day-To-Day; anything else ESPN sends is already folded into Day-To-Day by `injuries.py`, so this is the same set the user agreed to exclude.) There is no data source for announced minutes limits; instead the minutes model uses "games since returning from an absence" (controller's call).
- **A list padded with weak picks.** If fewer than 10 props clear the minimum edge, show fewer.
- **Betting-advice framing.** The tab is labelled as a model experiment, not betting advice, with a 21+ / gamble-responsibly note.

## Constraints

- Static site on GitHub Pages; data produced by the Mac launchd runner (see `league-wide` design); no server, no paid APIs.
- **Prop lines source:** ESPN's free core API carries DraftKings (provider id `100`) prop bets per event:
  - `https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{id}/competitions/{id}/odds/100/propBets?limit=1000&page=N`
  - Each item has `type.name` (e.g. "Total Points"), an `athlete` ref (an ESPN athlete id), `odds.american.value`, `odds.total.value` and `current.target.value`.
  - Event ids come from the scoreboard (`site.api.espn.com/.../scoreboard?dates=YYYYMMDD`), which also carries the game spread and total.
  - This API is unofficial and can change. A failure must never block the daily update: no lines means no picks that day, and the site says so.
- **Props are posted during the day:** a 10:30 AM run may see few lines. See "Schedule".
- **3-pointers made** are not in the stored player logs. The player-log parser must add `fg3m` (and `fg3a`), with a one-time refetch of all cached seasons.
- **No historical sportsbook game totals or spreads** exist for training. Training uses the project's own pre-game margin prediction and a pace-based expected total. Live projections use the same inputs, so training and live match.

## Approaches

| Approach | Trade-off |
|---|---|
| **A. Projection model (chosen)** | A minutes model plus per-minute stat models, with outcome distributions giving P(over). Trained and tested walk-forward on 12 seasons of box scores. Most accurate, and testable before launch. |
| B. Weighted averages + hand adjustments | Fast and transparent, but the adjustments are guesses, not learned. Weaker picks. |
| C. Start from the sportsbook line and adjust | Often well calibrated, but it can't be tested without historical lines, and its picks mostly repeat the market. |

The user chose **A**.

## Model

### Unit of prediction

One row per (player, game) for players expected to play. Targets are minutes, then per-minute rates for each stat. The stat projection is `minutes × rate`.

### Supported markets

ESPN `type.name`, mapped to stats:

| Market | Stat |
|---|---|
| Total Points | pts |
| Total Rebounds | oreb + dreb |
| Total Assists | ast |
| Total 3-Point Field Goals | fg3m |
| Total Steals | stl |
| Total Blocks | blk |
| Total Points and Rebounds | pts + reb |
| Total Points and Assists | pts + ast |
| Total Assists and Rebounds | ast + reb |
| Total Points, Rebounds, and Assists | pts + reb + ast |

Combination stats are projected from the joint simulation (below), not added up as if independent.

### Features, all point-in-time (only games before the target game)

These are the user's factors, in the order of weight the user accepted:

1. **Minutes inputs:**
   - recent minutes (last 5 and last 10, exponentially weighted)
   - season minutes
   - starter or bench role, inferred from minutes rank (top 5 on the team over recent games). The player logs have no starter flag, and fetching per-game box scores for 12 seasons is not worth the cost (controller's call).
   - games since returning from an absence
   - back-to-back / rest days
   - the projected game margin from the existing team model (blowout risk)
2. **Per-minute production:** recency-weighted rates for each stat, shrunk toward the player's season rate and the previous season's rate, like the existing player-value prior.
3. **Teammates out:** the share of the team's usual minutes, shots, rebounds and assists belonging to rotation players missing tonight.
   - Live: injury report, Out = 1, Day-To-Day = p_dtd.
   - History: absences from box scores, as in `features/availability.py`.
   - Also the player's own with/without history for the most valuable missing teammate, when the sample has at least 5 games each way.
4. **Opponent:**
   - defensive rating and pace, from team ratings
   - what the opponent allows per minute to players of the same role bucket (guard/wing/big from rebound and assist shares)
   - opponent rotation players out, e.g. their center out raises rebound rates
5. **Game environment:**
   - expected possessions, from both teams' pace
   - expected total
   - spread magnitude, from the team model's predicted margin
6. **History vs the opponent:** the player's per-minute rates against this opponent over the last 3 seasons, shrunk heavily toward his overall rates. The shrinkage strength is tuned in the backtest.
7. **Home/away.**

### Models

- **Minutes:** gradient boosting (scikit-learn `HistGradientBoostingRegressor`, already a dependency) predicting minutes, with an empirical residual distribution by minutes bucket.
- **Rates:** one model per base stat (pts, reb, ast, fg3m, stl, blk), predicting per-minute rate. Builder chooses ridge or gradient boosting per stat, whichever backtests better.
- **Outcome distribution:** Monte Carlo per player-game, 2,000 draws.
  - Draw minutes from the minutes distribution.
  - Draw counts: negative binomial for fg3m, stl, blk, ast, reb; a normal approximation for pts, rounded.
  - Use a shared per-draw "game factor" so a player's stats are positively correlated, as they really are.
  - Combination markets come from the same draws.
- **P(over line)** = share of draws above the line. P(under) = share below. Draws exactly on an integer line are a push and are excluded from both.

### Validation (walk-forward, test seasons 2018-19 to 2025-26, like the team backtest)

- **Projection error:** MAE per stat against two baselines: last-10 average × projected-minutes ratio, and season average.
- **Ship gate (controller's call):**
  - A base stat is offered only if the model beats both baselines on MAE.
  - A combination market is offered only if every stat in it passes.
  - The gate is computed by `celtics backtest`, written into `props_backtest.json` as the list of enabled markets, and read by the daily run. Re-running the backtest after a retrain can switch markets on or off.
  - The site lists only enabled markets.
  - Calibration is reported, not gated.
- **Calibration:** with no historical lines, use synthetic lines (the player's last-10 average rounded to the nearest .5). Bin predicted P(over) by 10 points and compare with observed frequency, aiming for within 3 points per bin with ≥ 200 cases.
- **History-vs-team check:** report the projection gain with and without feature 6, so its weight is justified by data.
- Results are written to `site/data/props_backtest.json` and shown on the About page.

## Picks

**Candidates:**
- supported markets where both over and under are priced
- the player is matched to an NBA player id (ESPN athlete name → existing `normalize_name` matching within the team)
- projected minutes ≥ 20
- the player is not Day-To-Day
- **main lines only** (controller's call): only the "Total …" markets above, never "Milestones" (ESPN's alternate ladders). If a player has more than one line in a market, use the one whose over and under odds are closest to each other.
- the game hasn't started

**Pricing:**
- `p_implied_over = q_over / (q_over + q_under)`, where q is the implied probability from American odds (removes the vig).
- `edge = p_model − p_implied` for the chosen side.
- `ev = p_model × payout − (1 − p_model)`, per unit staked at the listed odds.

**Selection** (per Eastern game date):
- Rank by `edge`. Keep picks with edge ≥ 5 percentage points.
- At most 1 pick per player and at most 3 per game.
- Take the top 10.
- The minimum edge and caps are config values, tuned later once live results exist.

**Locking (controller's call, so no shown pick is ever dropped):**
- Every pick is logged the first time it is shown, keyed `{date}:{game_id}:{player_id}:{market}`. It is graded even if a later run would not pick it again.
- The line and odds are fixed at the moment it is shown.
- A later run the same day keeps all earlier picks (they hold their slots in the 10 and count toward the per-game and per-player caps). It only adds new picks, for games that haven't started, until the night has 10.
- Nothing is back-filled after a game's date passes.

**Grading** (next run after the game is final):
- `win` / `loss` / `push` (stat equals an integer line)
- `void` if the player didn't play
- Units: +payout on a win, −1 on a loss, 0 on a push or void.

## Schedule

- Props appear through the day, so the runner gets a **second daily run at 5:00 PM local**. It refreshes injuries and prop lines, then re-projects and re-picks for games not yet started.
- The 10:30 AM run still does everything it does today. It also grades yesterday's picks and makes early picks from whatever lines exist.
- The second run reuses the same `scripts/run_update.sh` with a `--props-only` mode. It skips refetching history and the season simulation, and must still finish in a few minutes.
- The "already updated today" guard applies only to the full run.

## Site

**Player Props tab** (user's decision: its own tab named "Player Props"): added to the nav after Home, using the extension point the league-wide design left for new tabs. Route `#/props`. A future tab for game-level picks (moneyline/spread) stays a separate project.

```
PLAYER PROPS · Tue, Dec 23             Record: 41-33-2 · +5.8 units
Model experiment, not betting advice. 21+. Lines: DraftKings via ESPN, as of 5:02 PM.
1  Jayson Tatum (BOS) vs POR   OVER 27.5 PTS   -110   proj 31.2 · 64% vs 52% · edge +12
   Why: minutes 37 (Brown out) · POR allows 4th-most to wings · pace +3
...
YESTERDAY · 6-3-1 (+2.4u)   [each graded pick with ✓ / ✗ / push / void and the final stat]
```

- **Why line:** the top 2 to 3 factors behind each pick, from the feature contributions, in plain words.
- **No lines** (feed failed or not posted yet): "No prop lines available yet. Picks appear once DraftKings posts them."
- **Game detail page:** gains a "Player projections" table per team, listing each rotation player's projected minutes and projections for each stat, with the DraftKings line where one exists.
- **About page:** gains the props backtest (MAE vs baselines per stat, calibration chart) and the explanation that the pick record starts at launch.

## Data

- `site/data/props.json` (compact):
  - `generated_at`
  - `lines_as_of`
  - `available`
  - `picks` (top list)
  - `projections` (per game, per player, per stat: mean, p10, p90, line, p_over)
  - `record` (since launch: W-L-P, units)
  - `yesterday` (graded picks)
- `site/data/props_log.json`: every pick ever shown at freeze, with its result once graded.
- `site/data/props_backtest.json`: see Validation.
- All of these are validated by pydantic schemas before writing, and published atomically with the rest of the run.

## Testing

**Unit tests on hand-built data:**
- no-vig pricing and edge
- the pick filters: minutes ≥ 20, Day-To-Day exclusion, caps, minimum edge, fewer than 10 candidates
- grading, including push on an integer line and void for a player who didn't play
- the freeze rule
- the ESPN prop parser, against a committed fixture `tests/fixtures/espn_props.json` (CI never calls ESPN)
- the market mapping
- name matching of ESPN athletes

**Model tests on the synthetic league:**
- features are point-in-time: no target-game stats leak
- draws are reproducible with a seed
- combination draws are consistent with their components

**Pipeline tests:**
- the prop feed fails → the run still publishes, with `available = false` and no picks
- `--props-only` doesn't touch the season files

**Site:** headless renders of the Player Props tab (with picks, with none), and a game page with projections, in light and dark.

## Left to the builder

- Exact feature definitions within the families above, and the ridge-vs-GBM choice per stat.
- The minutes residual model and the negative-binomial dispersion fitting.
- How ESPN marks over vs under items within a market. Determine it from the live feed and pin it in the fixture.
- File and module layout, following `src/celtics/` patterns (e.g. `features/props.py`, `models/props.py`, `export/props.py`).
