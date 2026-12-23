# NBA Predictor: 2026-27 Prediction Model

Daily-updated projections for all 30 NBA teams: win probability for every game on the day's slate, a league-wide standings and playoff outlook, and a page for each team with its remaining schedule, the distribution of final wins, seed probabilities, and playoff / play-in odds. Boston is the default team, and you can follow any others.

**Live site:** https://locnhoang.github.io/BostonCelticsNBAPrediction/

## How it works

1. **Data:** every regular-season game since 2014-15 from stats.nba.com (`nba_api`), for both game logs and the schedule, cached locally as parquet. The NBA CDN schedule was dropped because it returns 403.
2. **Features** (all point-in-time, so there's no leakage): margin-of-victory Elo, recency-weighted net rating per 100 possessions with a preseason prior, home court, rest days, back-to-backs, three-in-four.
3. **Model:** ridge regression predicts the point margin; win probability = Φ(margin / σ). It's compared against Elo-only, home-court-only, and gradient boosting (scikit-learn) in a walk-forward backtest (2018-19 → 2025-26).
4. **Simulation:** 10,000 runs of the full league's remaining schedule, with correlated team-strength uncertainty (tuned so 80% intervals cover about 80% of outcomes), simplified tiebreakers, and the play-in.
5. **Site:** static HTML/JS on GitHub Pages (hash-routed, no build step) reading JSON written by the pipeline. The home page shows the day's slate with each game's win probability, the league-wide pick record, and the standings and playoff outlook. Each team has its own page (`#/team/BOS`) with its next game and a breakdown of what drives the prediction (season strength, recent form, home court, rest, injuries & availability), season outlook, team context, schedule, and track record. Game pages (`#/game/<id>`) show one matchup in detail. Followed teams and the light/dark theme are kept in the browser's `localStorage`. Team logos live in `site/logos/` (user-supplied artwork, resized to 128px; `scripts/fetch_logos.py` is the original ESPN fetch and would overwrite them). Data files under `site/data/`:
   - `slate.json`: the day's games, with drivers for incomplete games
   - `league.json`: league-wide standings, outlook and pick record
   - `teams/{ABBR}.json`: one file per team (30)
   - `history/{ABBR}.json`: each team's projected wins over time (30)
   - `pregame_log.json`: the logged pregame win probabilities, for every team
   - `dtd_log.json`: Day-To-Day outcomes used to learn miss probabilities
   - `backtest.json`: walk-forward backtest results
6. **Injuries:** the backtest derives each player's absences from box scores (who played in each game); live predictions use the ESPN injury feed instead. A Day-To-Day player's chance of missing the game is learned over time from logged outcomes (starts at 0.5). Each team's availability is the value of missing rotation players relative to its recent baseline, fed to the ridge model as `ridge_avail`. In the walk-forward backtest `ridge_avail` scored log loss 0.6140 vs 0.6193 for ridge, a 0.0053 gain that clears the 0.001 margin, so `ridge_avail` is live. The site shows each team's injured players for its next game and for the slate, Out first and then Day-To-Day.
7. **Pick record:** each run logs the model's win probability for upcoming games for every team, and the last value before tip-off is kept. The pick is the home team if its pregame win probability is at least 0.5, otherwise the away team, and it is correct if that side won. Records start when they were really logged, with no back-fill. There is one continuous record from 2026-11-18 (`TRACK_PICKS_FROM` in `config.py`); it is never reset. Before 2026-12-22 only Celtics games were logged, so those are the record's first entries; every NBA game is logged from 2026-12-22 on. The site shows the running record (for example 5-2) in the model report card; the past-season backtest has its own section further down.

## Backtest results

| Model | Log loss | Brier | Accuracy |
|---|---|---|---|
| Home court only | 0.6868 | 0.2468 | 55.7% |
| Elo only | 0.6279 | 0.2192 | 64.6% |
| Ridge | 0.6193 | 0.2152 | 65.5% |
| Ridge + availability (live) | 0.6140 | 0.2130 | 65.9% |
| Gradient boosting (scikit-learn) | 0.6237 | 0.2172 | 65.2% |

Ridge + availability beat plain ridge by 0.0053 log loss (margin required: 0.001), so it is live. Gradient boosting did not beat ridge.

## Usage

```bash
uv sync
uv run celtics fetch        # refresh data cache
uv run celtics backtest     # walk-forward backtest -> site/data/backtest.json
uv run celtics update       # daily run -> site/data/*.json
uv run pytest               # tests (offline)
```

**Local setup note:** if the repo lives in an iCloud-synced folder such as Desktop or Documents, iCloud hides `.venv` contents and Python skips the editable-install `.pth` file. Fix: `mv .venv .venv.nosync && ln -s .venv.nosync .venv`.

## Player props

- **What is projected:** each night, for every player projected for 20+ minutes, a Monte Carlo simulation (2,000 draws, with a shared game factor so a player's stats move together) gives a probability for the DraftKings over/under on points, rebounds, assists, threes, steals and the combos (PR, PA, AR, PRA). Blocks are projected but never picked.
- **The gate:** a market is only eligible if its backtest projection error beat the last-10 and season-average baselines. Enabled: pts, reb, ast, fg3m, stl, pts_reb, pts_ast, ast_reb, pra. Blocks is off. A pick also needs a 5-point edge over the no-vig line, and the card is capped at 10 a night, 3 per game, 1 per player.
- **Calibration:** raw probabilities are recalibrated per market (a logistic fit on the backtest). Fitted on seasons 2018-2022 and checked on held-out 2023-2025, calibration error drops in nearly every market (points 4.9% to 2.2%, PRA 4.9% to 2.4%); blocks got worse, which is another reason it stays off. Details in `site/data/props_backtest.json`.
- **The record:** there are no historical prop lines, so the backtest measures projections only. The pick record is separate from the game record, starts on the launch date (2026-12-22), and is never reset or back-filled. Picks are locked once posted and graded from box scores.
- **Schedule:** `celtics update --props-only` runs at 5 PM local via launchd (`com.celtics.props`, installed by `scripts/install_launchd.sh`), after lines and lineups settle; the 10:30 run also refreshes props.
- **Disclaimer:** props are model estimates for information and entertainment only, not betting advice. Lines move, injuries change, and past results do not guarantee future ones.

## Automation

- The daily update runs from a Mac via launchd (`scripts/install_launchd.sh`, 10:30 local) and pushes to `main`; pushes to `site/` deploy the site. `.github/workflows/daily.yml` is manual-only, because stats.nba.com blocks GitHub-hosted runners.
- GitHub Pages must be set to Source "GitHub Actions" (repo Settings → Pages), or the deploy step will fail.
- The local fallback only runs when this clone is on `main`; if you develop on branches, use a separate clone for launchd.
- The local fallback skips if CI already updated today, and supports `--force`.
- On macOS, the launchd job may need Full Disk Access for `/bin/bash`, or the repo moved out of Desktop, to read the folder.

## Limitations

- Injury adjustments rely on the ESPN feed, which has no Questionable/Probable levels (only Out and Day-To-Day), and the backtest uses actual absences from box scores, so live accuracy is somewhat lower than the backtest suggests. Trades show up only through results.
- Tiebreakers are simplified (head-to-head → division winner → conference record → random).
- The two NBA Cup–determined games per team are simulated against an average opponent until the NBA schedules them.
- Neutral-site games (international games, NBA Cup semifinals in Las Vegas) are still modeled with home-court advantage for the nominal home team.
- Between Aug 1 and the next season's schedule release, the daily job exits with "schedule for season not published yet". That is expected, not an IP block.
- Team logos are trademarks of the NBA and its teams, shown with credit; this project is not affiliated with either.

Not affiliated with the NBA or the Boston Celtics.
