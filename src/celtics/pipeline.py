"""End-to-end orchestration: data -> features -> model -> simulation -> JSON."""

import logging
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import NamedTuple

import pandas as pd
from pydantic import ValidationError

from celtics.config import (
    BACKTEST_COVERAGE_SIMS,
    BACKTEST_SEASONS,
    DEFAULT_TEAM_SD,
    FIRST_TRAIN_SEASON,
    GAMES_PER_TEAM,
    LEAGUE_TRACK_FROM,
    MODEL_NAME,
    N_SIMS,
    PROPS_CALIBRATOR_HOLDOUT,
    PROPS_DEFAULT_H2H_SHRINK,
    PROPS_FIRST_SEASON,
    PROPS_H2H_SEASONS,
    PROPS_TRACK_FROM,
    RETRAIN_DAYS,
    TEAM,
    TEAM_SD_GRID,
    Paths,
    current_season,
    season_label,
)
from celtics.data.cache import load_all, load_all_players, refresh, refresh_players
from celtics.data.espn_props import PropsFeed, fetch_props_feed, match_athletes
from celtics.data.fetch import fetch_espn_injuries
from celtics.data.parse import empty_players
from celtics.data.validate import DataValidationError, validate_games, validate_players
from celtics.evaluate.backtest import season_coverage, walk_forward
from celtics.evaluate.metrics import calibration_table, summarize
from celtics.evaluate.props_backtest import (
    PTS_DISTS,
    apply_calibrators,
    base_rows,
    calibration_bins,
    calibration_error,
    calibration_probs,
    choose_pts_dist,
    choose_rate_kinds,
    enabled_markets,
    fit_calibrators,
    h2h_search,
    mae_table,
)
from celtics.export.build import (
    history_entry,
    injury_teams,
    read_json,
    upsert_history,
    write_json_atomic,
)
from celtics.export.context import team_context
from celtics.export.league import (
    league_file,
    migrate_pregame_log,
    next_game_ids,
    pick_record,
    slate_days,
    team_file,
    update_league_pregame_log,
)
from celtics.export.props import candidates, grade_picks, props_file, select_picks, why_lines
from celtics.export.schema import (
    BacktestReport,
    DtdLog,
    HistoryEntry,
    League,
    PregameLog,
    PropsBacktest,
    PropsFile,
    PropsLog,
    Slate,
    TeamFile,
)
from celtics.features.availability import (
    CURRENT_COLUMNS,
    current_player_values,
    live_avail_and_baselines,
)
from celtics.features.build import AVAIL_FEATURES, build_features, current_team_state
from celtics.features.props import (
    BASE_STATS,
    MARKETS,
    pregame_margins,
    prop_rows,
    upcoming_players,
    with_h2h,
)
from celtics.injuries import (
    INJURY_COLUMNS,
    learn_p_dtd,
    match_players,
    parse_injuries,
    unknown_teams,
    update_dtd_log,
)
from celtics.models.margin import MODELS, MarginModel, load_model, make_model, save_model
from celtics.models.props import (
    PropModel,
    calibrate,
    draw_summary,
    fit_prop_model,
    load_prop_model,
    p_over,
    save_prop_model,
    simulate_props,
)
from celtics.simulate.inputs import prepare_sim_inputs
from celtics.simulate.season import simulate_season
from celtics.teams import TEAM_INDEX

log = logging.getLogger(__name__)

PropsFetch = Callable[[date, Path], PropsFeed | None]  # (day, athlete-names cache) -> feed

PROPS_NOTE = (
    "There are no historical prop lines, so the pick record starts on launch day ({date}) "
    "and is never back-filled. The backtest measures projections only."
)

AVAILABILITY_NOTE = (
    "Backtest uses actual absences from box scores; live predictions use the injury report, "
    "so live accuracy will be somewhat lower."
)


def _now(now: datetime | None) -> str:
    return (now or datetime.now(UTC)).isoformat(timespec="seconds")


def _load_games(paths: Paths, today: date, offline: bool):
    return load_all(paths.raw_dir) if offline else refresh(paths.raw_dir, today)


def _load_players(paths: Paths, today: date, offline: bool, games):
    """Player logs, validated; None (avail = 0) when none are cached offline."""
    players = load_all_players(paths.raw_dir) if offline else refresh_players(paths.raw_dir, today)
    if players.empty:
        log.warning("no player logs available; availability features are 0")
        return None
    validate_players(players, games)
    return players


def load_or_train(features, paths: Paths, today: date, force: bool = False) -> MarginModel:
    model_path = paths.model_dir / f"{MODEL_NAME}.joblib"
    meta_path = paths.model_dir / f"{MODEL_NAME}.json"
    meta = read_json(meta_path, None)
    if not force and model_path.exists() and meta:
        trained_on = date.fromisoformat(meta["trained_on"])
        if (today - trained_on).days < RETRAIN_DAYS:
            model = load_model(model_path)
            model.trained_on = meta["trained_on"]
            return model
    train = features[features["completed"] & (features["season"] >= FIRST_TRAIN_SEASON)]
    model = make_model(MODEL_NAME).fit(train, train["margin"])
    save_model(model, model_path)
    write_json_atomic(meta_path, {"trained_on": today.isoformat()})
    model.trained_on = today.isoformat()
    return model


def run_train(paths: Paths, today: date) -> MarginModel:
    games = load_all(paths.raw_dir)
    validate_games(games, current_season(today), today=today)
    players = _load_players(paths, today, offline=True, games=games)
    feats = build_features(games, players)
    return load_or_train(feats, paths, today, force=True)


def read_team_sd(paths: Paths) -> float:
    report = read_json(paths.site_data / "backtest.json", None)
    return float(report["chosen_team_sd"]) if report else DEFAULT_TEAM_SD


def _completed_games(games, season: int) -> int:
    return int(games.loc[games["season"] == season, "home_pts"].notna().sum())


def _check_not_backwards(games, season: int, league: dict | None, legacy: dict | None) -> None:
    """Refuse to publish if the data has fewer completed games than the last published run.

    Compares the league-wide count with `league.json`; before the first league file exists, falls
    back to Boston's record in the retired `predictions.json`.
    """
    if league is not None:
        if league.get("season") != season_label(season):
            return
        done, published = _completed_games(games, season), league["completed_games"]
        if done < published:
            raise DataValidationError(
                f"completed games went backwards: the league has {done} now, {published} in last published run"
            )
        return
    if not legacy or legacy.get("season") != season_label(season):
        return
    cur = games[(games["season"] == season) & ((games["home_team"] == TEAM) | (games["away_team"] == TEAM))]
    done = int(cur["home_pts"].notna().sum())
    summary = legacy["team_summary"]
    published = summary["wins"] + summary["losses"]
    if done < published:
        raise DataValidationError(
            f"completed games went backwards: {TEAM} has {done} now, {published} in last published run"
        )


def _empty_matched() -> pd.DataFrame:
    return pd.DataFrame(columns=INJURY_COLUMNS).assign(player_id=pd.array([], dtype="Int64"))


def _load_feed(paths: Paths, today: date, players, season: int):
    """Fetch, parse and match the ESPN feed -> (parsed, matched, unmatched, as_of), or None.

    Any failure (fetch, malformed feed, matching) is logged and means "no feed": no adjustment.
    """
    try:
        raw = fetch_espn_injuries()
        if not isinstance(raw, dict) or not isinstance(raw.get("injuries"), list):
            raise ValueError("unexpected injury feed shape")
        parsed = parse_injuries(raw)
        matched, unmatched = match_players(
            parsed, players if players is not None else empty_players(), season
        )
        unmatched = [*unmatched, *(f"{n} (unknown team)" for n in unknown_teams(raw))]
        as_of = raw.get("timestamp")
        as_of = as_of if isinstance(as_of, str) else None
    except Exception as exc:  # an injury-feed problem never blocks a run
        log.warning("ESPN injury feed unusable, publishing no adjustment: %s", exc)
        return None
    try:
        write_json_atomic(paths.injuries_dir / f"{today.isoformat()}.json", raw)
    except Exception as exc:  # the raw copy is an archive; losing it keeps the parsed feed
        log.warning("could not save the raw ESPN feed: %s", exc)
    return parsed, matched, unmatched, as_of


def _injury_lookup(parsed, matched, current, today: date, p_dtd: float):
    """`(home, away, game_date, not_next) -> {team: [injured players]}`, cached per game.

    A display failure falls back to empty lists for that game; it never blocks a run.
    """
    cache: dict[tuple, dict[str, list[dict]]] = {}

    def lookup(home: str, away: str, game_date: date, not_next: frozenset[str]) -> dict[str, list[dict]]:
        key = (home, away, game_date, not_next)
        if key not in cache:
            pair = [home, away]
            try:
                cache[key] = injury_teams(
                    pair, parsed, matched, current, dict.fromkeys(pair), today, game_date, p_dtd, not_next
                )
            except Exception as exc:
                log.warning("injury display failed for %s @ %s, showing none: %s", away, home, exc)
                cache[key] = {home: [], away: []}
        return cache[key]

    return lookup


def _team_injury_report(team: str, game, next_pairs, lookup, available, as_of, p_dtd, unmatched) -> dict:
    """The injury report for `team`'s next game (`game`, a feature row, or None if none is left)."""
    teams: dict[str, list[dict]] = {}
    shown = [team]
    if game is not None:
        home, away = game.home_team, game.away_team
        opp = away if home == team else home
        not_next = frozenset(t for t in (home, away) if (game.game_id, t) not in next_pairs)
        by_team = lookup(home, away, game.date.date(), not_next)
        teams = {team: by_team.get(team, []), opp: by_team.get(opp, [])}
        shown.append(opp)
    return {
        "available": available,
        "as_of": as_of,
        "p_dtd": p_dtd,
        "unmatched": [u for u in unmatched if u.endswith(tuple(f"({t})" for t in shown))],
        "teams": teams,
    }


def _slate_record(slate_games: list[dict], games, season: int, pregame_log: dict) -> dict:
    """League pick record: yesterday's slate games, and every completed game since tracking began."""
    done = games[(games["season"] == season) & games["home_pts"].notna()]
    finished = [
        {
            "completed": True,
            "date": d,
            "home": home,
            "away": away,
            "home_pts": hp,
            "away_pts": ap,
            "pregame_home_win_prob": pregame_log.get(gid, {}).get("home_win_prob"),
        }
        for gid, d, home, away, hp, ap in zip(
            done["game_id"], done["date"].dt.strftime("%Y-%m-%d"), done["home_team"],
            done["away_team"], done["home_pts"], done["away_pts"], strict=True,
        )
    ]  # fmt: skip

    def counts(rec: dict) -> dict:
        return {"correct": rec["correct"], "wrong": rec["wrong"]}

    return {
        "since": LEAGUE_TRACK_FROM,
        "yesterday": counts(pick_record(slate_games, LEAGUE_TRACK_FROM)),
        "total": counts(pick_record(finished, LEAGUE_TRACK_FROM)),
    }


def _validate(name: str, check) -> None:
    try:
        check()
    except ValidationError as exc:
        raise DataValidationError(f"{name} failed validation: {exc}") from exc


def _apply_live_avail(feats: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    """Overwrite the availability features of the games `live` covers."""
    if live.empty:
        return feats
    feats = feats.copy()
    lookup = live.set_index("game_id")
    mask = feats["game_id"].isin(lookup.index)
    for col in AVAIL_FEATURES:
        feats.loc[mask, col] = feats.loc[mask, "game_id"].map(lookup[col]).to_numpy()
    return feats


def _live_features(games, players, have_feed: bool, matched, season: int, today: date, p_dtd: float):
    """(features with live availability for the incomplete games, healthy baselines)."""
    feats = build_features(games, players)
    baselines: dict[str, float] = {}
    if players is not None and have_feed:  # no feed, no adjustment: incomplete games keep avail 0
        live, baselines = live_avail_and_baselines(games, players, matched, season, today, p_dtd)
        feats = _apply_live_avail(feats, live)
    return feats, baselines


def run_update(
    paths: Paths,
    today: date,
    offline: bool = False,
    force_train: bool = False,
    n_sims: int = N_SIMS,
    now: datetime | None = None,
    props_only: bool = False,
    props_fetch: PropsFetch | None = None,
) -> dict:
    """The full daily run (returns Boston's team file), or with `props_only` the props run
    (returns props.json)."""
    if props_only:
        return run_props_update(paths, today, now=now, props_fetch=props_fetch, offline=offline)
    season = current_season(today)
    data = paths.site_data
    games = _load_games(paths, today, offline)
    validate_games(games, season, today=today)
    _check_not_backwards(
        games, season, read_json(data / "league.json", None), read_json(data / "predictions.json", None)
    )
    players = _load_players(paths, today, offline, games)

    feed = _load_feed(paths, today, players, season)
    parsed, matched, unmatched, as_of = feed or (
        pd.DataFrame(columns=INJURY_COLUMNS), _empty_matched(), [], None
    )

    dtd_log = read_json(data / "dtd_log.json", [])
    _validate("dtd_log.json", lambda: DtdLog.validate_python(dtd_log))
    current = pd.DataFrame(columns=CURRENT_COLUMNS)
    if players is not None:  # without box scores a case could not be resolved honestly
        current = current_player_values(games, players, season)
        rotation_ids = {int(p) for p in current.loc[current["rotation"], "player_id"]}
        dtd_log = update_dtd_log(dtd_log, matched, games, players, today, rotation_ids)
    p_dtd = learn_p_dtd(dtd_log)

    feats, baselines = _live_features(games, players, feed is not None, matched, season, today, p_dtd)
    model = load_or_train(feats, paths, today, force=force_train)
    inputs = prepare_sim_inputs(feats, model, current_team_state(games), season, GAMES_PER_TEAM)
    result = simulate_season(
        inputs, n_sims=n_sims, team_sd=read_team_sd(paths), seed=int(today.strftime("%Y%m%d"))
    )

    # Build every output first; nothing is written until all of them validate.
    generated_at = _now(now)
    try:
        props, props_log = _props_step(
            paths, today, season, games, players, feats, model, matched, p_dtd, generated_at,
            props_fetch=_props_fetcher(offline, props_fetch), force_train=force_train,
        )  # fmt: skip
    except Exception as exc:  # e.g. an unreadable props_log.json: keep the published props files
        log.warning("props step failed; props files left as they were: %r", exc)
        props = props_log = None
    model_version = f"{MODEL_NAME}-{model.trained_on}"
    pregame_log = migrate_pregame_log(read_json(data / "pregame_log.json", {}), games, TEAM)
    pregame_log = update_league_pregame_log(
        pregame_log, feats, model, season, generated_at, today.isoformat()
    )
    _validate("pregame_log.json", lambda: PregameLog.validate_python(pregame_log))
    context = team_context(games, season)
    lookup = _injury_lookup(parsed, matched, current, today, p_dtd)

    days = slate_days(feats, model, pregame_log, context, today, baselines, lookup if feed is not None else None)
    slate = {
        "generated_at": generated_at,
        "model_version": model_version,
        "days": days,
        "record": _slate_record(days[0]["games"], games, season, pregame_log),
        "injury_report": {"available": feed is not None, "as_of": as_of},
    }
    league = league_file(
        context, generated_at, model_version, _completed_games(games, season), season_label(season)
    )

    next_pairs = next_game_ids(feats, season)
    next_game = {team: gid for gid, team in next_pairs}
    by_id = feats.set_index("game_id", drop=False)
    team_files: dict[str, dict] = {}
    histories: dict[str, list[dict]] = {}
    for team in TEAM_INDEX:
        gid = next_game.get(team)
        report = _team_injury_report(
            team, by_id.loc[gid] if gid else None, next_pairs, lookup, feed is not None, as_of, p_dtd, unmatched
        )
        team_files[team] = team_file(
            team, feats, model, result, inputs, season, pregame_log, report, generated_at,
            model_version, baselines,
        )  # fmt: skip
        history = read_json(data / "history" / f"{team}.json", [])
        if team == TEAM:  # Boston's history also carries the retired history.json; the newer file wins per date
            merged = {h["date"]: h for h in read_json(data / "history.json", [])}
            merged.update({h["date"]: h for h in history})
            history = [merged[d] for d in sorted(merged)]
        histories[team] = upsert_history(history, history_entry(today, team_files[team]["team_summary"]))

    _validate("slate.json", lambda: Slate.model_validate(slate))
    _validate("league.json", lambda: League.model_validate(league))
    for team in TEAM_INDEX:
        _validate(f"teams/{team}.json", lambda t=team: TeamFile.model_validate(team_files[t]))
        _validate(f"history/{team}.json", lambda t=team: [HistoryEntry.model_validate(h) for h in histories[t]])
    _validate("dtd_log.json", lambda: DtdLog.validate_python(dtd_log))
    if props is not None:
        try:
            _validate_props(props, props_log)
        except DataValidationError as exc:  # never blocks the full run: keep the published props files
            log.warning("props output invalid; props files left as they were: %s", exc)
            props = props_log = None

    for team in TEAM_INDEX:
        write_json_atomic(data / "teams" / f"{team}.json", team_files[team], compact=True)
        write_json_atomic(data / "history" / f"{team}.json", histories[team], compact=True)
    write_json_atomic(data / "slate.json", slate, compact=True)
    write_json_atomic(data / "pregame_log.json", pregame_log, compact=True)
    if players is not None:
        write_json_atomic(data / "dtd_log.json", dtd_log)
    write_json_atomic(data / "league.json", league, compact=True)
    if props is not None:
        try:  # never lose the team data over a props write
            _write_props(paths, props, props_log)
        except OSError as exc:
            log.warning("props files not written: %r", exc)
    for retired in ("predictions.json", "history.json"):  # replaced by teams/ and history/
        (data / retired).unlink(missing_ok=True)
    return team_files[TEAM]


def run_backtest(
    paths: Paths,
    today: date,
    offline: bool = False,
    test_seasons: list[int] = BACKTEST_SEASONS,
    n_sims: int = BACKTEST_COVERAGE_SIMS,
    now: datetime | None = None,
) -> dict:
    games = _load_games(paths, today, offline)
    validate_games(games, current_season(today), today=today)
    players = _load_players(paths, today, offline, games)
    feats = build_features(games, players)
    scores, main_preds = {}, None
    for name in MODELS:
        preds = walk_forward(feats, name, test_seasons)
        scores[name] = summarize(preds["prob"], preds["outcome"])
        if name == MODEL_NAME:
            main_preds = preds
    coverage = season_coverage(games, MODEL_NAME, test_seasons, TEAM_SD_GRID, n_sims=n_sims, players=players)
    chosen = min(coverage, key=lambda sd: (abs(coverage[sd] - 0.8), sd))
    report = {
        "generated_at": _now(now),
        "test_seasons": list(test_seasons),
        "main_model": MODEL_NAME,
        "models": scores,
        "calibration": calibration_table(main_preds["prob"], main_preds["outcome"]),
        "coverage": {f"{sd:.1f}": round(v, 4) for sd, v in coverage.items()},
        "chosen_team_sd": chosen,
        "availability_note": AVAILABILITY_NOTE,
    }
    BacktestReport.model_validate(report)
    write_json_atomic(paths.site_data / "backtest.json", report)
    return report


def _r4(x: float) -> float:
    return round(float(x), 4)


def run_props_backtest(
    paths: Paths,
    today: date,
    offline: bool = False,
    test_seasons: list[int] = BACKTEST_SEASONS,
    now: datetime | None = None,
) -> dict:
    """Walk-forward props backtest: rate models, h2h shrink, MAE gate, calibration."""
    start = time.monotonic()
    games = _load_games(paths, today, offline)
    validate_games(games, current_season(today), today=today)
    players = _load_players(paths, today, offline, games)
    if players is None:
        raise DataValidationError("the props backtest needs player logs")
    margins = pregame_margins(build_features(games, players), MODEL_NAME)
    rows = prop_rows(games, players, margins)
    log.info("props backtest: %d rows (%.0fs)", len(rows), time.monotonic() - start)
    test_seasons = list(test_seasons)

    rate_kinds, _ = choose_rate_kinds(rows, test_seasons)
    log.info("rate models %s (%.0fs)", rate_kinds, time.monotonic() - start)
    shrink, h2h, preds = h2h_search(rows, test_seasons, rate_kinds)
    log.info("h2h shrink %s (%.0fs)", shrink, time.monotonic() - start)
    mae = mae_table(preds[shrink])
    if any(v["n"] == 0 for v in mae.values()):
        raise DataValidationError(f"props backtest: no test rows in seasons {test_seasons}")
    probs = calibration_probs(rows, test_seasons, rate_kinds, shrink, seed=0, pts_dists=PTS_DISTS)
    pts_bins = {d: calibration_bins(probs[d][probs[d]["stat"] == "pts"]) for d in PTS_DISTS}
    pts_dist = choose_pts_dist(pts_bins)
    log.info("pts_dist %s (%.0fs)", pts_dist, time.monotonic() - start)
    chosen = probs[pts_dist]
    calibrators = fit_calibrators(chosen)

    report = {
        "generated_at": _now(now),
        "test_seasons": test_seasons,
        "train_from": PROPS_FIRST_SEASON,
        "rate_models": rate_kinds,
        "h2h_shrink_minutes": shrink,
        "h2h": [{"shrink": v["shrink"], "mae": {s: _r4(x) for s, x in v["mae"].items()}} for v in h2h],
        "mae": {
            m: {"model": _r4(v["model"]), "last10": _r4(v["last10"]), "season": _r4(v["season"]), "n": v["n"]}
            for m, v in mae.items()
        },
        "enabled_markets": enabled_markets(mae),
        "calibration": calibration_bins(base_rows(chosen)),
        "pts_dist": pts_dist,
        "pts_calibration": pts_bins,
        "calibrators": calibrators,
        "calibration_holdout": _calibration_holdout(chosen, test_seasons),
        "note": PROPS_NOTE.format(date=PROPS_TRACK_FROM),
    }
    PropsBacktest.model_validate(report)
    write_json_atomic(paths.site_data / "props_backtest.json", report)
    log.info("props backtest done in %.0fs", time.monotonic() - start)
    return report


def _calibration_holdout(probs, test_seasons: list[int]) -> dict | None:
    """Fit the calibrators on the earlier test seasons and score them on the last
    PROPS_CALIBRATOR_HOLDOUT ones (None when there are too few seasons)."""
    if len(test_seasons) <= PROPS_CALIBRATOR_HOLDOUT:
        return None
    fit_s, eval_s = test_seasons[:-PROPS_CALIBRATOR_HOLDOUT], test_seasons[-PROPS_CALIBRATOR_HOLDOUT:]
    held = probs[probs["season"].isin(eval_s)]
    after = apply_calibrators(held, fit_calibrators(probs[probs["season"].isin(fit_s)]))
    error = {
        m: {
            "before": _r4(calibration_error(calibration_bins(held[held["stat"] == m]))),
            "after": _r4(calibration_error(calibration_bins(after[after["stat"] == m]))),
        }
        for m in MARKETS
    }
    return {
        "fit_seasons": fit_s,
        "eval_seasons": eval_s,
        "before": calibration_bins(base_rows(held)),
        "after": calibration_bins(base_rows(after)),
        "error": error,
    }


class PropsConfig(NamedTuple):
    markets: list[str]
    rate_kinds: dict[str, str]
    h2h_shrink: float | None
    pts_dist: str
    calibrators: dict[str, tuple[float, float]]  # market -> (a, b) for models.props.calibrate


def read_props_config(paths: Paths) -> PropsConfig:
    """(enabled markets, rate kinds, h2h shrink, points distribution, calibrators) from
    props_backtest.json; calibrators default to the identity (1, 0)."""
    report = read_json(paths.site_data / "props_backtest.json", None) or {}
    cal = report.get("calibrators", {})
    calibrators = {m: (cal[m]["a"], cal[m]["b"]) if m in cal else (1.0, 0.0) for m in MARKETS}
    if not report:
        return PropsConfig(
            [], {s: "gbm" for s in BASE_STATS}, PROPS_DEFAULT_H2H_SHRINK, "normal", calibrators
        )
    return PropsConfig(
        list(report["enabled_markets"]),
        dict(report["rate_models"]),
        report["h2h_shrink_minutes"],
        report.get("pts_dist", "normal"),
        calibrators,
    )


# ---------------------------------------------------------------------------
# player props: the daily step and the --props-only run
# ---------------------------------------------------------------------------

PROPS_MODEL_FILE = "props.joblib"


def _props_fetcher(offline: bool, props_fetch: PropsFetch | None) -> PropsFetch:
    """The prop-line source: the injected one, none offline, else the live ESPN feed."""
    if props_fetch is not None:
        return props_fetch
    if offline:
        return lambda day, cache: None
    return lambda day, cache: fetch_props_feed(day, cache)


def _props_training_rows(games: pd.DataFrame, players: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Completed player-games from PROPS_FIRST_SEASON, with out-of-sample pre-game margins."""
    rows = prop_rows(games, players, pregame_margins(feats, MODEL_NAME))
    return rows[rows["min"].notna() & (rows["season"] >= PROPS_FIRST_SEASON)]


def _fresh_props_model(path: Path, today: date, rate_kinds: dict, h2h_shrink: float | None) -> PropModel | None:
    if not path.exists():
        return None
    try:
        model = load_prop_model(path)
        age = (today - date.fromisoformat(model.trained_on)).days
    except Exception as exc:  # an unreadable cache is retrained, never fatal
        log.warning("props model cache unusable, retraining: %s", exc)
        return None
    if age >= RETRAIN_DAYS or model.rate_kinds != dict(rate_kinds) or model.h2h_shrink != h2h_shrink:
        return None
    return model


def load_or_train_props(
    rows: pd.DataFrame | Callable[[], pd.DataFrame],
    paths: Paths,
    today: date,
    rate_kinds: dict[str, str],
    h2h_shrink: float | None,
    force: bool = False,
) -> PropModel:
    """The cached props model, retrained when older than RETRAIN_DAYS, when its rate kinds or h2h
    shrink differ from the config, or when forced. `rows` may be a zero-argument callable so the
    (slow) full-history rows are only built when a retrain is due."""
    path = paths.model_dir / PROPS_MODEL_FILE
    model = None if force else _fresh_props_model(path, today, rate_kinds, h2h_shrink)
    if model is not None:
        return model
    start = time.monotonic()
    rows = rows() if callable(rows) else rows
    train = rows[rows["min"].notna() & (rows["season"] >= PROPS_FIRST_SEASON)]
    if train.empty:
        raise DataValidationError("no completed player-games to train the props model")
    model = fit_prop_model(with_h2h(train, h2h_shrink), rate_kinds, h2h_shrink, today.isoformat())
    save_prop_model(model, path)
    log.info("props model trained on %d rows (%.0fs)", len(train), time.monotonic() - start)
    return model


def _event_games(feed: PropsFeed | None, day_games: pd.DataFrame) -> dict[str, tuple]:
    """game_id -> (EspnEvent, lines or None) for the feed's events that map to today's games."""
    if feed is None:
        return {}
    by_teams = {(h, a): gid for gid, h, a in day_games[["game_id", "home_team", "away_team"]].itertuples(index=False)}
    out = {}
    for ev in feed.events:
        gid = by_teams.get((ev.home, ev.away))
        if gid is None:
            log.info("ESPN event %s (%s @ %s) matches no game today; skipped", ev.event_id, ev.away, ev.home)
            continue
        out[gid] = (ev, feed.lines.get(ev.event_id))
    return out


def _r(x, nd: int = 2) -> float:
    return round(float(x), nd)


def _projections(day_games, live, draws, line_at: dict) -> list[dict]:
    summary = {m: draw_summary(draws[m]) for m in MARKETS}
    out = []
    for gid, home, away in day_games[["game_id", "home_team", "away_team"]].itertuples(index=False):
        sel = live[live["game_id"] == gid].sort_values(["team", "min_pred"], ascending=[True, False], kind="stable")
        players = []
        for i, row in sel.iterrows():
            stats = {}
            for m, (mean, p10, p90) in summary.items():
                line, p = line_at.get((gid, int(row["player_id"]), m), (None, None))
                stats[m] = {
                    "mean": _r(mean[i]), "p10": _r(p10[i]), "p90": _r(p90[i]),
                    "line": line, "p_over": None if p is None else _r(p, 4),
                }  # fmt: skip
            players.append(
                {
                    "player_id": int(row["player_id"]), "name": row["player_name"], "team": row["team"],
                    "min": _r(row["min_pred"], 1), "dtd": bool(row["dtd"]), "stats": stats,
                }
            )  # fmt: skip
        out.append({"game_id": gid, "home": home, "away": away, "players": players})
    return out


def _props_tonight(
    paths, today, season, games, players, feats, model, matched, p_dtd, generated_at, cfg, fetch, force_train, locked
) -> tuple[bool, str | None, list[dict], list[dict]]:
    """(available, lines_as_of, new picks, projections) for today's games."""
    if players is None:
        raise DataValidationError("no player logs: no prop projections")
    day = today.isoformat()
    day_games = games[(games["date"].dt.normalize() == pd.Timestamp(today)) & games["home_pts"].isna()]
    feed = fetch(today, paths.props_dir / "espn_athletes.json")
    events = _event_games(feed, day_games)
    # lines only count for games still to start: otherwise the site would say "no prop clears the edge"
    available = any(
        ev.state == "pre" and lines is not None and len(lines) for ev, lines in events.values()
    )
    as_of = feed.as_of if feed is not None and available else None
    game_ids = list(day_games["game_id"])
    if not game_ids:
        return available, as_of, [], []

    up = upcoming_players(games, players, game_ids, matched, season, today, p_dtd)
    today_feats = feats[feats["game_id"].isin(game_ids)]
    margins = pd.Series(model.predict_margin(today_feats), index=today_feats["game_id"].to_numpy())
    first = season - PROPS_H2H_SEASONS
    rows = prop_rows(games[games["season"] >= first], players[players["season"] >= first], margins, up)
    live = rows[rows["min"].isna() & rows["game_id"].isin(game_ids)]

    pm = load_or_train_props(
        lambda: _props_training_rows(games, players, feats), paths, today, cfg.rate_kinds, cfg.h2h_shrink,
        force=force_train,
    )  # fmt: skip
    pm.pts_dist = cfg.pts_dist
    live = with_h2h(live, pm.h2h_shrink).reset_index(drop=True)
    pred = pm.predict(live)
    draws = simulate_props(pm, live, seed=int(today.strftime("%Y%m%d")))
    live = pd.concat([live, pred], axis=1)

    pos = {(g, int(p)): i for i, (g, p) in enumerate(zip(live["game_id"], live["player_id"], strict=True))}
    table_rows, line_at = [], {}
    for gid, (ev, lines) in events.items():
        if lines is None or not len(lines):
            continue
        hits = match_athletes(lines, feed.names, ev.home, ev.away, players, season)
        for hit in hits.to_dict("records"):
            i, market = pos.get((gid, int(hit["player_id"]))), hit["market"]
            if i is None or market not in MARKETS:
                continue  # out, or not in the rotation
            line = float(hit["line"])
            a, b = cfg.calibrators[market]
            p = float(calibrate(p_over(draws[market][i : i + 1], line), a, b)[0])
            line_at[(gid, int(hit["player_id"]), market)] = (line, p)
            table_rows.append(
                {
                    **live.iloc[i].to_dict(), "date": day, "market": market, "line": line,
                    "over_odds": hit["over_odds"], "under_odds": hit["under_odds"], "p_over": p,
                    "proj": float(draws[market][i].mean()), "state": ev.state,
                }
            )  # fmt: skip

    new: list[dict] = []
    if table_rows:
        cands = candidates(pd.DataFrame(table_rows), cfg.markets)
        if len(cands):
            cands["why"] = [why_lines(row, row["side"], live) for _, row in cands.iterrows()]
            new = select_picks(cands, locked, generated_at)
    for pick in new:
        pick.update({k: _r(pick[k], 4) for k in ("p_model", "p_implied", "edge", "ev")}, proj=_r(pick["proj"]))
    return available, as_of, new, _projections(day_games, live, draws, line_at)


def _ranked(picks: list[dict]) -> list[dict]:
    """Tonight's picks for display: best edge first (the log keeps the order picks were shown)."""
    return sorted(picks, key=lambda p: (-p["edge"], p["key"]))


def _props_step(
    paths: Paths,
    today: date,
    season: int,
    games: pd.DataFrame,
    players: pd.DataFrame | None,
    feats: pd.DataFrame,
    model: MarginModel,
    matched: pd.DataFrame,
    p_dtd: float,
    generated_at: str,
    props_fetch: PropsFetch | None = None,
    force_train: bool = False,
    allow_void: bool = True,
) -> tuple[dict, list[dict]]:
    """(props.json, props_log.json) for today. Grading problems raise; anything failing after
    grading publishes `available: false` with today's locked picks and the graded log."""
    data = paths.site_data
    props_log = read_json(data / "props_log.json", [])
    _validate("props_log.json", lambda: PropsLog.validate_python(props_log))
    graded = grade_picks(
        props_log, games, players if players is not None else empty_players(), today, allow_void
    )
    locked = [p for p in graded if p["date"] == today.isoformat()]
    fetch = props_fetch or _props_fetcher(False, None)
    enabled: list[str] = []
    try:
        cfg = read_props_config(paths)
        enabled = cfg.markets
        available, as_of, new, projections = _props_tonight(
            paths, today, season, games, players, feats, model, matched, p_dtd, generated_at, cfg, fetch,
            force_train, locked,
        )  # fmt: skip
        full_log = graded + new
        props = props_file(
            generated_at, today, as_of, available, enabled, _ranked(locked + new), projections, full_log,
            since=PROPS_TRACK_FROM,
        )  # fmt: skip
        PropsFile.model_validate(props)
        PropsLog.validate_python(full_log)
        return props, full_log
    except Exception as exc:  # a props problem never blocks the daily update
        log.warning("props step failed, publishing no new picks: %r", exc, exc_info=True)
    props = props_file(
        generated_at, today, None, False, enabled, _ranked(locked), [], graded, since=PROPS_TRACK_FROM
    )
    return props, graded


def _validate_props(props: dict, props_log: list[dict]) -> None:
    _validate("props.json", lambda: PropsFile.model_validate(props))
    _validate("props_log.json", lambda: PropsLog.validate_python(props_log))


def _write_props(paths: Paths, props: dict, props_log: list[dict]) -> None:
    write_json_atomic(paths.site_data / "props.json", props, compact=True)
    write_json_atomic(paths.site_data / "props_log.json", props_log)


def run_props_update(
    paths: Paths,
    today: date,
    now: datetime | None = None,
    props_fetch: PropsFetch | None = None,
    offline: bool = False,
) -> dict:
    """The 5 PM run: cached history, the saved team model, fresh injuries and prop lines; writes
    only props.json and props_log.json."""
    start = time.monotonic()
    season = current_season(today)
    games = load_all(paths.raw_dir)
    validate_games(games, season, today=today)
    model_path = paths.model_dir / f"{MODEL_NAME}.joblib"
    if not model_path.exists():
        raise DataValidationError("no trained team model; run a full update first")
    model = load_model(model_path)
    players = _load_players(paths, today, offline=True, games=games)

    feed = _load_feed(paths, today, players, season)
    matched = feed[1] if feed is not None else _empty_matched()
    dtd_log = read_json(paths.site_data / "dtd_log.json", [])
    _validate("dtd_log.json", lambda: DtdLog.validate_python(dtd_log))
    p_dtd = learn_p_dtd(dtd_log)
    feats = _live_features(games, players, feed is not None, matched, season, today, p_dtd)[0]

    props, props_log = _props_step(
        paths, today, season, games, players, feats, model, matched, p_dtd, _now(now),
        props_fetch=_props_fetcher(offline, props_fetch), allow_void=False,
    )  # fmt: skip
    _validate_props(props, props_log)
    _write_props(paths, props, props_log)
    log.info("props-only update done in %.0fs", time.monotonic() - start)
    return props
