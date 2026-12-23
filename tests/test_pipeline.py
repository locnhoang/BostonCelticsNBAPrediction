import json
from datetime import date, datetime

import pandas as pd
import pytest
from pydantic import ValidationError

import celtics.pipeline as pipeline_module
from celtics.cli import main
from celtics.config import (
    DEFAULT_TEAM_SD,
    PROPS_DEFAULT_H2H_SHRINK,
    PROPS_TRACK_FROM,
    TRACK_PICKS_FROM,
    Paths,
)
from celtics.data.cache import player_season_path, season_path
from celtics.data.fetch import FetchBlockedError
from celtics.data.validate import DataValidationError
from celtics.export.schema import (
    BacktestReport,
    DtdLog,
    HistoryEntry,
    League,
    PropsBacktest,
    PropsFile,
    PropsLog,
    Slate,
    TeamFile,
)
from celtics.features.props import BASE_STATS, MARKETS
from celtics.injuries import ESPN_TEAM
from celtics.pipeline import (
    read_props_config,
    read_team_sd,
    run_backtest,
    run_props_backtest,
    run_train,
    run_update,
)
from celtics.teams import TEAM_INDEX
from tests.synth import make_league

TODAY = date(2024, 11, 20)


FULL_NAME = {abbr: name for name, abbr in reversed(list(ESPN_TEAM.items()))}


def _pname(team, k):
    return f"Player {team} {k}"


def _player_logs(games):
    rows = []
    for g in games[games["home_pts"].notna()].itertuples():
        for team in (g.home_team, g.away_team):
            for k in range(8):
                if k == 7 and int(g.game_id[-5:]) % 4 == 0:
                    continue  # the best player sits out some games, so historical avail varies
                rows.append(
                    {
                        "game_id": g.game_id, "season": g.season, "date": g.date, "team": team,
                        "player_id": TEAM_INDEX[team] * 100 + k, "player_name": _pname(team, k),
                        "min": 30.0, "pts": 10.0 + 2 * k, "fgm": 4.0, "fga": 9.0, "fg3m": 1.0, "fg3a": 3.0,
                        "ftm": 2.0, "fta": 2.0,
                        "oreb": 1.0, "dreb": 3.0, "ast": 2.0, "stl": 1.0, "blk": 0.0, "tov": 1.0, "pf": 2.0,
                    }
                )  # fmt: skip
    return pd.DataFrame(rows)


def _next_opponent(repo):
    cur = pd.read_parquet(season_path(repo.raw_dir, 2024))
    mine = cur[((cur["home_team"] == "BOS") | (cur["away_team"] == "BOS")) & cur["home_pts"].isna()]
    g = mine.sort_values(["date", "game_id"]).iloc[0]
    return g["away_team"] if g["home_team"] == "BOS" else g["home_team"]


def _feed(team, k=0, status="Out"):
    entry = {
        "status": status,
        "date": "2024-11-19T10:00Z",
        "shortComment": "synthetic",
        "athlete": {"displayName": _pname(team, k)},
        "details": {},
    }
    return {
        "timestamp": "2024-11-20T12:00:00Z",
        "injuries": [{"displayName": FULL_NAME[team], "injuries": [entry]}],
    }


def _patch_feeds(repo, monkeypatch):
    monkeypatch.setattr("celtics.pipeline.fetch_espn_injuries", lambda: _feed(_next_opponent(repo)))


def _write_league(tmp_path, seasons, with_players):
    games = make_league(seasons, current=2024, completed_rounds=15)
    raw = Paths(tmp_path).raw_dir
    raw.mkdir(parents=True)
    for season, g in games.groupby("season"):
        g.to_parquet(season_path(raw, season), index=False)
    if with_players:
        for season, g in _player_logs(games).groupby("season"):
            g.to_parquet(player_season_path(raw, season), index=False)
    return Paths(tmp_path)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Four synthetic seasons with no player logs (availability 0); ESPN patched."""
    repo = _write_league(tmp_path, [2021, 2022, 2023, 2024], with_players=False)
    _patch_feeds(repo, monkeypatch)
    return repo


@pytest.fixture
def repo_players(tmp_path, monkeypatch):
    """Two synthetic seasons with player logs (the availability code is slow on more)."""
    repo = _write_league(tmp_path, [2023, 2024], with_players=True)
    _patch_feeds(repo, monkeypatch)
    return repo


@pytest.fixture
def opp(repo):
    return _next_opponent(repo)


@pytest.fixture
def opp_p(repo_players):
    return _next_opponent(repo_players)


@pytest.fixture
def _pin_ridge(monkeypatch):
    """For tests asserting ridge-specific artifacts (model file names, exactly 4 drivers)."""
    monkeypatch.setattr("celtics.pipeline.MODEL_NAME", "ridge")


def _read(path):
    return json.loads(path.read_text())


def _bos(repo):
    return _read(repo.site_data / "teams" / "BOS.json")


def _snapshot(repo):
    return {p.relative_to(repo.site_data): p.read_bytes() for p in repo.site_data.rglob("*") if p.is_file()}


@pytest.mark.usefixtures("_pin_ridge")
def test_run_update_writes_valid_outputs(repo):
    returned = run_update(repo, TODAY, offline=True, n_sims=200, now=datetime(2024, 11, 19, 14, 0))  # day of the next synthetic round
    data = repo.site_data
    assert sorted(p.stem for p in (data / "teams").glob("*.json")) == sorted(TEAM_INDEX)
    assert sorted(p.stem for p in (data / "history").glob("*.json")) == sorted(TEAM_INDEX)
    slate = Slate.model_validate(_read(data / "slate.json"))
    assert [d.date for d in slate.days] == ["2024-11-19", "2024-11-20", "2024-11-21"]
    assert len(slate.days[0].games) == 15 and slate.days[1].games == [] and len(slate.days[2].games) == 15
    league = League.model_validate(_read(data / "league.json"))
    assert league.completed_games == 15 * 15 and league.season == "2024-25"
    for name in ("slate.json", "league.json", "teams/BOS.json"):
        assert "\n" not in (data / name).read_text()  # compact
    bos = _bos(repo)
    TeamFile.model_validate(bos)
    assert returned == bos  # the CLI summary line reads the Boston file
    assert bos["season"] == "2024-25"
    assert bos["metrics"]["record"]["since"] == TRACK_PICKS_FROM
    assert len(bos["games"]) == 82
    first = next(g for g in bos["games"] if not g["completed"])
    assert len(first["drivers"]) == 4
    assert bos["team_summary"]["wins"] + bos["team_summary"]["losses"] == 15
    for team in TEAM_INDEX:
        TeamFile.model_validate(_read(data / "teams" / f"{team}.json"))
        history = _read(data / "history" / f"{team}.json")
        assert len(history) == 1
        HistoryEntry.model_validate(history[0])
    assert not (data / "predictions.json").exists()
    assert not (data / "history.json").exists()
    log = json.loads((repo.site_data / "pregame_log.json").read_text())
    # the Nov 19 round is dated before today (Nov 20) and unplayed: frozen, never back-filled (league-wide log: 30*66/2 games)
    assert len(log) == 990
    assert (repo.model_dir / "ridge.joblib").exists()


def test_run_update_twice_same_day_keeps_one_history_entry(repo):
    run_update(repo, TODAY, offline=True, n_sims=100)
    run_update(repo, TODAY, offline=True, n_sims=100)
    assert len(_read(repo.site_data / "history" / "BOS.json")) == 1


def test_run_backtest_writes_report(repo):
    report = run_backtest(repo, TODAY, offline=True, test_seasons=[2022, 2023], n_sims=100)
    BacktestReport.model_validate(report)
    assert set(report["models"]) == {"homecourt", "elo", "ridge", "ridge_avail", "gbm"}
    assert report["chosen_team_sd"] in [0.0, 1.0, 2.0, 2.5, 3.0, 4.0]
    assert (repo.site_data / "backtest.json").exists()
    assert report["availability_note"].startswith("Backtest uses actual absences")


def test_cli_update_offline(repo, monkeypatch):
    monkeypatch.chdir(repo.root)
    assert main(["--date", "2024-11-20", "update", "--offline", "--sims", "100"]) == 0


def test_cli_reports_blocked_fetch(repo, monkeypatch, capsys):
    monkeypatch.chdir(repo.root)

    def blocked(*args, **kwargs):
        raise FetchBlockedError("403")

    monkeypatch.setattr("celtics.pipeline.refresh", blocked)
    assert main(["--date", "2024-11-20", "update"]) == 2
    assert "fetch blocked" in capsys.readouterr().err
    assert not repo.site_data.exists() or _snapshot(repo) == {}


def _corrupt(repo):
    path = season_path(repo.raw_dir, 2023)
    df = pd.read_parquet(path)
    pd.concat([df, df.iloc[[0]]], ignore_index=True).to_parquet(path, index=False)


def _meta(repo):
    return json.loads((repo.model_dir / "ridge.json").read_text())["trained_on"]


@pytest.mark.usefixtures("_pin_ridge")
def test_refit_cadence(repo, monkeypatch):
    # The synthetic league does not advance with the later dates below, so skip the stale check.
    monkeypatch.setattr("celtics.pipeline.validate_games", lambda *a, **k: None)
    run_update(repo, TODAY, offline=True, n_sims=50)
    assert _meta(repo) == "2024-11-20"
    pred = run_update(repo, date(2024, 11, 23), offline=True, n_sims=50)
    assert _meta(repo) == "2024-11-20"
    assert pred["model_version"].endswith("2024-11-20")
    pred = run_update(repo, date(2024, 11, 27), offline=True, n_sims=50)
    assert _meta(repo) == "2024-11-27"
    assert pred["model_version"].endswith("2024-11-27")
    run_update(repo, date(2024, 11, 28), offline=True, n_sims=50, force_train=True)
    assert _meta(repo) == "2024-11-28"


def test_cli_validation_failure_exits_3_and_writes_nothing(repo, monkeypatch, capsys):
    _corrupt(repo)
    monkeypatch.chdir(repo.root)
    assert main(["--date", "2024-11-20", "update", "--offline"]) == 3
    assert "data validation failed" in capsys.readouterr().err
    assert not repo.site_data.exists() or _snapshot(repo) == {}


def test_run_backtest_rejects_invalid_data(repo):
    _corrupt(repo)
    with pytest.raises(DataValidationError):
        run_backtest(repo, TODAY, offline=True, test_seasons=[2022, 2023], n_sims=50)
    assert not (repo.site_data / "backtest.json").exists()


@pytest.mark.usefixtures("_pin_ridge")
def test_run_train_rejects_invalid_data(repo):
    _corrupt(repo)
    with pytest.raises(DataValidationError):
        run_train(repo, TODAY)
    assert not (repo.model_dir / "ridge.joblib").exists()


def test_read_team_sd(repo):
    assert read_team_sd(repo) == DEFAULT_TEAM_SD
    repo.site_data.mkdir(parents=True)
    (repo.site_data / "backtest.json").write_text(json.dumps({"chosen_team_sd": 3.0}))
    assert read_team_sd(repo) == 3.0


def _erase_result(repo, involving_bos):
    """A completed result vanishes from the cache (BOS's last one, or a non-BOS game's)."""
    path = season_path(repo.raw_dir, 2024)
    df = pd.read_parquet(path)
    has_bos = (df["home_team"] == "BOS") | (df["away_team"] == "BOS")
    pool = df[(has_bos if involving_bos else ~has_bos) & df["home_pts"].notna()]
    df.loc[df["game_id"] == pool["game_id"].iloc[-1], ["home_pts", "away_pts", "poss"]] = float("nan")
    df.to_parquet(path, index=False)


def test_backwards_check_league_wide(repo):
    run_update(repo, TODAY, offline=True, n_sims=50)
    _erase_result(repo, involving_bos=False)  # Boston's record is unchanged; the league's is not
    before = _snapshot(repo)
    with pytest.raises(DataValidationError, match="completed games went backwards"):
        run_update(repo, TODAY, offline=True, n_sims=50)
    assert _snapshot(repo) == before


def test_backwards_check_skips_another_season(repo):
    run_update(repo, TODAY, offline=True, n_sims=50)
    path = repo.site_data / "league.json"
    league = _read(path)
    path.write_text(json.dumps({**league, "season": "2023-24", "completed_games": 10_000}))
    run_update(repo, TODAY, offline=True, n_sims=50)
    assert _read(path)["completed_games"] == 15 * 15


def test_backwards_check_uses_old_predictions_before_first_league_file(repo):
    repo.site_data.mkdir(parents=True)
    old = {"season": "2024-25", "team_summary": {"wins": 10, "losses": 6}}  # BOS has 15 done
    (repo.site_data / "predictions.json").write_text(json.dumps(old))
    before = _snapshot(repo)
    with pytest.raises(DataValidationError, match="completed games went backwards"):
        run_update(repo, TODAY, offline=True, n_sims=50)
    assert _snapshot(repo) == before


def test_first_launch_migrates_old_files(repo):
    cur = pd.read_parquet(season_path(repo.raw_dir, 2024))
    away = cur[(cur["away_team"] == "BOS") & cur["home_pts"].notna()]
    gid = away["game_id"].iloc[0]
    repo.site_data.mkdir(parents=True)
    old_log = {gid: {"win_prob": 0.6, "pred_margin": 2.0, "logged_at": "2024-10-20T14:00:00+00:00"}}
    (repo.site_data / "pregame_log.json").write_text(json.dumps(old_log))
    seeded = {
        "date": "2024-11-19", "record": "9-5", "projected_wins_median": 45.0, "p10": 38.0,
        "p90": 52.0, "playoff_prob": 0.7, "top6_prob": 0.5, "seed1_prob": 0.1,
    }  # fmt: skip
    (repo.site_data / "history.json").write_text(json.dumps([seeded]))
    old = {"season": "2024-25", "team_summary": {"wins": 10, "losses": 5}}
    (repo.site_data / "predictions.json").write_text(json.dumps(old))
    run_update(repo, TODAY, offline=True, n_sims=50)
    log = _read(repo.site_data / "pregame_log.json")
    assert log[gid]["home_win_prob"] == 0.4 and log[gid]["pred_margin"] == -2.0
    history = _read(repo.site_data / "history" / "BOS.json")
    assert history[0] == seeded and len(history) == 2
    assert not (repo.site_data / "predictions.json").exists()
    assert not (repo.site_data / "history.json").exists()


def test_slate_record_counts_logged_picks(repo, monkeypatch):
    """Yesterday and total count logged picks on completed games from the tracking date on."""
    since, today, yesterday = "2024-11-01", date(2024, 11, 18), "2024-11-17"  # Nov 17 is a played round
    monkeypatch.setattr("celtics.pipeline.LEAGUE_TRACK_FROM", since)
    cur = pd.read_parquet(season_path(repo.raw_dir, 2024))
    done = cur[cur["home_pts"].notna()].reset_index(drop=True)
    log = {}
    for i, g in done.iterrows():  # a mix of home and away picks; every 7th game has no logged pick
        p = None if i % 7 == 0 else (0.7 if i % 3 else 0.3)
        log[g["game_id"]] = {"home_win_prob": p, "pred_margin": None, "logged_at": "2024-10-20T14:00:00"}
    repo.site_data.mkdir(parents=True)
    (repo.site_data / "pregame_log.json").write_text(json.dumps(log))

    expected = {"yesterday": {"correct": 0, "wrong": 0}, "total": {"correct": 0, "wrong": 0}}
    for g in done.itertuples():
        p = log[g.game_id]["home_win_prob"]
        day = g.date.strftime("%Y-%m-%d")
        if p is None or day < since:
            continue
        key = "correct" if (p >= 0.5) == (g.home_pts > g.away_pts) else "wrong"
        expected["total"][key] += 1
        if day == yesterday:
            expected["yesterday"][key] += 1

    run_update(repo, today, offline=True, n_sims=50)
    record = _read(repo.site_data / "slate.json")["record"]
    assert record == {"since": since, **expected}
    assert all(v > 0 for part in expected.values() for v in part.values())
    assert sum(expected["total"].values()) < sum(1 for e in log.values() if e["home_win_prob"] is not None)


def test_invalid_output_writes_nothing(repo, monkeypatch):
    run_update(repo, TODAY, offline=True, n_sims=50)
    before = _snapshot(repo)
    real = pipeline_module.team_file

    def broken(team, *args, **kwargs):
        out = real(team, *args, **kwargs)
        if team == "NYK":
            out["team_summary"]["p_playoffs"] = 1.5
        return out

    monkeypatch.setattr("celtics.pipeline.team_file", broken)
    with pytest.raises(DataValidationError):
        run_update(repo, date(2024, 11, 21), offline=True, n_sims=50)
    assert _snapshot(repo) == before


def test_run_update_rejects_corrupt_pregame_log(repo):
    repo.site_data.mkdir(parents=True)
    bad = {"g1": {"home_win_prob": 3.0, "pred_margin": 1.0, "logged_at": "2024-11-19T14:00:00"}}
    (repo.site_data / "pregame_log.json").write_text(json.dumps(bad))
    with pytest.raises(DataValidationError, match="pregame_log"):
        run_update(repo, TODAY, offline=True, n_sims=50)


def test_schema_rejects_incomplete_team_context(repo):
    run_update(repo, TODAY, offline=True, n_sims=200, now=datetime(2024, 11, 19, 14, 0))
    league = _read(repo.site_data / "league.json")
    del league["team_context"]["NYK"]
    with pytest.raises(ValidationError):
        League.model_validate(league)


def _next_row(pred):
    return next(g for g in pred["games"] if not g["completed"])


def test_run_update_publishes_injury_report(repo_players, opp_p):
    pred = run_update(repo_players, TODAY, offline=True, n_sims=100)
    report = pred["injury_report"]
    assert report["available"] is True
    assert report["as_of"] == "2024-11-20T12:00:00Z"
    assert set(report["teams"]) == {"BOS", opp_p}
    out = next(p for p in report["teams"][opp_p] if p["status"] == "Out")
    assert out["p_out"] == 1 and out["name"] == _pname(opp_p, 0)
    assert out["player_id"] == TEAM_INDEX[opp_p] * 100
    assert report["teams"]["BOS"] == []  # injured players only; BOS has none listed
    assert report["unmatched"] == []
    assert (repo_players.root / "data" / "injuries" / "2024-11-20.json").exists()
    on_disk = _bos(repo_players)
    TeamFile.model_validate(on_disk)
    assert on_disk == pred
    assert _next_row(on_disk)["win_prob_healthy"] is not None
    slate = _read(repo_players.site_data / "slate.json")
    game = next(
        g for d in slate["days"] for g in d["games"] if not g["completed"] and opp_p in (g["home"], g["away"])
    )
    side = "home" if game["home"] == opp_p else "away"
    assert [p["name"] for p in game["injuries"][side]] == [_pname(opp_p, 0)]


def _force_avail_model(monkeypatch):
    monkeypatch.setattr("celtics.pipeline.MODEL_NAME", "ridge_avail")


def _boom():
    raise RuntimeError("espn down")


@pytest.mark.parametrize("bad", [_boom, lambda: [], lambda: {}, lambda: {"injuries": None}])
def test_feed_unavailable_publishes_without_adjustment(repo_players, monkeypatch, bad):
    _force_avail_model(monkeypatch)
    seen = {}
    real = pipeline_module.prepare_sim_inputs

    def spy(feats, *args, **kwargs):
        seen["avail"] = feats.loc[~feats["completed"], ["home_avail", "away_avail"]]
        return real(feats, *args, **kwargs)

    monkeypatch.setattr("celtics.pipeline.fetch_espn_injuries", bad)
    monkeypatch.setattr("celtics.pipeline.prepare_sim_inputs", spy)
    pred = run_update(repo_players, TODAY, offline=True, n_sims=50)
    TeamFile.model_validate(pred)
    assert pred["injury_report"]["available"] is False
    assert _bos(repo_players)["injury_report"]["available"] is False
    assert (seen["avail"] == 0).all().all() and len(seen["avail"]) > 0
    row = _next_row(pred)
    assert row["win_prob"] == row["win_prob_healthy"]
    assert [d["label"] for d in row["drivers"]][-1] == "Injuries & availability"
    slate = _read(repo_players.site_data / "slate.json")
    assert slate["injury_report"] == {"available": False, "as_of": None}
    upcoming = [g for d in slate["days"] for g in d["games"] if not g["completed"]]
    assert upcoming
    for g in upcoming:
        assert g["injuries"] == {"home": [], "away": []}
        assert g["home_win_prob_healthy"] == g["home_win_prob"]


def test_run_update_with_feed_applies_live_avail(repo_players, opp_p, monkeypatch):
    _force_avail_model(monkeypatch)
    monkeypatch.setattr("celtics.pipeline.fetch_espn_injuries", lambda: _feed(opp_p, 7))  # best player
    pred = run_update(repo_players, TODAY, offline=True, n_sims=50)
    row = _next_row(pred)
    assert row["win_prob"] != row["win_prob_healthy"]
    slate = _read(repo_players.site_data / "slate.json")
    assert slate["injury_report"] == {"available": True, "as_of": "2024-11-20T12:00:00Z"}


def test_run_update_rejects_invalid_dtd_log(repo_players):
    repo_players.site_data.mkdir(parents=True)
    (repo_players.site_data / "dtd_log.json").write_text(json.dumps([{"date": "2024-11-19"}]))
    with pytest.raises(DataValidationError, match="dtd_log"):
        run_update(repo_players, TODAY, offline=True, n_sims=50)


def test_run_train_uses_player_logs(repo_players, monkeypatch):
    _force_avail_model(monkeypatch)
    seen = {}
    real = pipeline_module.load_or_train

    def spy(feats, *args, **kwargs):
        seen["avail"] = feats.loc[feats["completed"], "home_avail"]
        return real(feats, *args, **kwargs)

    monkeypatch.setattr("celtics.pipeline.load_or_train", spy)
    run_train(repo_players, TODAY)
    assert (seen["avail"] != 0).any()


def test_run_update_reports_unmatched_and_unknown_team(repo, opp, monkeypatch):
    feed = _feed(opp)
    feed["injuries"][0]["injuries"].append(
        {"status": "Out", "athlete": {"displayName": "Nobody Special"}, "details": {}}
    )
    feed["injuries"].append({"displayName": "Seattle SuperSonics", "injuries": []})
    monkeypatch.setattr("celtics.pipeline.fetch_espn_injuries", lambda: feed)
    pred = run_update(repo, TODAY, offline=True, n_sims=100)
    report = pred["injury_report"]
    assert set(report["teams"]) == {"BOS", opp}
    assert f"Nobody Special ({opp})" in report["unmatched"]
    assert all(u.endswith((f"({opp})", "(BOS)")) for u in report["unmatched"])  # only this game's teams
    ghost = next(p for p in report["teams"][opp] if p["name"] == "Nobody Special")
    assert ghost["player_id"] is None and ghost["game_value"] == 0 and ghost["expected_minutes"] == 0


def test_run_update_without_player_logs_still_publishes_report(repo):
    pred = run_update(repo, TODAY, offline=True, n_sims=100)
    TeamFile.model_validate(pred)
    row = _next_row(pred)
    assert row["win_prob"] == row["win_prob_healthy"]
    assert pred["injury_report"]["available"] is True
    assert not (repo.site_data / "dtd_log.json").exists()


def test_invalid_player_log_exits_3(repo_players, monkeypatch, capsys):
    path = player_season_path(repo_players.raw_dir, 2023)
    df = pd.read_parquet(path)
    pd.concat([df, df.iloc[[0]]], ignore_index=True).to_parquet(path, index=False)
    monkeypatch.chdir(repo_players.root)
    assert main(["--date", "2024-11-20", "update", "--offline"]) == 3
    assert "data validation failed" in capsys.readouterr().err
    assert not repo_players.site_data.exists() or _snapshot(repo_players) == {}


def test_dtd_log_written_and_validated(repo_players, opp_p, monkeypatch):
    monkeypatch.setattr("celtics.pipeline.fetch_espn_injuries", lambda: _feed(opp_p, 1, "Day-To-Day"))
    pred = run_update(repo_players, TODAY, offline=True, n_sims=100)
    log = DtdLog.validate_python(json.loads((repo_players.site_data / "dtd_log.json").read_text()))
    assert [c.name for c in log] == [_pname(opp_p, 1)] and log[0].played is None
    assert pred["injury_report"]["p_dtd"] == 0.5
    dtd = next(p for p in pred["injury_report"]["teams"][opp_p] if p["status"] == "Day-To-Day")
    assert dtd["p_out"] == 0.5


def test_healthy_equals_prediction_when_no_injuries(repo_players, monkeypatch):
    _force_avail_model(monkeypatch)
    monkeypatch.setattr("celtics.pipeline.fetch_espn_injuries", lambda: {"injuries": []})
    seen = {}
    real = pipeline_module.live_avail_and_baselines

    def spy(*args, **kwargs):
        live, baselines = real(*args, **kwargs)
        seen["baselines"], seen["live"] = baselines, live
        return live, baselines

    monkeypatch.setattr("celtics.pipeline.live_avail_and_baselines", spy)
    pred = run_update(repo_players, TODAY, offline=True, n_sims=50)
    row = _next_row(pred)
    assert pred["injury_report"]["available"] is True
    assert max(seen["baselines"].values()) > 0  # healthy is not avail 0
    first = seen["live"][seen["live"]["game_id"] == row["game_id"]].iloc[0]
    assert (first["home_avail"], first["away_avail"]) == (
        seen["baselines"]["BOS"] if row["home"] else seen["baselines"][row["opponent"]],
        seen["baselines"][row["opponent"]] if row["home"] else seen["baselines"]["BOS"],
    )
    assert round(row["win_prob"], 4) == round(row["win_prob_healthy"], 4)


def test_raw_feed_write_failure_keeps_the_parsed_feed(repo_players, opp_p, monkeypatch):
    def broken(path, obj, **kwargs):
        if "injuries" in str(path):
            raise OSError("disk full")
        return real(path, obj, **kwargs)

    real = pipeline_module.write_json_atomic
    monkeypatch.setattr("celtics.pipeline.write_json_atomic", broken)
    pred = run_update(repo_players, TODAY, offline=True, n_sims=50)
    assert pred["injury_report"]["available"] is True
    assert pred["injury_report"]["teams"][opp_p]


def test_legacy_history_merges_with_existing_boston_history(repo):
    def entry(d):
        return {
            "date": d, "record": "1-1", "projected_wins_median": 45.0, "p10": 38.0,
            "p90": 52.0, "playoff_prob": 0.7, "top6_prob": 0.5, "seed1_prob": 0.1,
        }  # fmt: skip

    (repo.site_data / "history").mkdir(parents=True)
    (repo.site_data / "history" / "BOS.json").write_text(json.dumps([entry("2024-11-10")]))
    (repo.site_data / "history.json").write_text(json.dumps([entry("2024-11-05")]))
    run_update(repo, TODAY, offline=True, n_sims=50)
    dates = [h["date"] for h in _read(repo.site_data / "history" / "BOS.json")]
    assert dates == ["2024-11-05", "2024-11-10", TODAY.isoformat()]
    assert not (repo.site_data / "history.json").exists()


def test_read_props_config_defaults(repo):
    cfg = read_props_config(repo)
    identity = {m: (1.0, 0.0) for m in MARKETS}
    assert cfg == ([], {s: "gbm" for s in BASE_STATS}, PROPS_DEFAULT_H2H_SHRINK, "normal", identity)
    assert cfg.pts_dist == "normal" and cfg.markets == [] and cfg.calibrators == identity


def test_run_props_backtest_writes_valid_file(repo_players, capsys):
    report = run_props_backtest(repo_players, TODAY, offline=True, test_seasons=[2024])
    path = repo_players.site_data / "props_backtest.json"
    assert path.read_text().startswith("{\n")  # indented
    PropsBacktest.model_validate(json.loads(path.read_text()))
    assert set(report["rate_models"]) == set(BASE_STATS)
    assert set(report["mae"]) == set(MARKETS)
    assert report["pts_dist"] in {"normal", "nb"}
    assert report["test_seasons"] == [2024] and report["train_from"] == 2016
    cfg = read_props_config(repo_players)
    assert cfg.markets == report["enabled_markets"]
    assert cfg.rate_kinds == report["rate_models"]
    assert cfg.h2h_shrink == report["h2h_shrink_minutes"]
    assert cfg.pts_dist == report["pts_dist"]
    assert set(report["calibrators"]) == set(MARKETS)
    assert cfg.calibrators == {m: (v["a"], v["b"]) for m, v in report["calibrators"].items()}


def test_cli_backtest_props_only(repo_players, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr("celtics.cli.run_backtest", lambda *a, **k: calls.append("team"))
    fake = {"mae": {m: {"model": 1.0, "last10": 2.0, "season": 3.0, "n": 5} for m in MARKETS},
            "enabled_markets": ["pts"], "pts_dist": "normal"}  # fmt: skip
    monkeypatch.setattr("celtics.cli.run_props_backtest", lambda *a, **k: fake)
    monkeypatch.chdir(repo_players.root)
    assert main(["backtest", "--props", "--offline"]) == 0
    assert calls == []
    lines = capsys.readouterr().out.splitlines()
    assert "pts  model=1.00 last10=2.00 season=3.00 ON" in lines
    assert "reb  model=1.00 last10=2.00 season=3.00 off" in lines


def test_calibration_holdout_fits_early_seasons_scores_late():
    import numpy as np

    rng = np.random.default_rng(1)
    n = 5000
    true = rng.uniform(0.1, 0.9, n)
    claimed = 1 / (1 + np.exp(-2.0 * np.log(true / (1 - true))))  # overconfident
    probs = pd.DataFrame(
        {"season": rng.choice([2018, 2019, 2020, 2021, 2022], n), "stat": "reb",
         "p": claimed, "over": (rng.random(n) < true).astype(float)}
    )  # fmt: skip
    out = pipeline_module._calibration_holdout(probs, [2018, 2019, 2020, 2021, 2022])
    assert out["fit_seasons"] == [2018, 2019] and out["eval_seasons"] == [2020, 2021, 2022]
    assert sum(b["n"] for b in out["before"]) == (probs["season"] >= 2020).sum()
    assert out["error"]["reb"]["after"] < out["error"]["reb"]["before"]
    assert pipeline_module._calibration_holdout(probs, [2020, 2021, 2022]) is None


# --- player props: daily step, --props-only ------------------------------------------------

PROPS_DAY = date(2024, 11, 19)  # the first unplayed synthetic round


def _first_unplayed(repo):
    cur = pd.read_parquet(season_path(repo.raw_dir, 2024))
    return cur[cur["home_pts"].isna()].sort_values(["date", "game_id"]).iloc[0]


def _feed_for(repo, lines_ok=True, odds=(-110, -110), state="pre"):
    """One ESPN event for the first unplayed game; pts lines (10.5) for two of its home players."""
    from celtics.data.espn_props import LINE_COLUMNS, EspnEvent, PropsFeed

    g = _first_unplayed(repo)
    event = EspnEvent("401", g["home_team"], g["away_team"], state, "2024-11-20T00:30Z")
    names = {f"a{k}": _pname(g["home_team"], k) for k in (5, 6)}
    lines = pd.DataFrame(
        [[a, "pts", 10.5, odds[0], odds[1], "2024-11-19T21:00Z"] for a in names], columns=LINE_COLUMNS
    )
    return PropsFeed([event], {"401": lines} if lines_ok else {}, "2024-11-19T21:00Z", names)


def _enable_all_markets(repo):
    report = {
        "enabled_markets": list(MARKETS),
        "rate_models": {s: "ridge" for s in BASE_STATS},
        "h2h_shrink_minutes": PROPS_DEFAULT_H2H_SHRINK,
        "pts_dist": "normal",
        "calibrators": {m: {"a": 1.0, "b": 0.0} for m in MARKETS},
    }
    repo.site_data.mkdir(parents=True, exist_ok=True)
    (repo.site_data / "props_backtest.json").write_text(json.dumps(report))


def _props(repo):
    return _read(repo.site_data / "props.json")


def _props_log(repo):
    return _read(repo.site_data / "props_log.json")


def test_full_update_writes_props(repo_players):
    _enable_all_markets(repo_players)
    run_update(repo_players, PROPS_DAY, offline=True, n_sims=50, props_fetch=lambda d, c: _feed_for(repo_players))
    props = _props(repo_players)
    PropsFile.model_validate(props)
    PropsLog.validate_python(_props_log(repo_players))
    assert "\n" not in (repo_players.site_data / "props.json").read_text()  # compact
    assert (repo_players.site_data / "props_log.json").read_text().startswith("[\n")  # indented
    assert props["available"] is True and props["projections"]
    assert props["lines_as_of"] == "2024-11-19T21:00Z"
    g = _first_unplayed(repo_players)
    cur = pd.read_parquet(season_path(repo_players.raw_dir, 2024))
    assert {p["game_id"] for p in props["projections"]} == set(cur.loc[cur["date"] == pd.Timestamp(PROPS_DAY), "game_id"])
    game = next(p for p in props["projections"] if p["game_id"] == g["game_id"])
    assert set(game["players"][0]["stats"]) == set(MARKETS)
    lined = [pl["stats"]["pts"] for pl in game["players"] if pl["stats"]["pts"]["line"] is not None]
    assert len(lined) == 2 and all(s["line"] == 10.5 and s["p_over"] is not None for s in lined)
    assert props["picks"], "two strongly-over lines at -110 should become picks"
    assert all(p["key"] in {q["key"] for q in _props_log(repo_players)} for p in props["picks"])
    assert all(p["date"] == "2024-11-19" and p["shown_at"] == props["generated_at"] for p in props["picks"])
    assert props["record"]["since"] == PROPS_TRACK_FROM
    assert (repo_players.model_dir / "props.joblib").exists()


def test_feed_failure_still_publishes(repo_players):
    _enable_all_markets(repo_players)
    run_update(repo_players, PROPS_DAY, offline=True, n_sims=50, props_fetch=lambda *a, **k: None)
    props = _props(repo_players)
    assert props["available"] is False and props["picks"] == []
    assert props["projections"], "projections are built without lines"
    assert (repo_players.site_data / "league.json").exists()


def test_feed_without_lines_is_unavailable(repo_players):
    _enable_all_markets(repo_players)
    run_update(
        repo_players, PROPS_DAY, offline=True, n_sims=50,
        props_fetch=lambda d, c: _feed_for(repo_players, lines_ok=False),
    )  # fmt: skip
    props = _props(repo_players)
    assert props["available"] is False and props["picks"] == [] and props["projections"]


def test_props_exception_does_not_block_update(repo_players, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("props bug")

    monkeypatch.setattr("celtics.pipeline.upcoming_players", boom)
    run_update(repo_players, PROPS_DAY, offline=True, n_sims=50, props_fetch=lambda d, c: _feed_for(repo_players))
    props = _props(repo_players)
    assert props["available"] is False and props["projections"] == []
    assert (repo_players.site_data / "league.json").exists()


def test_props_exception_keeps_locked_picks(repo_players, monkeypatch):
    _enable_all_markets(repo_players)
    run_update(repo_players, PROPS_DAY, offline=True, n_sims=50, props_fetch=lambda d, c: _feed_for(repo_players))
    first = _props(repo_players)["picks"]
    assert first
    monkeypatch.setattr("celtics.pipeline.upcoming_players", lambda *a, **k: 1 / 0)
    run_update(repo_players, PROPS_DAY, props_only=True, props_fetch=lambda d, c: _feed_for(repo_players))
    props = _props(repo_players)
    assert props["available"] is False and props["picks"] == first
    assert [p["key"] for p in _props_log(repo_players)] == [p["key"] for p in first]


def test_offline_default_fetches_no_props(repo_players, monkeypatch):
    monkeypatch.setattr("celtics.pipeline.fetch_props_feed", lambda *a, **k: pytest.fail("fetched offline"))
    run_update(repo_players, TODAY, offline=True, n_sims=50)  # no games today: cheap
    assert _props(repo_players)["available"] is False


def test_update_without_player_logs_publishes_empty_props(repo):
    run_update(repo, TODAY, offline=True, n_sims=50)
    props = _props(repo)
    PropsFile.model_validate(props)
    assert props["available"] is False and props["projections"] == [] and props["picks"] == []


def test_props_only_does_not_touch_season_files(repo_players, monkeypatch):
    _enable_all_markets(repo_players)
    feed = lambda d, c: _feed_for(repo_players)  # noqa: E731
    run_update(repo_players, PROPS_DAY, offline=True, n_sims=50, props_fetch=feed)
    before = {
        p: p.read_bytes()
        for p in repo_players.site_data.rglob("*.json")
        if p.name not in ("props.json", "props_log.json")
    }

    def refetched(*a, **k):
        raise AssertionError("refetched")

    monkeypatch.setattr("celtics.pipeline.refresh", refetched)
    monkeypatch.setattr("celtics.pipeline.refresh_players", refetched)
    monkeypatch.setattr("celtics.pipeline.simulate_season", refetched)
    props = run_update(repo_players, PROPS_DAY, props_only=True, props_fetch=feed)
    assert {p: p.read_bytes() for p in before} == before
    assert props == _props(repo_players)
    PropsFile.model_validate(props)


def test_props_only_keeps_locked_picks(repo_players):
    _enable_all_markets(repo_players)
    run_update(repo_players, PROPS_DAY, offline=True, n_sims=50, props_fetch=lambda d, c: _feed_for(repo_players))
    first = _props(repo_players)["picks"]
    assert first
    run_update(
        repo_players, PROPS_DAY, props_only=True,
        props_fetch=lambda d, c: _feed_for(repo_players, odds=(-150, +120)),
    )  # fmt: skip
    second = _props(repo_players)["picks"]
    assert [(p["key"], p["odds"], p["line"], p["side"]) for p in second] == [
        (p["key"], p["odds"], p["line"], p["side"]) for p in first
    ]
    assert len(_props_log(repo_players)) == len(first)


def test_started_games_add_no_picks_and_are_unavailable(repo_players):
    _enable_all_markets(repo_players)
    run_update(
        repo_players, PROPS_DAY, offline=True, n_sims=50,
        props_fetch=lambda d, c: _feed_for(repo_players, state="in"),
    )  # fmt: skip
    props = _props(repo_players)
    assert props["available"] is False and props["picks"] == []  # lines only for a started game
    assert props["lines_as_of"] is None and props["projections"]


def test_props_only_needs_a_trained_team_model(repo_players):
    with pytest.raises(DataValidationError, match="no trained team model"):
        run_update(repo_players, PROPS_DAY, props_only=True, props_fetch=lambda d, c: None)
    assert not (repo_players.site_data / "props.json").exists()


def test_props_model_cache_and_retrain(repo_players, monkeypatch):
    from celtics.data.cache import load_all, load_all_players
    from celtics.features.props import prop_rows

    games, players = load_all(repo_players.raw_dir), load_all_players(repo_players.raw_dir)
    rows = prop_rows(games, players, pd.Series(dtype=float))
    kinds = {s: "ridge" for s in BASE_STATS}
    fits = []
    real = pipeline_module.fit_prop_model
    monkeypatch.setattr("celtics.pipeline.fit_prop_model", lambda *a, **k: fits.append(1) or real(*a, **k))
    load = pipeline_module.load_or_train_props
    built = []
    lazy = lambda: built.append(1) or rows  # noqa: E731
    first = load(lazy, repo_players, PROPS_DAY, kinds, 300.0)
    assert fits == [1] and built == [1] and first.trained_on == PROPS_DAY.isoformat()
    assert (repo_players.model_dir / "props.joblib").exists()
    load(lazy, repo_players, PROPS_DAY + pd.Timedelta(days=6), kinds, 300.0)
    assert fits == [1] and built == [1]  # fresh cache, same config: rows never built
    assert load(lazy, repo_players, PROPS_DAY, kinds, 100.0).h2h_shrink == 100.0  # shrink changed
    load(lazy, repo_players, PROPS_DAY, {**kinds, "pts": "gbm"}, 100.0)  # rate kinds changed
    load(lazy, repo_players, PROPS_DAY + pd.Timedelta(days=7), {**kinds, "pts": "gbm"}, 100.0)  # stale
    load(rows, repo_players, PROPS_DAY + pd.Timedelta(days=7), {**kinds, "pts": "gbm"}, 100.0, force=True)
    assert len(fits) == 5
    model = pipeline_module.load_prop_model(repo_players.model_dir / "props.joblib")
    assert model.h2h_shrink == 100.0 and model.rate_kinds["pts"] == "gbm"


def test_cli_update_props_only(repo_players, monkeypatch, capsys):
    monkeypatch.setattr("celtics.cli.run_update", lambda *a, **k: {"picks": [{}, {}], "available": True})
    monkeypatch.chdir(repo_players.root)
    assert main(["update", "--props-only"]) == 0
    assert capsys.readouterr().out.strip() == "props: 2 picks (available)"
    monkeypatch.setattr("celtics.cli.run_update", lambda *a, **k: {"picks": [], "available": False})
    assert main(["update", "--props-only"]) == 0
    assert capsys.readouterr().out.strip() == "props: 0 picks (no lines)"


def test_picks_ranked_by_edge_locked_first_in_log(repo_players):
    _enable_all_markets(repo_players)
    cur = pd.read_parquet(season_path(repo_players.raw_dir, 2024))
    first = _first_unplayed(repo_players)
    other = cur[(cur["date"] == pd.Timestamp(PROPS_DAY)) & (cur["game_id"] != first["game_id"])].iloc[0]
    pid = TEAM_INDEX[other["home_team"]] * 100 + 3
    locked = {
        "key": f"2024-11-19:{other['game_id']}:{pid}:reb", "date": "2024-11-19", "game_id": other["game_id"],
        "player_id": pid, "player_name": _pname(other["home_team"], 3), "team": other["home_team"],
        "opp": other["away_team"], "home": True, "market": "reb", "side": "over", "line": 3.5, "odds": -110,
        "p_model": 0.58, "p_implied": 0.52, "edge": 0.06, "ev": 0.1, "proj": 4.0, "why": [],
        "shown_at": "2024-11-19T15:00:00+00:00", "result": None, "actual": None, "units": None,
    }  # fmt: skip
    (repo_players.site_data / "props_log.json").write_text(json.dumps([locked]))
    run_update(repo_players, PROPS_DAY, props_only=False, offline=True, n_sims=50,
               props_fetch=lambda d, c: _feed_for(repo_players))  # fmt: skip
    picks = _props(repo_players)["picks"]
    assert len(picks) >= 2 and picks[-1]["key"] == locked["key"]
    assert picks[0]["edge"] >= 0.12
    assert [p["edge"] for p in picks] == sorted((p["edge"] for p in picks), reverse=True)
    assert _props_log(repo_players)[0]["key"] == locked["key"]  # the log keeps shown order


def test_invalid_props_fallback_does_not_block_update(repo_players, monkeypatch):
    monkeypatch.setattr("celtics.pipeline.props_file", lambda *a, **k: {"broken": True})
    run_update(repo_players, PROPS_DAY, offline=True, n_sims=50, props_fetch=lambda d, c: _feed_for(repo_players))
    assert (repo_players.site_data / "league.json").exists()
    assert not (repo_players.site_data / "props.json").exists()
