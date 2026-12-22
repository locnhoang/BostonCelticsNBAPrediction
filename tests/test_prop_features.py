from datetime import date

import numpy as np
import pandas as pd
import pytest

from celtics.features.build import build_features
from celtics.features.props import (
    BASE_STATS,
    MIN_FEATURES,
    RATE_FEATURES,
    pregame_margins,
    prop_rows,
    team_form,
    upcoming_players,
    with_h2h,
)
from tests.synth import make_league, make_players

STAT_COLS = ["min", "pts", "oreb", "dreb", "ast", "fg3m", "stl", "blk"]


@pytest.fixture(scope="module")
def league():  # 2015..2017, 2017 current with 15 completed rounds
    games = make_league([2015, 2016, 2017], current=2017)
    players = make_players(games)
    margins = pregame_margins(build_features(games, players), "ridge")
    return games, players, margins


@pytest.fixture(scope="module")
def rows(league):
    return prop_rows(*league)


def _rotation(players, team, nxt_id):
    ids = sorted(players.loc[players.team == team, "player_id"].unique())
    return pd.DataFrame(
        {
            "game_id": nxt_id,
            "team": team,
            "player_id": ids,
            "player_name": [f"{team} Player {i % 100}" for i in ids],
            "p_out": 0.0,
        }
    )


def test_features_are_point_in_time(league, rows):
    games, players, margins = league
    target = rows[rows.season == 2016].iloc[500]
    bumped = players.copy()
    hit = bumped.game_id == target.game_id
    bumped.loc[hit, STAT_COLS] *= 3
    bumped_games = games.copy()
    ghit = bumped_games.game_id == target.game_id
    bumped_games.loc[ghit, ["home_pts", "away_pts", "poss"]] *= 3
    again = (
        prop_rows(bumped_games, bumped, margins)
        .set_index(["game_id", "player_id"])
        .loc[(target.game_id, target.player_id)]
    )
    cols = MIN_FEATURES + sorted(
        {c for f in RATE_FEATURES.values() for c in f if not c.startswith("h2h_")}
    )
    helpers = ["role", "h2h_minutes", "min_l10", "exp_poss"] + [
        f"{p}_{s}"
        for s in BASE_STATS
        for p in ("h2h_rate", "rate", "avg_l10", "avg_season", "opp_allow")
    ]
    pd.testing.assert_series_equal(again[cols + helpers], target[cols + helpers], check_names=False)
    assert again["pts"] != target["pts"]  # the target itself did change


def test_rows_are_completed_appearances_from_first_props_season(league, rows):
    games, players, _ = league
    played = players[(players["min"] > 0) & (players.season >= 2016)]
    assert len(rows) == len(played)
    assert not rows.duplicated(["game_id", "player_id"]).any()
    assert set(rows["role"]) <= {"guard", "wing", "big"}
    assert rows[MIN_FEATURES].notna().all().all()
    for stat, cols in RATE_FEATURES.items():
        assert rows[[c for c in cols if not c.startswith("h2h_")]].notna().all().all(), stat
    assert (
        rows["reb"]
        == played.set_index(["game_id", "player_id"])
        .loc[list(zip(rows.game_id, rows.player_id, strict=True))]
        .eval("oreb + dreb")
        .to_numpy()
    ).all()


def test_starters_and_minutes_features_track_the_roster(rows):
    late = rows[rows.season == 2016]
    by_k = late.assign(k=late.player_id % 100).groupby("k")
    assert by_k["starter"].mean()[[0, 1, 2]].gt(0.8).all()
    assert by_k["starter"].mean()[[7, 8, 9]].lt(0.1).all()
    assert by_k["min_l10"].mean()[0] == pytest.approx(36, abs=2)
    assert late["games_since_return"].between(0, 10).all()
    assert late["b2b"].isin([0, 1]).all()


def test_upcoming_rows_have_features_and_no_targets(league):
    games, players, margins = league
    nxt = games[games.home_pts.isna()].iloc[0]
    up = pd.concat(
        [
            _rotation(players, nxt.home_team, nxt.game_id),
            _rotation(players, nxt.away_team, nxt.game_id),
        ],
        ignore_index=True,
    )
    home_ids = up.loc[up.team == nxt.home_team, "player_id"].tolist()
    up.loc[up.player_id == home_ids[0], "p_out"] = 1.0
    up.loc[up.player_id == home_ids[1], "p_out"] = 0.5
    out = prop_rows(games, players, margins, up)
    tonight = out[out.game_id == nxt.game_id]
    assert len(tonight) == 19 and tonight["pts"].isna().all()
    assert tonight.loc[tonight.dtd, "player_id"].tolist() == [home_ids[1]]
    assert tonight.loc[tonight.team == nxt.home_team, "out_min_share"].gt(0).all()
    assert tonight.loc[tonight.team == nxt.away_team, "opp_out_min_share"].gt(0).all()
    assert (
        tonight.loc[tonight.team == nxt.home_team, "top_out_name"] == f"{nxt.home_team} Player 0"
    ).all()
    assert tonight[MIN_FEATURES].notna().all().all()
    assert (tonight.loc[tonight.team == nxt.home_team, "home"]).all()


def test_first_career_game_has_finite_features(league):  # Review Focus 4
    games, players, margins = league
    nxt = games[games.home_pts.isna()].iloc[0]
    up = _rotation(players, nxt.home_team, nxt.game_id)
    up = pd.concat(
        [up, pd.DataFrame([{"game_id": nxt.game_id, "team": nxt.home_team, "player_id": 999999,
                            "player_name": "New Guy", "p_out": 0.0}])],
        ignore_index=True,
    )  # fmt: skip
    row = prop_rows(games, players, margins, up).query("player_id == 999999").iloc[0]
    assert np.isfinite(row[MIN_FEATURES + [f"rate_{s}" for s in BASE_STATS]].astype(float)).all()


def test_with_h2h_shrinks_toward_overall():
    rows = pd.DataFrame(
        {
            "h2h_minutes": [100.0],
            **{f"h2h_rate_{s}": [0.8 if s == "pts" else 0.0] for s in BASE_STATS},
            **{f"rate_{s}": [0.5 if s == "pts" else 0.0] for s in BASE_STATS},
        }
    )
    assert with_h2h(rows, 300.0)["h2h_pts"].iloc[0] == pytest.approx(
        (100 * 0.8 + 300 * 0.5) / 400 / 0.5 - 1
    )
    assert with_h2h(rows, None)["h2h_pts"].iloc[0] == 0.0
    assert with_h2h(rows, 300.0)["h2h_reb"].iloc[0] == 0.0  # rate 0


def test_pregame_margins_out_of_sample(league):
    games, players, margins = league
    assert margins[games[games.season == 2015].game_id].isna().all()
    assert margins[games[(games.season == 2016)].game_id].notna().all()


def test_team_form_starts_each_season_from_league_average(league):
    games, _, _ = league
    form = team_form(games)
    assert list(form.columns) == ["game_id", "team", "poss_pre", "ortg_pre", "drtg_pre"]
    assert len(form) == 2 * len(games)
    first = games[games.season == 2016].sort_values("date").iloc[0]
    opening = form[form.game_id == first.game_id]
    assert opening["poss_pre"].eq(100.0).all()  # synth poss is always 100
    assert opening["ortg_pre"].nunique() == 1 and opening["drtg_pre"].nunique() == 1


def test_upcoming_players_uses_rotation_and_injuries(league):
    games, players, _ = league
    nxt = games[games.home_pts.isna()].iloc[0]
    star = int(players.loc[players.team == nxt.home_team, "player_id"].min())
    injuries = pd.DataFrame(
        [
            {
                "team": nxt.home_team,
                "name": "x",
                "status": "Out",
                "return_date": None,
                "player_id": star,
            }
        ]
    )
    up = upcoming_players(games, players, [nxt.game_id], injuries, 2017, date(2018, 1, 1), 0.4)
    assert list(up.columns) == ["game_id", "team", "player_id", "player_name", "p_out"]
    assert set(up.team) == {nxt.home_team, nxt.away_team} and len(up) == 20
    assert up.set_index("player_id").loc[star, "p_out"] == 1.0
    assert up["p_out"].sum() == 1.0


def _tonight(league, p_outs):
    games, players, margins = league
    nxt = games[games.home_pts.isna()].iloc[0]
    up = pd.concat(
        [
            _rotation(players, nxt.home_team, nxt.game_id),
            _rotation(players, nxt.away_team, nxt.game_id),
        ],
        ignore_index=True,
    )
    home_ids = up.loc[up.team == nxt.home_team, "player_id"].tolist()
    for k, p in p_outs.items():
        up.loc[up.player_id == home_ids[k], "p_out"] = p
    out = prop_rows(games, players, margins, up)
    return out[out.game_id == nxt.game_id].set_index("player_id"), home_ids


def test_dtd_player_is_not_his_own_missing_teammate(league):
    with_dtd, ids = _tonight(league, {0: 1.0, 1: 0.5})
    without, _ = _tonight(league, {0: 1.0})
    dtd = ids[1]
    assert with_dtd.loc[dtd, "out_min_share"] == pytest.approx(without.loc[dtd, "out_min_share"])
    assert with_dtd.loc[ids[2], "out_min_share"] > without.loc[ids[2], "out_min_share"]
    only_dtd, _ = _tonight(league, {1: 0.6})
    assert only_dtd.loc[ids[1], "top_out_name"] is None
    assert only_dtd.loc[ids[1], "out_min_share"] == 0.0
    assert only_dtd.loc[ids[2], "top_out_name"] == only_dtd.loc[ids[1], "player_name"]


def test_live_starters_ignore_likely_absentees(league):
    tonight, ids = _tonight(league, {0: 0.6})
    home = tonight.loc[ids]
    assert home["starter"].sum() == 6  # 5 from the p_out < 0.5 pool, plus the 0.6 star
    assert home.loc[ids[5], "starter"] == 1.0  # the sixth man moves into the top 5
    assert home.loc[ids[0], "starter"] == 1.0


def test_season_rate_is_shrunk_toward_rate(rows):
    early = rows[rows.season == 2016].groupby("player_id").head(1)
    assert (early["season_rate_pts"] - early["rate_pts"]).abs().max() < 1e-9
    assert rows["season_rate_pts"].max() < 1.5
