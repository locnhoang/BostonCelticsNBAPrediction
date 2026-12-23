from datetime import date

import pandas as pd
import pytest

from celtics.data.parse import empty_players, playerlog_to_frame
from celtics.export.props import (
    candidates,
    grade_picks,
    no_vig,
    pick_key,
    price,
    props_file,
    props_record,
    select_picks,
    why_lines,
    yesterday_block,
)
from celtics.export.schema import PropsFile, PropsLog
from tests.factories import make_games, player_rows

DAY = "2026-12-22"


def _table(rows):
    base = dict(
        date=DAY, game_id="G", player_id=1, player_name="P", team="BOS", opp="NYK", home=True,
        market="pts", line=20.5, over_odds=-110, under_odds=-110, p_over=0.60, proj=22.0,
        min_pred=30.0, dtd=False, state="pre", why=["minutes 30 (usual 30)"],
    )  # fmt: skip
    return pd.DataFrame([{**base, **r} for r in rows])


def _cands(rows):
    base = dict(
        date=DAY, game_id="G", player_id=1, player_name="P", team="BOS", opp="NYK", home=True,
        market="pts", line=20.5, over_odds=-110, under_odds=-110, p_over=0.6, proj=22.0,
        min_pred=30.0, dtd=False, state="pre", why=[], side="over", p_model=0.6,
        p_implied=0.5, edge=0.1, ev=0.1, odds=-110,
    )  # fmt: skip
    return pd.DataFrame([{**base, **r} for r in rows])


def _pick(**kw):
    base = dict(
        date=DAY, game_id="G", player_id=1, player_name="P", team="BOS", opp="NYK", home=True,
        market="pts", side="over", line=20.5, odds=-110, p_model=0.6, p_implied=0.5, edge=0.1,
        ev=0.1, proj=22.0, why=[], shown_at="t", result=None, actual=None, units=None,
    )  # fmt: skip
    p = {**base, **kw}
    p["key"] = pick_key(p["date"], p["game_id"], p["player_id"], p["market"])
    return p


def test_no_vig_and_edge():
    po, pu = no_vig(-110, -110)
    assert po == pytest.approx(0.5) and pu == pytest.approx(0.5)
    p = price(0.60, -110, -110)
    assert p["side"] == "over" and p["edge"] == pytest.approx(0.10)
    assert p["ev"] == pytest.approx(0.60 * (100 / 110) - 0.40)
    assert price(0.30, +150, -190)["side"] == "under"


def test_candidate_filters():
    t = _table([
        dict(player_id=1), dict(player_id=2, min_pred=19.9), dict(player_id=3, dtd=True),
        dict(player_id=4, market="ast"), dict(player_id=5, state="in"), dict(player_id=6, under_odds=None),
    ])  # fmt: skip
    out = candidates(t, enabled=["pts"])
    assert out.player_id.tolist() == [1]
    assert {"side", "p_model", "p_implied", "edge", "ev", "odds"} <= set(out.columns)


def test_select_caps_and_min_edge():
    c = _cands([
        dict(player_id=1, game_id="A", market="pts", edge=0.20),
        dict(player_id=1, game_id="A", market="reb", edge=0.19),  # 1 per player
        dict(player_id=2, game_id="G", edge=0.18), dict(player_id=3, game_id="G", edge=0.17),
        dict(player_id=4, game_id="G", edge=0.16), dict(player_id=5, game_id="G", edge=0.15),  # 3 per game
        dict(player_id=6, game_id="B", edge=0.049),  # below min
    ])  # fmt: skip
    picks = select_picks(c, [], "t")
    assert [(p["player_id"], p["market"]) for p in picks] == [
        (1, "pts"),
        (2, "pts"),
        (3, "pts"),
        (4, "pts"),
    ]
    assert picks[0]["shown_at"] == "t" and picks[0]["result"] is None
    assert picks[0]["key"] == f"{DAY}:A:1:pts"


def test_fewer_than_ten_is_not_padded():
    c = _cands([dict(player_id=i, game_id=f"G{i}", edge=0.06) for i in range(4)])
    assert len(select_picks(c, [], "t")) == 4


def test_ten_pick_cap():
    c = _cands([dict(player_id=i, game_id=f"G{i}", edge=0.2 - i * 0.001) for i in range(14)])
    assert len(select_picks(c, [], "t")) == 10


def test_locked_picks_hold_slots_and_caps():
    locked = [_pick(player_id=i, game_id=f"G{i}") for i in range(9)] + [
        _pick(player_id=99, game_id="G")
    ]
    c = _cands([
        dict(player_id=50, game_id="X", edge=0.3), dict(player_id=51, game_id="Y", edge=0.2),
        dict(player_id=99, market="reb", game_id="G", edge=0.4),
    ])  # fmt: skip
    assert [p["player_id"] for p in select_picks(c, locked, "t")] == []  # 10 already: no room
    # nine locked leave one slot, the highest edge not already locked takes it
    assert [p["player_id"] for p in select_picks(c, locked[:9], "t")] == [99]


def test_locked_count_toward_game_and_ignore_other_dates():
    locked = [_pick(player_id=i, game_id="G") for i in (1, 2, 3)]
    c = _cands([dict(player_id=4, game_id="G", edge=0.3), dict(player_id=5, game_id="H", edge=0.1)])
    assert [p["player_id"] for p in select_picks(c, locked, "t")] == [5]
    old = [_pick(player_id=i, game_id=f"G{i}", date="2026-12-21") for i in range(10)]
    assert len(select_picks(c, old, "t")) == 2


def test_select_skips_started_games_keeps_locked():
    locked = [_pick(player_id=1, game_id="E")]
    c = candidates(
        _table([dict(player_id=2, game_id="E", state="in"), dict(player_id=3, game_id="L")]),
        ["pts"],
    )
    new = select_picks(c, locked, "t")
    assert [p["player_id"] for p in new] == [3]


def _players(rows):
    raw = pd.DataFrame(
        [player_rows("0020000001", DAY, "BOS", pid, f"P{pid}", m, **st) for pid, m, st in rows]
    )
    return playerlog_to_frame(raw, 2026)


def _game_players(rows):
    return _players(rows)


GAMES = make_games([("0020000001", 2026, DAY, "BOS", "NYK", 110, 100)])


def _gpick(**kw):
    return _pick(game_id="0020000001", **kw)


def test_grade_win_loss_push_void():
    players = _game_players([(1, 35, dict(pts=30)), (2, 30, dict(pts=20)), (3, 0, {})])
    log = [
        _gpick(player_id=1, line=27.5, side="over", odds=-110), _gpick(player_id=2, line=20.0, side="over"),
        _gpick(player_id=3, line=10.5), _gpick(player_id=4, line=10.5),
    ]  # fmt: skip
    g = grade_picks(log, GAMES, players, date(2026, 12, 23))
    assert [p["result"] for p in g] == ["win", "push", "void", "void"]
    assert g[0]["units"] == pytest.approx(100 / 110) and g[0]["actual"] == 30
    assert g[1]["units"] == 0 and g[2]["units"] == 0
    assert log[0]["result"] is None  # input untouched
    assert props_record(g, "2026-12-01") == {
        "since": "2026-12-01", "wins": 1, "losses": 0, "pushes": 1, "voids": 2, "units": pytest.approx(100 / 110),
    }  # fmt: skip
    assert props_record(g, "2026-12-23")["voids"] == 0


def test_grade_loss_and_positive_odds():
    players = _game_players([(1, 35, dict(pts=10)), (2, 30, dict(pts=30))])
    log = [_gpick(player_id=1, line=20.5), _gpick(player_id=2, line=20.5, side="over", odds=150),
           _gpick(player_id=2, line=20.5, side="under", odds=150, market="pts_ast")]  # fmt: skip
    g = grade_picks(log, GAMES, players, date(2026, 12, 23))
    assert [p["result"] for p in g] == ["loss", "win", "loss"]
    assert [p["units"] for p in g] == [-1, 1.5, -1]


def test_grade_combo_market_uses_sum():
    players = _game_players([(1, 30, dict(pts=20, oreb=3, dreb=5, ast=5))])
    log = [_gpick(player_id=1, market="pra", line=32.5, side="over"),
           _gpick(player_id=1, market="reb", line=7.5, side="over")]  # fmt: skip
    g = grade_picks(log, GAMES, players, date(2026, 12, 23))
    assert g[0]["result"] == "win" and g[0]["actual"] == 33
    assert g[1]["result"] == "win" and g[1]["actual"] == 8


def test_grade_pending_without_box_rows():
    assert grade_picks([_gpick()], GAMES, empty_players(), date(2026, 12, 23))[0]["result"] is None


def test_grade_postponed_voids_after_two_days():
    games = make_games([("0020000001", 2026, DAY, "BOS", "NYK", None, None)])
    assert grade_picks([_gpick()], games, empty_players(), date(2026, 12, 23))[0]["result"] is None
    assert (
        grade_picks([_gpick()], games, empty_players(), date(2026, 12, 24))[0]["result"] == "void"
    )


def test_no_void_on_cached_games():
    games = make_games([("0020000001", 2026, DAY, "BOS", "NYK", None, None)])
    g = grade_picks([_gpick()], games, empty_players(), date(2026, 12, 30), allow_void=False)
    assert g[0]["result"] is None
    missing = make_games([("0020000002", 2026, DAY, "BOS", "NYK", None, None)])
    assert grade_picks([_gpick()], missing, empty_players(), date(2026, 12, 30), allow_void=False)[0]["result"] is None


def test_graded_picks_are_not_regraded():
    done = _gpick(result="loss", actual=1.0, units=-1.0)
    assert grade_picks([done], GAMES, empty_players(), date(2026, 12, 23))[0] == done


def test_yesterday_block():
    log = [_pick(result="win", units=0.9, actual=30.0), _pick(player_id=2, result="loss", units=-1.0, actual=1.0),
           _pick(player_id=3, result="push", units=0.0, actual=20.5), _pick(player_id=4, date="2026-12-20", result="win", units=1.0)]  # fmt: skip
    y = yesterday_block(log, date(2026, 12, 23))
    assert (y["date"], y["wins"], y["losses"], y["pushes"]) == (DAY, 1, 1, 1)
    assert y["units"] == pytest.approx(-0.1) and len(y["picks"]) == 3


def _why_row(**kw):
    base = dict(
        market="pts", opp="POR", role="wing", min_pred=37.0, min_l10=33.0, top_out_name="Jaylen Brown",
        rate_pred_pts=0.8, opp_allow_pts=1.08, h2h_pts=0.0, exp_poss=102.0, b2b=0.0, proj=31.0,
    )  # fmt: skip
    return pd.Series({**base, **kw})


def _league():
    return pd.DataFrame([
        dict(opp="POR", role="wing", opp_allow_pts=1.12, exp_poss=102.0),
        dict(opp="NYK", role="wing", opp_allow_pts=1.00, exp_poss=98.0),
        dict(opp="LAL", role="wing", opp_allow_pts=0.90, exp_poss=100.0),
    ])  # fmt: skip


def test_why_lines_agree_with_side():
    row = _why_row()
    over = why_lines(row, "over", _league())
    assert over[0] == "minutes 37 (Jaylen Brown out)"
    assert "POR allows 1st-most to wings" in over
    assert len(over) <= 3
    assert all("Brown" not in w for w in why_lines(row, "under", _league()))


def test_why_lines_other_factors():
    row = _why_row(
        top_out_name=None,
        min_pred=30.0,
        min_l10=33.0,
        opp_allow_pts=0.9,
        h2h_pts=0.15,
        b2b=1.0,
        exp_poss=98.0,
    )
    under = why_lines(row, "under", _league())
    assert "minutes 30 (usual 33)" in under
    assert "POR allows 3rd-fewest to wings" in under or "POR allows 1st-fewest to wings" in under
    assert len(under) <= 3
    assert not any("+15%" in w for w in under)
    over = why_lines(row, "over", _league())
    assert "+15% vs POR in recent seasons" in over


def test_props_file_validates():
    f = props_file("2026-12-22T12:00:00Z", date(2026, 12, 22), None, False, [], [], [], [])
    parsed = PropsFile.model_validate(f)
    assert parsed.available is False and parsed.record.wins == 0 and parsed.yesterday.picks == []
    p = _pick(result="win", units=0.9, actual=30.0, date="2026-12-21")
    f = props_file("g", date(2026, 12, 22), "2026-12-22T15:00:00Z", True, ["pts"], [_pick()], [
        dict(game_id="G", home="BOS", away="NYK", players=[dict(
            player_id=1, name="P", team="BOS", min=30.0, dtd=False,
            stats={"pts": dict(mean=20.0, p10=10.0, p90=30.0, line=20.5, p_over=0.45),
                   "ast": dict(mean=3.0, p10=1.0, p90=5.0, line=None, p_over=None)})])], [p],
                   since="2026-12-01")  # fmt: skip
    parsed = PropsFile.model_validate(f)
    assert parsed.yesterday.wins == 1 and parsed.record.wins == 1
    PropsLog.validate_python([p, _pick()])
