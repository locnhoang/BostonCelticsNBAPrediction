import numpy as np
import pandas as pd
import pytest

from celtics.evaluate.props_backtest import (
    calibration,
    calibration_bins,
    calibration_probs,
    choose_h2h,
    choose_rate_kinds,
    enabled_markets,
    fit_calibrators,
    mae_table,
    walk_forward_props,
)
from celtics.features.props import BASE_STATS, MARKETS, prop_rows, with_h2h
from celtics.models.props import fit_prop_model

RIDGE = {s: "ridge" for s in BASE_STATS}


@pytest.fixture(scope="module")
def rows(prop_league):
    return prop_rows(*prop_league)


def test_enabled_markets_gate():
    mae = {m: {"model": 1.0, "last10": 2.0, "season": 2.0, "n": 10} for m in MARKETS}
    mae["ast"]["model"] = 2.5  # ast fails
    assert enabled_markets(mae) == ["pts", "reb", "fg3m", "stl", "blk", "pts_reb"]


def test_enabled_markets_needs_both_baselines():
    mae = {m: {"model": 1.0, "last10": 2.0, "season": 2.0, "n": 10} for m in MARKETS}
    mae["pts"]["season"] = 1.0  # a tie is not a pass
    mae["blk"]["last10"] = 0.9
    assert enabled_markets(mae) == ["reb", "ast", "fg3m", "stl", "ast_reb"]


def test_walk_forward_props_is_out_of_sample(rows):
    out = walk_forward_props(rows, [2017], RIDGE, 300.0)
    assert set(out.season) == {2017}
    assert len(out) > 0
    cols = {"season", "game_id", "player_id"}
    cols |= {f"{p}_{m}" for m in MARKETS for p in ("actual", "pred", "l10", "season")}
    assert cols <= set(out.columns)
    assert (out["actual_pra"] == out["actual_pts"] + out["actual_reb"] + out["actual_ast"]).all()
    assert np.allclose(out["pred_pts_reb"], out["pred_pts"] + out["pred_reb"])

    # scope: min > 0 and at least 3 earlier appearances that season
    test = rows[rows.season == 2017].copy()
    test["_n"] = test.groupby("player_id").cumcount()
    test = test[(test["min"] > 0) & (test["_n"] >= 3)]
    assert len(out) == len(test)

    # the 2017 model never saw 2017: a refit on rows before 2017 gives identical predictions
    h = with_h2h(rows, 300.0)
    model = fit_prop_model(h[h.season < 2017], RIDGE, 300.0, "x")
    pred = model.predict(h.loc[test.index])
    key = ["game_id", "player_id"]
    merged = out.merge(
        pd.concat([test[key], pred], axis=1).rename(columns={"mean_reb": "want"}), on=key
    )
    assert np.allclose(merged["pred_reb"], merged["want"])

    # baselines
    t = test.set_index(key)
    o = out.set_index(key).loc[t.index]
    assert np.allclose(o["season_ast"], t["avg_season_ast"])
    ratio = np.where(
        t["min_l10"] > 0, pred["min_pred"].to_numpy() / t["min_l10"].replace(0, 1), 1.0
    )
    assert np.allclose(o["l10_ast"], t["avg_l10_ast"] * ratio)


def test_mae_table(rows):
    preds = pd.DataFrame(
        {f"{p}_{m}": [1.0, 3.0] for m in MARKETS for p in ("pred", "l10", "season")}
        | {f"actual_{m}": [2.0, 2.0] for m in MARKETS}
    )
    preds["season_pts"] = [2.0, 4.0]
    mae = mae_table(preds)
    assert set(mae) == set(MARKETS)
    assert mae["pts"] == {"model": 1.0, "last10": 1.0, "season": 1.0, "n": 2}
    assert mae["reb"]["season"] == 1.0


def test_choose_rate_kinds_and_h2h(rows):
    kinds, by_kind = choose_rate_kinds(rows, [2017])
    assert set(kinds) == set(BASE_STATS) and set(kinds.values()) <= {"ridge", "gbm"}
    assert set(by_kind) == {"ridge", "gbm"}
    for s in BASE_STATS:
        assert by_kind[kinds[s]][s] <= by_kind["gbm" if kinds[s] == "ridge" else "ridge"][s]

    shrink, table = choose_h2h(rows, [2017], RIDGE)
    assert [t["shrink"] for t in table] == [None, 100.0, 300.0, 1000.0]
    assert all(set(t["mae"]) == set(BASE_STATS) for t in table)
    assert shrink in {t["shrink"] for t in table}


def test_calibration_bins_shape(rows):
    bins = calibration(rows, [2017], RIDGE, 300.0, seed=0)
    assert bins
    assert all(0 <= b["bin_lo"] < b["bin_hi"] <= 1 and b["n"] > 0 for b in bins)
    assert all(b["bin_lo"] <= b["predicted"] <= b["bin_hi"] for b in bins)
    assert all(0 <= b["observed"] <= 1 for b in bins)
    assert calibration(rows, [2017], RIDGE, 300.0, seed=0) == bins


def test_calibration_bins_excludes_pushes():
    probs = pd.DataFrame({"p": [0.05, 0.07, 0.55, 1.0], "over": [1.0, np.nan, 0.0, 1.0]})
    bins = calibration_bins(probs)
    assert [(b["bin_lo"], b["n"], b["observed"]) for b in bins] == [
        (0.0, 1, 1.0),
        (0.5, 1, 0.0),
        (0.9, 1, 1.0),
    ]
    assert bins[0]["predicted"] == pytest.approx(0.05)


def test_calibration_skips_zero_lines(rows):
    probs = calibration_probs(rows, [2017], RIDGE, 300.0, seed=0)["normal"]
    assert len(probs) > 0
    assert (probs["line"] > 0).all()  # a synthetic line of 0 has no under: not a real market
    sample = rows[rows.season == 2017]
    assert (np.round(sample["avg_l10_blk"] * 2) / 2 == 0).any()  # the case does occur


def test_calibration_probs_has_combos_and_seasons(rows):
    probs = calibration_probs(rows, [2017], RIDGE, 300.0, seed=0)["normal"]
    assert set(probs["stat"]) == set(MARKETS)
    assert set(probs["season"]) == {2017}
    pra = probs[probs["stat"] == "pra"]
    assert (pra["line"] == pra["line"].round(1)).all() and (pra["line"] * 2 % 1 == 0).all()


def test_fit_calibrators_recovers_shrink():
    rng = np.random.default_rng(0)
    n = 40_000
    true = rng.uniform(0.05, 0.95, n)
    over = (rng.random(n) < true).astype(float)
    logit = np.log(true / (1 - true))
    claimed = 1 / (1 + np.exp(-2.0 * logit))  # overconfident model: logit doubled
    probs = pd.DataFrame({"stat": "pts", "p": claimed, "over": over})
    probs.loc[:9, "over"] = np.nan  # pushes are ignored
    cal = fit_calibrators(probs)
    assert set(cal) == set(MARKETS)
    assert cal["pts"]["a"] == pytest.approx(0.5, abs=0.05)
    assert cal["pts"]["b"] == pytest.approx(0.0, abs=0.05)
    # no rows of their own: base stats and combos fall back to the pooled base-stat fit
    assert cal["reb"] == cal["pra"] == pytest.approx(cal["pts"])


def test_fit_calibrators_identity_without_data():
    empty = pd.DataFrame({"stat": pd.Series(dtype=str), "p": [], "over": []})
    assert all(v == {"a": 1.0, "b": 0.0} for v in fit_calibrators(empty).values())
