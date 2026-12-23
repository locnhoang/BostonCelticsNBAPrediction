import dataclasses

import numpy as np
import pytest

from celtics.features.props import BASE_STATS, MARKETS, prop_rows, with_h2h
from celtics.models.props import (
    calibrate,
    draw_summary,
    fit_prop_model,
    load_prop_model,
    p_over,
    save_prop_model,
    simulate_props,
)


@pytest.fixture(scope="module")
def fitted(prop_league):
    rows = with_h2h(prop_rows(*prop_league), 300.0)
    train = rows[rows.season == 2016]
    model = fit_prop_model(train, {s: "ridge" for s in BASE_STATS}, 300.0, "2017-01-01")
    return model, rows[rows.season == 2017].head(50)


def test_draws_reproducible_with_seed(fitted):
    model, rows = fitted
    a, b = simulate_props(model, rows, 500, seed=7), simulate_props(model, rows, 500, seed=7)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["pts"], simulate_props(model, rows, 500, seed=8)["pts"])


def test_draw_keys_and_shapes(fitted):
    model, rows = fitted
    d = simulate_props(model, rows, 200, seed=0)
    assert set(d) == {"min", *BASE_STATS, *MARKETS}
    assert all(v.shape == (len(rows), 200) for v in d.values())
    assert all((v >= 0).all() for v in d.values())
    assert (d["min"] <= 48).all()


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


def test_predict_columns(fitted):
    model, rows = fitted
    pred = model.predict(rows)
    assert pred.index.equals(rows.index)
    assert pred["min_pred"].between(0, 48).all()
    for s in BASE_STATS:
        assert (pred[f"rate_pred_{s}"] >= 0).all()
        assert np.allclose(pred[f"mean_{s}"], pred["min_pred"] * pred[f"rate_pred_{s}"])


def test_fit_with_gbm_and_dispersion(fitted):
    model, rows = fitted
    assert set(model.min_resid) == {"<15", "15-25", "25-32", "32+"}
    assert all(len(r) > 0 for r in model.min_resid.values())
    assert all(model.dispersion[s] > 0 for s in BASE_STATS)
    assert model.rate_kinds == {s: "ridge" for s in BASE_STATS}
    gbm = fit_prop_model(rows, {s: "gbm" for s in BASE_STATS}, None, "x")
    assert np.isfinite(gbm.predict(rows).to_numpy()).all()


def test_draw_summary():
    mean, p10, p90 = draw_summary(np.arange(1, 101, dtype=float)[None, :])
    assert mean[0] == pytest.approx(50.5)
    assert p10[0] < p90[0]


def test_save_load_roundtrip(fitted, tmp_path):
    model, rows = fitted
    path = tmp_path / "props.joblib"
    save_prop_model(model, path)
    again = load_prop_model(path)
    assert again.trained_on == "2017-01-01"
    assert again.predict(rows).equals(model.predict(rows))


def test_pts_nb_draws_match_mean_and_are_right_skewed(fitted):
    model, rows = fitted
    assert model.pts_dist == "normal"
    assert model.dispersion["pts_r"] > 0
    nb = dataclasses.replace(model, pts_dist="nb")
    pred = nb.predict(rows)
    d = simulate_props(nb, rows, 4000, seed=4)
    assert np.allclose(d["pts"].mean(1), pred["mean_pts"], rtol=0.1, atol=0.5)
    # a high-variance row: small r makes the negative binomial clearly right-skewed
    wide = dataclasses.replace(nb, dispersion={**nb.dispersion, "pts_r": 2.0})
    row = rows.loc[[pred["mean_pts"].idxmax()]]
    pts = simulate_props(wide, row, 20_000, seed=5)["pts"][0]
    assert pts.mean() > np.median(pts) + 0.5
    # "normal" is unchanged by the new field
    assert np.array_equal(
        simulate_props(model, rows, 300, seed=6)["pts"],
        simulate_props(dataclasses.replace(model, pts_dist="normal"), rows, 300, seed=6)["pts"],
    )


def test_calibrate_identity_is_noop():
    p = np.array([0.0, 0.2, 0.5, 0.73, 1.0])
    out = calibrate(p, 1.0, 0.0)
    assert np.allclose(out, np.clip(p, 1e-4, 1 - 1e-4))


def test_calibrate_shrinks_toward_half_symmetrically():
    p = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    out = calibrate(p, 0.5, 0.0)
    assert np.allclose(out, 1 - calibrate(1 - p, 0.5, 0.0))  # under = 1 - over either way
    assert out[2] == pytest.approx(0.5)
    assert (np.abs(out - 0.5) < np.abs(p - 0.5) + 1e-12).all()
    assert out[3] > 0.5 and out[4] > out[3]  # monotone, same side of 0.5
    assert calibrate(np.array([0.5]), 1.0, 0.4)[0] > 0.5  # b shifts toward over
