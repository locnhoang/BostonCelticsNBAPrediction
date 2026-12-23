"""Walk-forward backtest of the player-prop projections, the market ship gate and calibration.

Test season s trains on PROPS_FIRST_SEASON..s-1. Rows are scored only if the player played
(min > 0) and had at least 3 earlier appearances that season, so the baselines exist.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from celtics.config import (
    PROPS_CALIBRATION_SAMPLE,
    PROPS_DEFAULT_H2H_SHRINK,
    PROPS_DRAWS,
    PROPS_FIRST_SEASON,
    PROPS_H2H_SHRINK_GRID,
)
from celtics.features.props import BASE_STATS, MARKETS, with_h2h
from celtics.models.props import calibrate, fit_prop_model, simulate_props

MIN_EARLIER_GAMES = 3
CALIBRATION_MIN_N = 200  # bins this large count when choosing the points distribution
PTS_DISTS = ("normal", "nb")
_KEY = ["season", "game_id", "player_id"]


def _test_mask(rows: pd.DataFrame, season: int) -> np.ndarray:
    earlier = rows.groupby(["season", "player_id"]).cumcount().to_numpy()
    return ((rows["season"] == season) & (rows["min"] > 0)).to_numpy() & (
        earlier >= MIN_EARLIER_GAMES
    )


def _fit(h2h_rows: pd.DataFrame, season: int, rate_kinds, h2h_shrink):
    train = h2h_rows[(h2h_rows["season"] >= PROPS_FIRST_SEASON) & (h2h_rows["season"] < season)]
    if train.empty:
        return None
    return fit_prop_model(train, rate_kinds, h2h_shrink, f"walk-forward {season}")


def walk_forward_props(
    rows: pd.DataFrame,
    test_seasons: list[int],
    rate_kinds: dict[str, str],
    h2h_shrink: float | None,
) -> pd.DataFrame:
    """Out-of-sample projections and the two baselines per test player-game and market."""
    rows = rows.sort_values(["date", "game_id", "team", "player_id"], kind="stable")
    h = with_h2h(rows, h2h_shrink)
    parts = []
    for season in test_seasons:
        model = _fit(h, season, rate_kinds, h2h_shrink)
        test = h[_test_mask(h, season)]
        if model is None or test.empty:
            continue
        pred = model.predict(test)
        min_l10 = test["min_l10"].to_numpy(dtype=float)
        ratio = np.divide(
            pred["min_pred"].to_numpy(), min_l10, out=np.ones(len(test)), where=min_l10 > 0
        )
        out = test[_KEY].copy()
        for stat in BASE_STATS:
            out[f"actual_{stat}"] = test[stat].to_numpy(dtype=float)
            out[f"pred_{stat}"] = pred[f"mean_{stat}"].to_numpy()
            out[f"l10_{stat}"] = test[f"avg_l10_{stat}"].to_numpy(dtype=float) * ratio
            out[f"season_{stat}"] = test[f"avg_season_{stat}"].to_numpy(dtype=float)
        parts.append(out)
    cols = list(_KEY)
    if not parts:
        prefixed = [f"{p}_{m}" for m in MARKETS for p in ("actual", "pred", "l10", "season")]
        return pd.DataFrame(columns=cols + prefixed)
    out = pd.concat(parts, ignore_index=True)
    for key, stats in MARKETS.items():
        if len(stats) > 1:
            for p in ("actual", "pred", "l10", "season"):
                out[f"{p}_{key}"] = sum(out[f"{p}_{s}"] for s in stats)
    return out


def mae_table(preds: pd.DataFrame) -> dict[str, dict]:
    table = {}
    for m in MARKETS:
        actual = preds[f"actual_{m}"].to_numpy(dtype=float)

        def mae(col: str, actual=actual) -> float:
            return (
                float(np.mean(np.abs(preds[col].to_numpy(dtype=float) - actual)))
                if len(actual)
                else float("nan")
            )

        table[m] = {
            "model": mae(f"pred_{m}"),
            "last10": mae(f"l10_{m}"),
            "season": mae(f"season_{m}"),
            "n": len(actual),
        }
    return table


def enabled_markets(mae: dict[str, dict]) -> list[str]:
    """Base stats whose model MAE beats both baselines, plus combos made only of those."""
    passed = {
        s
        for s in BASE_STATS
        if mae[s]["model"] < mae[s]["last10"] and mae[s]["model"] < mae[s]["season"]
    }
    return [m for m, stats in MARKETS.items() if all(s in passed for s in stats)]


def choose_rate_kinds(rows: pd.DataFrame, test_seasons: list[int]) -> tuple[dict[str, str], dict]:
    """Per stat, the lower-MAE rate model (ties go to ridge), and {kind: {stat: MAE}}."""
    by_kind = {}
    for kind in ("ridge", "gbm"):
        mae = mae_table(
            walk_forward_props(
                rows, test_seasons, {s: kind for s in BASE_STATS}, PROPS_DEFAULT_H2H_SHRINK
            )
        )
        by_kind[kind] = {s: mae[s]["model"] for s in BASE_STATS}
    kinds = {s: "ridge" if by_kind["ridge"][s] <= by_kind["gbm"][s] else "gbm" for s in BASE_STATS}
    return kinds, by_kind


def _ratio(model: float, baseline: float) -> float:
    if baseline > 0:
        return model / baseline
    return 1.0 if model == 0 else float("inf")


def h2h_search(
    rows: pd.DataFrame, test_seasons: list[int], rate_kinds: dict[str, str]
) -> tuple[float | None, list[dict], dict]:
    """choose_h2h, plus the walk-forward projections of every variant keyed by shrink."""
    variants: list[float | None] = [None, *PROPS_H2H_SHRINK_GRID]
    table, preds, scores = [], {}, {}
    for k in variants:
        p = walk_forward_props(rows, test_seasons, rate_kinds, k)
        mae = mae_table(p)
        preds[k] = p
        scores[k] = round(
            float(np.mean([_ratio(mae[s]["model"], mae[s]["season"]) for s in BASE_STATS])), 12
        )
        table.append({"shrink": k, "mae": {s: mae[s]["model"] for s in BASE_STATS}})
    # lowest score; ties go to the larger shrink (None = no h2h = the largest)
    best = min(variants, key=lambda k: (scores[k], -(np.inf if k is None else k)))
    return best, table, preds


def choose_h2h(
    rows: pd.DataFrame, test_seasons: list[int], rate_kinds: dict[str, str]
) -> tuple[float | None, list[dict]]:
    best, table, _ = h2h_search(rows, test_seasons, rate_kinds)
    return best, table


def calibration_probs(
    rows: pd.DataFrame,
    test_seasons: list[int],
    rate_kinds: dict[str, str],
    h2h_shrink: float | None,
    seed: int = 0,
    pts_dists: tuple[str, ...] = ("normal",),
) -> dict[str, pd.DataFrame]:
    """pts_dist -> one row per (sampled test row, market): season, stat (the market key),
    line (the synthetic line round(avg_l10*2)/2, with a combo's avg_l10 the sum of its stats';
    rows where it is 0 are dropped), p (model P(over), pushes excluded) and over
    (1 over, 0 under, NaN push).

    One model is fit per test season and simulated once per points distribution."""
    rows = rows.sort_values(["date", "game_id", "team", "player_id"], kind="stable")
    h = with_h2h(rows, h2h_shrink)
    scope = np.zeros(len(h), dtype=bool)
    for season in test_seasons:
        scope |= _test_mask(h, season)
    idx = np.flatnonzero(scope)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(idx, size=min(PROPS_CALIBRATION_SAMPLE, len(idx)), replace=False))
    sample = h.iloc[idx]
    parts: dict[str, list[pd.DataFrame]] = {d: [] for d in pts_dists}
    for season in test_seasons:
        test = sample[sample["season"] == season]
        model = _fit(h, season, rate_kinds, h2h_shrink)
        if model is None or test.empty:
            continue
        for dist in pts_dists:
            model.pts_dist = dist
            draws = simulate_props(model, test, PROPS_DRAWS, seed=seed)
            for market, stats in MARKETS.items():
                l10 = sum(test[f"avg_l10_{s}"].to_numpy(dtype=float) for s in stats)
                line = np.round(l10 * 2) / 2
                actual = sum(test[s].to_numpy(dtype=float) for s in stats)
                p = _p_over_rows(draws[market], line)
                over = np.where(actual > line, 1.0, np.where(actual < line, 0.0, np.nan))
                keep = line > 0  # a line of 0 has no under: books never post one
                frame = pd.DataFrame(
                    {"season": season, "stat": market, "line": line, "p": p, "over": over}
                )
                parts[dist].append(frame[keep])
            del draws
    empty = pd.DataFrame(
        {
            "season": pd.Series(dtype=int),
            "stat": pd.Series(dtype=str),
            "line": pd.Series(dtype=float),
            "p": pd.Series(dtype=float),
            "over": pd.Series(dtype=float),
        }
    )
    return {d: pd.concat(v, ignore_index=True) if v else empty for d, v in parts.items()}


def _p_over_rows(draws: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """p_over with one line per row."""
    over = (draws > lines[:, None]).sum(axis=1)
    under = (draws < lines[:, None]).sum(axis=1)
    total = over + under
    return np.where(total > 0, over / np.maximum(total, 1), 0.5)


def calibration_bins(probs: pd.DataFrame) -> list[dict]:
    """10-point bins of p; pushes (over NaN) excluded; empty bins dropped."""
    probs = probs[probs["over"].notna()]
    b = np.minimum((probs["p"].to_numpy() * 10).astype(int), 9)
    out = []
    for i in range(10):
        sel = probs[b == i]
        if len(sel) == 0:
            continue
        out.append(
            {
                "bin_lo": round(i / 10, 1),
                "bin_hi": round((i + 1) / 10, 1),
                "n": len(sel),
                "predicted": round(float(sel["p"].mean()), 4),
                "observed": round(float(sel["over"].mean()), 4),
            }
        )
    return out


def calibration(
    rows: pd.DataFrame,
    test_seasons: list[int],
    rate_kinds: dict[str, str],
    h2h_shrink: float | None,
    seed: int = 0,
    pts_dist: str = "normal",
) -> list[dict]:
    probs = calibration_probs(rows, test_seasons, rate_kinds, h2h_shrink, seed, (pts_dist,))
    return calibration_bins(base_rows(probs[pts_dist]))


def base_rows(probs: pd.DataFrame) -> pd.DataFrame:
    return probs[probs["stat"].isin(BASE_STATS)]


def calibration_error(bins: list[dict], min_n: int = CALIBRATION_MIN_N) -> float:
    """Mean |predicted - observed| over bins with n >= min_n (all bins if none is that large)."""
    big = [b for b in bins if b["n"] >= min_n] or bins
    return (
        float(np.mean([abs(b["predicted"] - b["observed"]) for b in big])) if big else float("inf")
    )


def choose_pts_dist(pts_bins: dict[str, list[dict]]) -> str:
    """The points distribution with the lower calibration error (ties go to "normal")."""
    return min(
        PTS_DISTS, key=lambda d: (calibration_error(pts_bins.get(d, [])), PTS_DISTS.index(d))
    )


IDENTITY = {"a": 1.0, "b": 0.0}
_MIN_CAL_ROWS = 100  # a market needs this many non-push rows (of both outcomes) for its own fit


def _fit_ab(probs: pd.DataFrame) -> dict[str, float] | None:
    probs = probs[probs["over"].notna()]
    y = probs["over"].to_numpy(dtype=int)
    if len(probs) < _MIN_CAL_ROWS or y.min() == y.max():
        return None
    q = np.clip(probs["p"].to_numpy(dtype=float), 1e-4, 1 - 1e-4)
    x = np.log(q / (1 - q))[:, None]
    lr = LogisticRegression(C=np.inf).fit(x, y)
    return {"a": round(float(lr.coef_[0, 0]), 4), "b": round(float(lr.intercept_[0]), 4)}


def fit_calibrators(probs: pd.DataFrame) -> dict[str, dict[str, float]]:
    """(a, b) per market: logistic regression of the synthetic-line outcome on logit(p_over).

    A market with too few rows of its own uses the fit pooled over all base-stat rows,
    and the identity if even that is impossible."""
    pooled = _fit_ab(base_rows(probs)) or dict(IDENTITY)
    return {m: _fit_ab(probs[probs["stat"] == m]) or dict(pooled) for m in MARKETS}


def apply_calibrators(
    probs: pd.DataFrame, calibrators: dict[str, dict[str, float]]
) -> pd.DataFrame:
    out = probs.copy()
    for m, ab in calibrators.items():
        sel = (out["stat"] == m).to_numpy()
        out.loc[sel, "p"] = calibrate(out.loc[sel, "p"].to_numpy(), ab["a"], ab["b"])
    return out
