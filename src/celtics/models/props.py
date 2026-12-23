"""Player-prop models: minutes x per-minute rate, with Monte Carlo draws.

A player-game is simulated as minutes (predicted minutes + a residual resampled from
the training residuals of similar predicted minutes) times a per-minute rate per stat,
times a gamma game factor shared by all his stats in a draw (so they correlate).
Counts are negative binomial; points are a rounded normal with sd = c * sqrt(mean)
(pts_dist "normal") or, with pts_dist "nb", negative binomial like the counts.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from celtics.config import PROPS_DRAWS, PROPS_GAME_FACTOR_SHAPE
from celtics.features.props import BASE_STATS, MARKETS, MIN_FEATURES, RATE_FEATURES

MIN_BUCKETS = ["<15", "15-25", "25-32", "32+"]
_BUCKET_EDGES = [15.0, 25.0, 32.0]
_RESID_FOLDS = 3  # out-of-fold minutes residuals (in-sample ones are too narrow)
_MAX_R = 1000.0  # NB r cap: effectively Poisson
_MIN_C = 0.3  # floor on the points sd coefficient
_CHUNK_CELLS = 4_000_000  # rows x draws simulated at once


def _gbm() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)


def _rate_pipeline(kind: str):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if kind == "gbm":
        return make_pipeline(_gbm())
    raise ValueError(f"unknown rate model kind: {kind}")


def _matrix(rows: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return rows[cols].to_numpy(dtype=float)


def _bucket(min_pred: np.ndarray) -> np.ndarray:
    return np.searchsorted(_BUCKET_EDGES, min_pred, side="right")


@dataclass
class PropModel:
    minutes: HistGradientBoostingRegressor
    min_resid: dict[str, np.ndarray]
    rates: dict[str, object]
    rate_kinds: dict[str, str]
    dispersion: dict[str, float]
    h2h_shrink: float | None
    trained_on: str
    pts_dist: Literal["normal", "nb"] = "normal"

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=rows.index)
        if len(rows) == 0:
            for c in ["min_pred"] + [f"{p}_{s}" for s in BASE_STATS for p in ("rate_pred", "mean")]:
                out[c] = pd.Series(dtype=float)
            return out
        min_pred = np.clip(self.minutes.predict(_matrix(rows, MIN_FEATURES)), 0.0, 48.0)
        out["min_pred"] = min_pred
        for stat in BASE_STATS:
            rate = np.maximum(self.rates[stat].predict(_matrix(rows, RATE_FEATURES[stat])), 0.0)
            out[f"rate_pred_{stat}"] = rate
            out[f"mean_{stat}"] = min_pred * rate
        return out


def _fit_dispersion(stat: str, y: np.ndarray, mean: np.ndarray, nb: bool = False) -> float:
    """Method of moments on training residuals, given actual minutes.

    With g ~ Gamma(k, 1/k) and mean m: for NB, Var = m + m^2 (1 + 1/k)/r + m^2/k;
    for points, Var = c^2 m + m^2/k. Solve the summed moment equation for r or c.
    """
    k = PROPS_GAME_FACTOR_SHAPE
    sq = (y - mean) ** 2
    if stat == "pts" and not nb:
        c2 = (sq - mean**2 / k).sum() / max(mean.sum(), 1e-9)
        return float(np.sqrt(max(c2, _MIN_C**2)))
    m2 = max((mean**2).sum(), 1e-9)
    inv_r = ((sq - mean).sum() / m2 - 1.0 / k) / (1.0 + 1.0 / k)
    return float(_MAX_R if inv_r <= 1.0 / _MAX_R else 1.0 / inv_r)


def fit_prop_model(
    rows: pd.DataFrame, rate_kinds: dict[str, str], h2h_shrink: float | None, trained_on: str
) -> PropModel:
    train = rows[rows["min"] > 0]
    minutes_y = train["min"].to_numpy(dtype=float)
    X_min = _matrix(train, MIN_FEATURES)
    minutes = _gbm().fit(X_min, minutes_y)

    oof = np.clip(cross_val_predict(_gbm(), X_min, minutes_y, cv=_RESID_FOLDS), 0.0, 48.0)
    resid = minutes_y - oof
    buckets = _bucket(oof)
    min_resid = {}
    for i, name in enumerate(MIN_BUCKETS):
        r = resid[buckets == i]
        min_resid[name] = r if len(r) else resid  # empty bucket: all residuals

    rates: dict[str, object] = {}
    dispersion: dict[str, float] = {}
    for stat in BASE_STATS:
        y = train[stat].to_numpy(dtype=float)
        X = _matrix(train, RATE_FEATURES[stat])
        pipe = _rate_pipeline(rate_kinds[stat])
        last = pipe.steps[-1][0]
        pipe.fit(X, y / minutes_y, **{f"{last}__sample_weight": minutes_y})
        rates[stat] = pipe
        mean = minutes_y * np.maximum(pipe.predict(X), 0.0)
        dispersion[stat] = _fit_dispersion(stat, y, mean)
        if stat == "pts":
            dispersion["pts_r"] = _fit_dispersion(stat, y, mean, nb=True)

    return PropModel(
        minutes=minutes,
        min_resid=min_resid,
        rates=rates,
        rate_kinds=dict(rate_kinds),
        dispersion=dispersion,
        h2h_shrink=h2h_shrink,
        trained_on=trained_on,
    )


def _simulate_chunk(model, pred, rng, n_draws, out, lo):
    n = len(pred)
    min_pred = pred["min_pred"].to_numpy()
    buckets = _bucket(min_pred)
    resid = np.empty((n, n_draws))
    for i, name in enumerate(MIN_BUCKETS):
        sel = np.flatnonzero(buckets == i)
        if len(sel):
            pool = model.min_resid[name]
            resid[sel] = pool[rng.integers(0, len(pool), size=(len(sel), n_draws))]
    minutes = np.clip(min_pred[:, None] + resid, 0.0, 48.0)
    k = PROPS_GAME_FACTOR_SHAPE
    scale = minutes * rng.gamma(k, 1.0 / k, size=(n, n_draws))
    out["min"][lo : lo + n] = minutes
    pts_nb = getattr(model, "pts_dist", "normal") == "nb"  # models saved before pts_dist
    for stat in BASE_STATS:
        mean = scale * pred[f"rate_pred_{stat}"].to_numpy()[:, None]
        if stat == "pts" and pts_nb:
            r = model.dispersion["pts_r"]
            draws = rng.negative_binomial(r, r / (r + mean))
        elif stat == "pts":
            disp = model.dispersion[stat]
            draws = np.rint(np.maximum(0.0, rng.normal(mean, disp * np.sqrt(mean))))
        else:
            disp = model.dispersion[stat]
            draws = rng.negative_binomial(disp, disp / (disp + mean))
        out[stat][lo : lo + n] = draws


def simulate_props(
    model: PropModel, rows: pd.DataFrame, n_draws: int = PROPS_DRAWS, seed: int = 0
) -> dict[str, np.ndarray]:
    """Draws per row: "min" (float32), each base stat and each MARKETS key (int16)."""
    rng = np.random.default_rng(seed)
    pred = model.predict(rows)
    n = len(rows)
    out = {"min": np.empty((n, n_draws), dtype=np.float32)}
    for stat in BASE_STATS:
        out[stat] = np.empty((n, n_draws), dtype=np.int16)
    chunk = max(1, _CHUNK_CELLS // max(n_draws, 1))
    for lo in range(0, n, chunk):
        _simulate_chunk(model, pred.iloc[lo : lo + chunk], rng, n_draws, out, lo)
    for key, stats in MARKETS.items():
        if key not in out:
            out[key] = sum(out[s] for s in stats).astype(np.int16)
    return out


def p_over(draws: np.ndarray, line: float) -> np.ndarray:
    """P(over) per row with pushes (draws exactly on the line) excluded; 0.5 if all push."""
    over = (draws > line).sum(axis=1)
    under = (draws < line).sum(axis=1)
    total = over + under
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, over / np.maximum(total, 1), 0.5)


_CAL_EPS = 1e-4


def calibrate(p: np.ndarray, a: float, b: float) -> np.ndarray:
    """Calibrated P(over) = sigmoid(a * logit(p) + b), p clipped to [1e-4, 1 - 1e-4].

    p is the no-push conditional p_over; P(under) is 1 minus the result. (a, b) come from
    the props backtest; (1, 0) is the identity."""
    q = np.clip(np.asarray(p, dtype=float), _CAL_EPS, 1.0 - _CAL_EPS)
    return 1.0 / (1.0 + np.exp(-(a * np.log(q / (1.0 - q)) + b)))


def draw_summary(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p10, p90 = np.percentile(draws, [10, 90], axis=1)
    return draws.mean(axis=1), p10, p90


def save_prop_model(model: PropModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_prop_model(path: Path) -> PropModel:
    return joblib.load(path)
