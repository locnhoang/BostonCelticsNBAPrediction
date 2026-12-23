"""Prop pricing, candidate filters, pick selection with locking, grading and the props.json builder."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from celtics import config
from celtics.config import (
    PROPS_MAX_PER_GAME,
    PROPS_MAX_PER_PLAYER,
    PROPS_MAX_PICKS,
    PROPS_MIN_EDGE,
    PROPS_MIN_MINUTES,
    PROPS_VOID_AFTER_DAYS,
)
from celtics.features.props import MARKETS

PICK_FIELDS = [
    "key", "date", "game_id", "player_id", "player_name", "team", "opp", "home", "market", "side",
    "line", "odds", "p_model", "p_implied", "edge", "ev", "proj", "why", "shown_at",
    "result", "actual", "units",
]  # fmt: skip


# ---------------------------------------------------------------------------
# pricing
# ---------------------------------------------------------------------------


def implied(odds: int) -> float:
    return 100.0 / (odds + 100.0) if odds > 0 else -odds / (-odds + 100.0)


def payout(odds: int) -> float:
    return odds / 100.0 if odds > 0 else 100.0 / -odds


def no_vig(over_odds: int, under_odds: int) -> tuple[float, float]:
    qo, qu = implied(over_odds), implied(under_odds)
    return qo / (qo + qu), qu / (qo + qu)


def price(p_model_over: float, over_odds: int, under_odds: int) -> dict:
    """The better side of a two-way line: model probability, no-vig implied probability, edge, EV."""
    po, pu = no_vig(over_odds, under_odds)
    edge_over = p_model_over - po
    edge_under = (1.0 - p_model_over) - pu
    if edge_over >= edge_under:
        side, p_model, p_implied, odds = "over", p_model_over, po, over_odds
    else:
        side, p_model, p_implied, odds = "under", 1.0 - p_model_over, pu, under_odds
    return {
        "side": side,
        "p_model": p_model,
        "p_implied": p_implied,
        "edge": p_model - p_implied,
        "ev": p_model * payout(odds) - (1.0 - p_model),
        "odds": int(odds),
    }


def pick_key(date: str, game_id: str, player_id: int, market: str) -> str:
    return f"{date}:{game_id}:{int(player_id)}:{market}"


# ---------------------------------------------------------------------------
# candidates and selection
# ---------------------------------------------------------------------------

_PRICED = ["side", "p_model", "p_implied", "edge", "ev", "odds"]


def candidates(table: pd.DataFrame, enabled: list[str]) -> pd.DataFrame:
    """Rows that may become picks: enabled market, both sides priced, matched player, enough
    projected minutes, not Day-To-Day, game still `pre`; priced with `price`."""
    t = table
    keep = (
        t["market"].isin(enabled)
        & t["over_odds"].notna()
        & t["under_odds"].notna()
        & t["player_id"].notna()
        & t["p_over"].notna()
        & (t["min_pred"] >= PROPS_MIN_MINUTES)
        & ~t["dtd"].astype(bool)
        & (t["state"] == "pre")
    )
    t = t[keep].copy()
    if t.empty:
        return t.assign(**{c: pd.Series(dtype=object) for c in _PRICED}).reset_index(drop=True)
    priced = pd.DataFrame(
        [
            price(float(p), int(o), int(u))
            for p, o, u in zip(t["p_over"], t["over_odds"], t["under_odds"], strict=True)
        ],
        index=t.index,
    )
    t["player_id"] = t["player_id"].astype(int)
    return pd.concat([t, priced], axis=1).reset_index(drop=True)


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


def select_picks(cands: pd.DataFrame, locked: list[dict], shown_at: str) -> list[dict]:
    """New picks for tonight: best edges first, within the per-night caps, which the locked picks
    of the same date already use. Never pads."""
    if cands.empty:
        return []
    c = cands.copy()
    if "state" in c:
        c = c[c["state"] == "pre"]
    c["key"] = [
        pick_key(d, g, p, m)
        for d, g, p, m in zip(c["date"], c["game_id"], c["player_id"], c["market"], strict=True)
    ]
    c = c[c["edge"] >= PROPS_MIN_EDGE - 1e-12]
    c = c.sort_values(["edge", "key"], ascending=[False, True], kind="stable")

    taken = {p["key"] for p in locked}
    total: dict[str, int] = {}
    per_game: dict[tuple, int] = {}
    per_player: dict[tuple, int] = {}
    for p in locked:
        total[p["date"]] = total.get(p["date"], 0) + 1
        g, pl = (p["date"], p["game_id"]), (p["date"], int(p["player_id"]))
        per_game[g] = per_game.get(g, 0) + 1
        per_player[pl] = per_player.get(pl, 0) + 1

    new: list[dict] = []
    for row in c.to_dict("records"):
        d, g, pl = row["date"], (row["date"], row["game_id"]), (row["date"], int(row["player_id"]))
        if row["key"] in taken:
            continue
        if (
            total.get(d, 0) >= PROPS_MAX_PICKS
            or per_game.get(g, 0) >= PROPS_MAX_PER_GAME
            or per_player.get(pl, 0) >= PROPS_MAX_PER_PLAYER
        ):
            continue
        total[d] = total.get(d, 0) + 1
        per_game[g] = per_game.get(g, 0) + 1
        per_player[pl] = per_player.get(pl, 0) + 1
        pick = {k: _py(row.get(k)) for k in PICK_FIELDS if k in row}
        pick["player_id"] = int(pick["player_id"])
        pick["odds"] = int(pick["odds"])
        pick["why"] = [
            str(w) for w in (row.get("why") if isinstance(row.get("why"), (list, tuple)) else [])
        ]
        pick.update(shown_at=shown_at, result=None, actual=None, units=None)
        new.append(pick)
    return new


# ---------------------------------------------------------------------------
# grading and record
# ---------------------------------------------------------------------------


def _actual(row: pd.Series, market: str) -> float:
    total = 0.0
    for stat in MARKETS[market]:
        total += float(row["oreb"] + row["dreb"]) if stat == "reb" else float(row[stat])
    return total


def _grade_one(
    pick: dict, games: pd.DataFrame, players: pd.DataFrame, today: date, allow_void: bool = True
) -> dict:
    if pick.get("result") is not None:
        return pick
    g = games[games["game_id"] == pick["game_id"]]
    final = bool(len(g)) and bool(g["home_pts"].notna().iloc[0])
    if not final:
        stale = today - date.fromisoformat(pick["date"]) >= timedelta(days=PROPS_VOID_AFTER_DAYS)
        if allow_void and stale:
            return {**pick, "result": "void", "actual": None, "units": 0.0}
        return pick
    box = players[players["game_id"] == pick["game_id"]]
    if box.empty:
        return pick  # box score not loaded yet
    mine = box[box["player_id"] == pick["player_id"]]
    if mine.empty or not float(mine["min"].iloc[0]) > 0:
        return {**pick, "result": "void", "actual": None, "units": 0.0}
    actual = _actual(mine.iloc[0], pick["market"])
    line = float(pick["line"])
    if actual == line:
        result, units = "push", 0.0
    elif (actual > line) == (pick["side"] == "over"):
        result, units = "win", payout(int(pick["odds"]))
    else:
        result, units = "loss", -1.0
    return {**pick, "result": result, "actual": actual, "units": units}


def grade_picks(
    log: list[dict], games: pd.DataFrame, players: pd.DataFrame, today: date, allow_void: bool = True
) -> list[dict]:
    """allow_void=False for runs on cached games (the 5 PM props run): an unfinished game there may
    just be missing from a stale cache, and a void is never regraded."""
    return [_grade_one(p, games, players, today, allow_void) for p in log]


def _tally(picks: list[dict]) -> dict:
    count = lambda r: sum(1 for p in picks if p.get("result") == r)  # noqa: E731
    return {
        "wins": count("win"),
        "losses": count("loss"),
        "pushes": count("push"),
        "voids": count("void"),
        "units": float(sum(p.get("units") or 0.0 for p in picks if p.get("result"))),
    }


def props_record(log: list[dict], since: str) -> dict:
    return {"since": since, **_tally([p for p in log if p["date"] >= since])}


def yesterday_block(log: list[dict], today: date) -> dict:
    day = (today - timedelta(days=1)).isoformat()
    picks = [p for p in log if p["date"] == day]
    t = _tally(picks)
    return {
        "date": day,
        "picks": picks,
        "wins": t["wins"],
        "losses": t["losses"],
        "pushes": t["pushes"],
        "units": t["units"],
    }


# ---------------------------------------------------------------------------
# why lines
# ---------------------------------------------------------------------------


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _blend(row: pd.Series, prefix: str, stats: tuple[str, ...], default: float) -> float:
    """Market-level value of a per-stat column, weighted by each stat's predicted per-minute rate."""
    vals = np.array([float(row.get(f"{prefix}_{s}", default)) for s in stats])
    w = np.array([float(row.get(f"rate_pred_{s}", 0.0)) for s in stats])
    vals = np.where(np.isnan(vals), default, vals)
    return float(np.average(vals, weights=w)) if w.sum() > 0 else float(vals.mean())


def why_lines(row: pd.Series, side: str, league: pd.DataFrame) -> list[str]:
    """The 2 or 3 biggest factors behind a prop that agree with the side picked."""
    sign = 1.0 if side == "over" else -1.0
    stats = MARKETS[row.get("market", "pts")]
    proj = float(row["proj"])
    opp = row["opp"]
    rate = sum(float(row.get(f"rate_pred_{s}", 0.0)) for s in stats)
    found: list[tuple[float, str]] = []  # (effect, text)

    d_min = float(row["min_pred"]) - float(row["min_l10"])
    if abs(d_min) >= 2:
        out = row.get("top_out_name")
        extra = (
            f"{out} out" if isinstance(out, str) and out else f"usual {float(row['min_l10']):.0f}"
        )
        found.append((d_min * rate, f"minutes {float(row['min_pred']):.0f} ({extra})"))

    ratio = _blend(row, "opp_allow", stats, 1.0)
    if abs(ratio - 1) >= 0.05:
        role = row.get("role", "wing")
        L = league
        if {"opp", "role"} <= set(L.columns):
            same = L[L["role"] == role]
            vals = pd.Series(
                [_blend(r, "opp_allow", stats, 1.0) for _, r in same.iterrows()], index=same.index
            )
            by_opp = vals.groupby(same["opp"]).mean()
            by_opp[opp] = ratio
            rank = int((by_opp > ratio).sum()) + 1 if ratio > 1 else int((by_opp < ratio).sum()) + 1
        else:
            rank = 1
        word = "most" if ratio > 1 else "fewest"
        found.append(((ratio - 1) * proj, f"{opp} allows {_ordinal(rank)}-{word} to {role}s"))

    if "exp_poss" in league and len(league) and not pd.isna(row.get("exp_poss")):
        avg = float(league["exp_poss"].mean())
        d_poss = float(row["exp_poss"]) - avg
        if abs(d_poss) >= 2 and avg > 0:
            found.append((d_poss / avg * proj, f"pace {d_poss:+.0f}"))

    h2h = _blend(row, "h2h", stats, 0.0)
    if abs(h2h) >= 0.10:
        found.append((h2h * proj, f"{h2h:+.0%} vs {opp} in recent seasons"))

    if float(row.get("b2b", 0) or 0) > 0.5:
        found.append((-0.05 * proj, "back-to-back"))

    agree = sorted((f for f in found if f[0] * sign > 0), key=lambda f: -abs(f[0]))
    return [text for _, text in agree[:3]]


# ---------------------------------------------------------------------------
# props.json
# ---------------------------------------------------------------------------


def props_file(
    generated_at: str,
    today: date,
    lines_as_of: str | None,
    available: bool,
    enabled: list[str],
    picks_today: list[dict],
    projections: list[dict],
    log: list[dict],
    since: str | None = None,
) -> dict:
    """The PropsFile dict. `log` is the graded log (it should already contain `picks_today`)."""
    if since is None:
        since = getattr(config, "PROPS_TRACK_FROM", None) or min(
            (p["date"] for p in log), default=today.isoformat()
        )
    return {
        "generated_at": generated_at,
        "date": today.isoformat(),
        "lines_as_of": lines_as_of,
        "available": available,
        "enabled_markets": list(enabled),
        "picks": picks_today,
        "projections": projections,
        "record": props_record(log, since),
        "yesterday": yesterday_block(log, today),
    }
