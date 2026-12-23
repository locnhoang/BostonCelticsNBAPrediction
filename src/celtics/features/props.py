"""Player props: ESPN market mapping and point-in-time player-game features."""

from datetime import date

import numpy as np
import pandas as pd

from celtics.config import (
    FIRST_TRAIN_SEASON,
    MODEL_NAME,
    NET_DECAY,
    NET_PRIOR_WEIGHT,
    PROPS_FIRST_SEASON,
    PROPS_H2H_SEASONS,
    PROPS_RATE_PRIOR_MINUTES,
    PROPS_SEASON_RATE_PRIOR_MINUTES,
    PROPS_WOWY_MIN_GAMES,
    ROTATION_WINDOW,
    VALUE_DECAY,
)
from celtics.features.availability import current_player_values, player_states
from celtics.features.ratings import compute_rest
from celtics.injuries import p_out
from celtics.models.margin import make_model

BASE_STATS = ["pts", "reb", "ast", "fg3m", "stl", "blk"]

# market key -> the base stats it sums
MARKETS: dict[str, tuple[str, ...]] = {
    "pts": ("pts",),
    "reb": ("reb",),
    "ast": ("ast",),
    "fg3m": ("fg3m",),
    "stl": ("stl",),
    "blk": ("blk",),
    "pts_reb": ("pts", "reb"),
    "pts_ast": ("pts", "ast"),
    "ast_reb": ("ast", "reb"),
    "pra": ("pts", "reb", "ast"),
}

# ESPN prop-bet type.name -> market key (everything else is ignored)
ESPN_MARKETS: dict[str, str] = {
    "Total Points": "pts",
    "Total Rebounds": "reb",
    "Total Assists": "ast",
    "Total 3-Point Field Goals": "fg3m",
    "Total Steals": "stl",
    "Total Blocks": "blk",
    "Total Points and Rebounds": "pts_reb",
    "Total Points and Assists": "pts_ast",
    "Total Assists and Rebounds": "ast_reb",
    "Total Points, Rebounds, and Assists": "pra",
}


# ---------------------------------------------------------------------------
# Point-in-time player-game features
# ---------------------------------------------------------------------------
# Every feature of a row uses only games strictly before the row's game: per-player values are
# exclusive cumulative / decayed sums over his earlier appearances, team-level values are looked
# up "as of" the last date strictly before the game.

SHARE_STATS = ["min", "fga", "reb", "ast"]
OUT_SHARES = [f"out_{s}_share" for s in SHARE_STATS]
OPP_OUT_SHARES = ["opp_out_min_share", "opp_out_reb_share"]

MIN_FEATURES = [
    "min_l5", "min_l10", "min_ewm", "min_season", "starter", "games_since_return",
    "rest_days", "b2b", "team_margin", "abs_margin", *OUT_SHARES, "wowy_min",
    "opp_pace", "exp_poss", "home",
]  # fmt: skip

RATE_FEATURES: dict[str, list[str]] = {
    stat: [
        f"rate_{stat}",
        f"season_rate_{stat}",
        *OUT_SHARES,
        *(["wowy_pts"] if stat == "pts" else []),
        "opp_drtg",
        f"opp_allow_{stat}",
        *OPP_OUT_SHARES,
        "exp_poss",
        "exp_total",
        "abs_margin",
        f"h2h_{stat}",
        "home",
        "starter",
    ]  # fmt: skip
    for stat in BASE_STATS
}

ROLES = ("guard", "wing", "big")
GUARD_AST_RATE = 0.15
BIG_REB_RATE = 0.22
DEFAULT_POSS = 100.0  # team_form prior when there is no earlier season
DEFAULT_RTG = 110.0
L10 = 10
STREAK_CAP = 10
WOWY_CAP = 2.0  # with/without ratios above +200% are small-sample noise

META_COLUMNS = [
    "game_id", "season", "date", "team", "opp", "home", "player_id", "player_name",
    "role", "dtd", "top_out_name",
]  # fmt: skip
UPCOMING_COLUMNS = ["game_id", "team", "player_id", "player_name", "p_out"]

_FEAT_STATS = sorted({*BASE_STATS, "min", "fga"})


def team_form(games: pd.DataFrame) -> pd.DataFrame:
    """Decayed pre-game possessions, offensive and defensive rating per (game, team).

    Like the net rating: decay NET_DECAY per game, and each team starts a season from the
    previous season's league average weighted as NET_PRIOR_WEIGHT games.
    """
    ordered = games.sort_values(["date", "game_id"])
    season = None
    state: dict[str, list[float]] = {}  # team -> [poss num, ortg num, drtg num, den]
    totals = [0.0, 0.0, 0]  # season: possessions, points (both sides), games
    prior = (DEFAULT_POSS, DEFAULT_RTG)
    out = []
    for row in ordered.itertuples(index=False):
        if row.season != season:
            if totals[2] > 0:
                prior = (totals[0] / totals[2], 100.0 * totals[1] / (2 * totals[0]))
            totals = [0.0, 0.0, 0]
            state = {}
            season = row.season
        for team in (row.home_team, row.away_team):
            if team not in state:
                w = NET_PRIOR_WEIGHT
                state[team] = [w * prior[0], w * prior[1], w * prior[1], w]
            s = state[team]
            out.append((row.game_id, team, s[0] / s[3], s[1] / s[3], s[2] / s[3]))
        if np.isnan(row.home_pts) or not row.poss > 0:
            continue
        home_rtg = 100.0 * row.home_pts / row.poss
        away_rtg = 100.0 * row.away_pts / row.poss
        for team, ortg, drtg in (
            (row.home_team, home_rtg, away_rtg),
            (row.away_team, away_rtg, home_rtg),
        ):
            s = state[team]
            state[team] = [
                NET_DECAY * s[0] + row.poss,
                NET_DECAY * s[1] + ortg,
                NET_DECAY * s[2] + drtg,
                NET_DECAY * s[3] + 1.0,
            ]
        totals[0] += row.poss
        totals[1] += row.home_pts + row.away_pts
        totals[2] += 1
    return pd.DataFrame(out, columns=["game_id", "team", "poss_pre", "ortg_pre", "drtg_pre"])


def pregame_margins(feats: pd.DataFrame, model_name: str = MODEL_NAME) -> pd.Series:
    """game_id -> home predicted margin, out of sample: season s uses a model fit on
    FIRST_TRAIN_SEASON..s-1. NaN where there is no training data."""
    out = pd.Series(np.nan, index=feats["game_id"].to_numpy(), dtype=float)
    done = feats[feats["completed"]]
    for season in sorted(feats["season"].unique()):
        train = done[(done["season"] >= FIRST_TRAIN_SEASON) & (done["season"] < season)]
        if train.empty:
            continue
        model = make_model(model_name).fit(train, train["margin"])
        mask = (feats["season"] == season).to_numpy()
        out.iloc[mask] = model.predict_margin(feats[mask])
    return out


def with_h2h(rows: pd.DataFrame, shrink: float | None) -> pd.DataFrame:
    """Add h2h_{stat}: the shrunk rate vs this opponent relative to his overall rate, minus 1."""
    out = rows.copy()
    for stat in BASE_STATS:
        rate = out[f"rate_{stat}"].to_numpy(dtype=float)
        if shrink is None:
            out[f"h2h_{stat}"] = 0.0
            continue
        minutes = out["h2h_minutes"].to_numpy(dtype=float)
        h2h = out[f"h2h_rate_{stat}"].to_numpy(dtype=float)
        blended = (minutes * h2h + shrink * rate) / (minutes + shrink)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"h2h_{stat}"] = np.where(
                rate > 0, blended / np.where(rate > 0, rate, 1.0) - 1.0, 0.0
            )
    return out


def upcoming_players(
    games: pd.DataFrame,
    players: pd.DataFrame,
    game_ids: list[str],
    matched_injuries: pd.DataFrame,
    season: int,
    today: date,
    p_dtd: float,
) -> pd.DataFrame:
    """Both teams' recent players for each game (expected minutes > 0) with their p_out."""
    current = current_player_values(games, players, season)
    current = current[current["expected_minutes"] > 0]
    injured = {}
    if len(matched_injuries):
        for row in matched_injuries.itertuples():
            if pd.notna(row.player_id):
                injured[int(row.player_id)] = (row.status, row.return_date)
    meta = games.set_index("game_id")
    out = []
    for gid in game_ids:
        game = meta.loc[gid]
        game_date = pd.Timestamp(game["date"]).date()
        for team in (game["home_team"], game["away_team"]):
            for pid, name in current.loc[
                current["team"] == team, ["player_id", "player_name"]
            ].itertuples(index=False):
                status, ret = injured.get(int(pid), ("", None))
                prob = (
                    p_out(status, ret, game_date, today, p_dtd, next_game=True) if status else 0.0
                )
                out.append((gid, team, int(pid), name, float(prob)))
    return pd.DataFrame(out, columns=UPCOMING_COLUMNS)


# --- vectorized helpers -----------------------------------------------------


def _excl_cumsum(df: pd.DataFrame, keys, cols: list[str]) -> pd.DataFrame:
    """Per group (rows already in time order): sum of each column over earlier rows."""
    return df.groupby(keys, sort=False)[cols].cumsum() - df[cols]


def _last_k_mean(df: pd.DataFrame, cols: list[str], k: int) -> pd.DataFrame:
    """Mean over the player's previous k rows (exclusive); NaN with no previous row."""
    excl = _excl_cumsum(df, "player_id", cols)
    lagged = excl.groupby(df["player_id"], sort=False).shift(k).fillna(0.0)
    n = np.minimum(df["_pos"].to_numpy(), k).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (excl - lagged).div(np.where(n > 0, n, np.nan), axis=0)


def _decayed_pre(
    df: pd.DataFrame, keys, pos: np.ndarray, cols: list[str], decay: float
) -> pd.DataFrame:
    """Pre-game decayed sums sum_{j<i} decay^(i-1-j) x_j per group, i = position in the group."""
    scale = decay ** (-pos.astype(float))
    weighted = df[cols].mul(scale, axis=0)
    incl = weighted.groupby(
        [df[k] for k in ([keys] if isinstance(keys, str) else keys)], sort=False
    ).cumsum()
    incl = incl.mul(decay ** pos.astype(float), axis=0)
    return (incl - df[cols]) / decay


def _asof_before(
    left: pd.DataFrame, right: pd.DataFrame, by: list[str], cols: list[str]
) -> pd.DataFrame:
    """For each left row, right's `cols` at the last right date strictly before left's date."""
    lhs = left[[*by, "date"]].reset_index(names="_rid").sort_values("date", kind="stable")
    rhs = right[[*by, "date", *cols]].sort_values("date", kind="stable")
    merged = pd.merge_asof(
        lhs, rhs, on="date", by=by, allow_exact_matches=False, direction="backward"
    )
    return merged.set_index("_rid")[cols].reindex(left.index)


def _role(ast_rate, reb_rate) -> np.ndarray:
    ast_rate = np.asarray(ast_rate, dtype=float)
    reb_rate = np.asarray(reb_rate, dtype=float)
    return np.where(
        ast_rate >= GUARD_AST_RATE, "guard", np.where(reb_rate >= BIG_REB_RATE, "big", "wing")
    )


def _league_role_rates(season_totals: pd.DataFrame) -> dict[int, dict[str, dict[str, float]]]:
    """season s -> role -> stat -> per-minute league rate from the latest earlier season."""
    own: dict[int, dict[str, dict[str, float]]] = {}
    played = season_totals[season_totals["x_min"] > 0]
    for season, grp in played.groupby("season"):
        role = _role(grp["x_ast"] / grp["x_min"], grp["x_reb"] / grp["x_min"])
        own[int(season)] = {}
        for r in ROLES:
            sub = grp[role == r]
            minutes = sub["x_min"].sum()
            if minutes > 0:
                own[int(season)][r] = {s: float(sub[f"x_{s}"].sum() / minutes) for s in BASE_STATS}
    out = {}
    seasons = sorted(own)
    for s in range(min(seasons, default=0), max(seasons, default=-1) + 2):
        earlier = [e for e in seasons if e < s]
        if earlier:
            out[s] = own[max(earlier)]
    return out


def _rolling_window_minutes(df: pd.DataFrame, k_col: str, window: int) -> np.ndarray:
    """His minutes for this team over the team's previous `window` games (exclusive)."""
    keys = ["player_id", "team"]
    incl = df.groupby(keys, sort=False)["x_min"].cumsum()
    excl = (incl - df["x_min"]).to_numpy()
    right = df[[*keys, k_col]].assign(_c=incl).sort_values(k_col, kind="stable")
    left = (
        df[keys]
        .assign(_q=df[k_col] - window - 1)
        .reset_index(names="_rid")
        .sort_values("_q", kind="stable")
    )
    merged = pd.merge_asof(left, right, left_on="_q", right_on=k_col, by=keys, direction="backward")
    before = merged.set_index("_rid")["_c"].reindex(df.index).fillna(0.0).to_numpy()
    return excl - before


def _season_window(df: pd.DataFrame, keys: list[str], cols: list[str], n_prev: int) -> pd.DataFrame:
    """Sums over the previous `n_prev` seasons plus this season's earlier rows, per `keys`.

    Rows are time ordered within keys + season; upcoming rows carry zeros.
    """
    current = _excl_cumsum(df, [*keys, "season"], cols)
    totals = df.groupby([*keys, "season"], sort=False)[cols].sum()
    out = current.copy()
    for back in range(1, n_prev + 1):
        idx = pd.MultiIndex.from_arrays([df[k] for k in keys] + [df["season"] - back])
        out += totals.reindex(idx).fillna(0.0).to_numpy()
    return out


def _base_frame(
    games: pd.DataFrame, players: pd.DataFrame, upcoming: pd.DataFrame | None
) -> pd.DataFrame:
    """Every box-score row plus upcoming rows (p_out < 1), in (player, date) order."""
    meta = games.set_index("game_id")
    target_cols = ["min", *BASE_STATS, "fga"]
    app = players.assign(reb=players["oreb"] + players["dreb"])
    app = app[
        ["game_id", "season", "date", "team", "player_id", "player_name", *target_cols]
    ].assign(p_out=0.0, _up=False)
    parts = [app]
    if upcoming is not None and len(upcoming):
        up = upcoming[upcoming["p_out"] < 1][UPCOMING_COLUMNS].copy()
        up["season"] = meta.loc[up["game_id"], "season"].to_numpy()
        up["date"] = meta.loc[up["game_id"], "date"].to_numpy()
        up[target_cols] = np.nan
        parts.append(up.assign(_up=True)[app.columns])
    df = pd.concat(parts, ignore_index=True)
    df["player_id"] = df["player_id"].astype(np.int64)
    df["season"] = df["season"].astype(np.int64)
    df["_up"] = df["_up"].astype(bool)
    for c in _FEAT_STATS:
        df[f"x_{c}"] = df[c].fillna(0.0).astype(float)
    home_team = meta.loc[df["game_id"], "home_team"].to_numpy()
    away_team = meta.loc[df["game_id"], "away_team"].to_numpy()
    df["home"] = df["team"].to_numpy() == home_team
    df["opp"] = np.where(df["home"], away_team, home_team)
    df = df.sort_values(["player_id", "date", "game_id"], kind="stable").reset_index(drop=True)
    df["_pos"] = df.groupby("player_id").cumcount().to_numpy()
    return df


def _player_features(df: pd.DataFrame) -> None:
    """Minutes, rates, role and history vs the opponent, from his own earlier rows."""
    xs = [f"x_{s}" for s in BASE_STATS]
    pos = df["_pos"].to_numpy()
    df["min_l5"] = _last_k_mean(df, ["x_min"], 5)["x_min"].fillna(0.0)
    l10 = _last_k_mean(df, ["x_min", *xs], L10).fillna(0.0)
    df["min_l10"] = l10["x_min"]
    for s in BASE_STATS:
        df[f"avg_l10_{s}"] = l10[f"x_{s}"]

    dec = _decayed_pre(df.assign(_one=1.0), "player_id", pos, ["_one", "x_min", *xs], VALUE_DECAY)
    one = dec["_one"].to_numpy()
    df["min_ewm"] = np.maximum(
        np.where(one > 0, dec["x_min"] / np.where(one > 0, one, 1.0), 0.0), 0.0
    )

    # season to date, falling back to last season
    n_season = df.groupby(["player_id", "season"]).cumcount().to_numpy().astype(float)
    in_season = _excl_cumsum(df, ["player_id", "season"], ["x_min", *xs])
    done = df[~df["_up"]]
    totals = done.groupby(["player_id", "season"])[["x_min", *xs]].sum()
    totals["n"] = done.groupby(["player_id", "season"]).size()
    prev = totals.reindex(pd.MultiIndex.from_arrays([df["player_id"], df["season"] - 1]))
    prev_n = prev["n"].fillna(0.0).to_numpy()
    prev_min = prev["x_min"].fillna(0.0).to_numpy()

    def per_game(col: str) -> np.ndarray:
        last = np.divide(prev[col].to_numpy(), prev_n, out=np.zeros(len(df)), where=prev_n > 0)
        return np.where(n_season > 0, in_season[col].to_numpy() / np.maximum(n_season, 1.0), last)

    df["min_season"] = per_game("x_min")
    for s in BASE_STATS:
        df[f"avg_season_{s}"] = per_game(f"x_{s}")

    # shrunk recency-weighted rate; prior = last season's rate, else the league role average
    dmin = dec["x_min"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        provisional = np.where(dmin > 0, _role(dec["x_ast"] / dmin, dec["x_reb"] / dmin), "wing")
    league = _league_role_rates(totals.reset_index())
    league_frame = pd.DataFrame(
        [(season, role, *(rates[s] for s in BASE_STATS))
         for season, by_role in league.items() for role, rates in by_role.items()],
        columns=["season", "role", *BASE_STATS],
    ).set_index(["season", "role"])  # fmt: skip
    league_rows = league_frame.reindex(pd.MultiIndex.from_arrays([df["season"], provisional]))
    season_min = in_season["x_min"].to_numpy()
    for s in BASE_STATS:
        # last season's rate, itself shrunk toward the league role average (one-minute seasons)
        league_rate = league_rows[s].to_numpy()
        prev_stat = prev[f"x_{s}"].fillna(0.0).to_numpy()
        last_raw = np.divide(prev_stat, prev_min, out=np.full(len(df), np.nan), where=prev_min > 0)
        last_shrunk = (prev_stat + PROPS_RATE_PRIOR_MINUTES * np.nan_to_num(league_rate)) / (
            prev_min + PROPS_RATE_PRIOR_MINUTES
        )
        last = np.where(np.isnan(league_rate), last_raw, last_shrunk)
        prior = np.where(prev_min > 0, last, league_rate)
        weight = np.where(np.isnan(prior), 0.0, PROPS_RATE_PRIOR_MINUTES)
        num = dec[f"x_{s}"].to_numpy() + weight * np.nan_to_num(prior)
        den = dmin + weight
        rate = np.maximum(np.divide(num, den, out=np.zeros(len(df)), where=den > 0), 0.0)
        df[f"rate_{s}"] = rate
        k = PROPS_SEASON_RATE_PRIOR_MINUTES
        df[f"season_rate_{s}"] = (in_season[f"x_{s}"].to_numpy() + k * rate) / (season_min + k)
    df["role"] = _role(df["rate_ast"], df["rate_reb"])

    h2h = _season_window(df, ["player_id", "opp"], ["x_min", *xs], PROPS_H2H_SEASONS - 1)
    h2h_min = h2h["x_min"].to_numpy()
    df["h2h_minutes"] = h2h_min
    for s in BASE_STATS:
        df[f"h2h_rate_{s}"] = np.divide(
            h2h[f"x_{s}"].to_numpy(), h2h_min, out=np.zeros(len(df)), where=h2h_min > 0
        )


def _schedule_features(df: pd.DataFrame, games: pd.DataFrame, margins: pd.Series) -> None:
    """Team-game index, return streak, rest, margin and window minutes (for starters)."""
    up_ids = set(df.loc[df["_up"], "game_id"])
    sched_games = games[games["home_pts"].notna() | games["game_id"].isin(up_ids)]
    sched = pd.concat(
        [
            sched_games[["game_id", "date"]].assign(team=sched_games["home_team"]),
            sched_games[["game_id", "date"]].assign(team=sched_games["away_team"]),
        ]
    ).sort_values(["date", "game_id"], kind="stable")
    sched["_k"] = sched.groupby("team").cumcount()
    key = pd.MultiIndex.from_arrays([df["game_id"], df["team"]])
    df["_k"] = sched.set_index(["game_id", "team"])["_k"].reindex(key).to_numpy()

    kdiff = df.groupby(["player_id", "team"], sort=False)["_k"].diff()
    run = (kdiff != 1).cumsum()
    df["games_since_return"] = np.minimum(df.groupby(run).cumcount(), STREAK_CAP).astype(float)
    df["_window_min"] = _rolling_window_minutes(df, "_k", ROTATION_WINDOW)

    rest = compute_rest(games).set_index("game_id").reindex(df["game_id"])
    home = df["home"].to_numpy()
    df["rest_days"] = np.where(home, rest["home_rest"], rest["away_rest"]).astype(float)
    df["b2b"] = np.where(home, rest["home_b2b"], rest["away_b2b"]).astype(float)

    m = margins[~margins.index.duplicated()].reindex(df["game_id"]).to_numpy(dtype=float)
    df["team_margin"] = np.nan_to_num(np.where(home, m, -m))
    df["abs_margin"] = np.abs(df["team_margin"])


def _team_features(df: pd.DataFrame, games: pd.DataFrame) -> None:
    form = team_form(games).set_index(["game_id", "team"])
    own = form.reindex(pd.MultiIndex.from_arrays([df["game_id"], df["team"]]))
    opp = form.reindex(pd.MultiIndex.from_arrays([df["game_id"], df["opp"]]))
    df["opp_drtg"] = opp["drtg_pre"].to_numpy()
    df["opp_pace"] = opp["poss_pre"].to_numpy()
    df["exp_poss"] = (own["poss_pre"].to_numpy() + opp["poss_pre"].to_numpy()) / 2
    df["exp_total"] = df["exp_poss"] * (
        own["ortg_pre"].to_numpy() + opp["drtg_pre"].to_numpy()
        + opp["ortg_pre"].to_numpy() + own["drtg_pre"].to_numpy()
    ) / 200  # fmt: skip

    # what the opponent allows per minute to this role, relative to the league for the role
    xs = [f"x_{s}" for s in BASE_STATS]
    cols = ["x_min", *xs]
    done = df[~df["_up"]]
    allowed = done.groupby(["game_id", "opp", "role"])[cols].sum()
    grid = done[["game_id", "opp", "date", "season"]].drop_duplicates(["game_id", "opp"])
    grid = grid.loc[grid.index.repeat(len(ROLES))].assign(role=np.tile(ROLES, len(grid)))
    grid[cols] = (
        allowed.reindex(pd.MultiIndex.from_frame(grid[["game_id", "opp", "role"]]))
        .fillna(0.0)
        .to_numpy()
    )
    grid = grid.sort_values(["opp", "role", "date"], kind="stable").reset_index(drop=True)
    pos = grid.groupby(["opp", "role"]).cumcount().to_numpy()
    pre = _decayed_pre(grid, ["opp", "role"], pos, cols, NET_DECAY)
    grid[cols] = pre.to_numpy() * NET_DECAY + grid[cols].to_numpy()  # inclusive of the game
    opp_sums = _asof_before(df, grid, ["opp", "role"], cols).fillna(0.0)

    daily = done.groupby(["season", "role", "date"])[cols].sum().reset_index()
    daily[cols] = daily.groupby(["season", "role"])[cols].cumsum()
    current = _asof_before(df, daily, ["season", "role"], cols).fillna(0.0)
    season_tot = done.groupby(["season", "role"])[cols].sum()
    prev = season_tot.reindex(pd.MultiIndex.from_arrays([df["season"] - 1, df["role"]])).fillna(0.0)
    league = current.to_numpy() + prev.to_numpy()
    lmin = league[:, 0]
    omin = opp_sums["x_min"].to_numpy()
    for i, s in enumerate(BASE_STATS, start=1):
        lrate = np.divide(league[:, i], lmin, out=np.zeros(len(df)), where=lmin > 0)
        allow = (opp_sums[f"x_{s}"].to_numpy() + PROPS_RATE_PRIOR_MINUTES * lrate) / (
            omin + PROPS_RATE_PRIOR_MINUTES
        )
        df[f"opp_allow_{s}"] = np.divide(allow, lrate, out=np.ones(len(df)), where=lrate > 0)


def _missing(
    df: pd.DataFrame, games: pd.DataFrame, players: pd.DataFrame, states: pd.DataFrame,
    upcoming: pd.DataFrame | None,
) -> pd.DataFrame:  # fmt: skip
    """Missing rotation players per (game, team) with weight: history 1, live p_out."""
    miss = states.loc[
        states["rotation"] & ~states["played"], ["game_id", "team", "player_id", "player_name"]
    ]
    miss = miss.assign(w=1.0)
    if upcoming is not None and len(upcoming):
        live = upcoming[upcoming["p_out"] > 0]
        season_of = games.set_index("game_id")["season"]
        parts = []
        for season, grp in live.groupby(live["game_id"].map(season_of)):
            cur = current_player_values(games, players, int(season))
            rotation = set(zip(cur.loc[cur["rotation"], "team"], cur.loc[cur["rotation"], "player_id"].astype(int),
                               strict=True))  # fmt: skip
            keep = [
                (t, int(p)) in rotation for t, p in zip(grp["team"], grp["player_id"], strict=True)
            ]
            parts.append(grp[keep].assign(w=grp.loc[keep, "p_out"]))
        miss = pd.concat([miss, *[p[["game_id", "team", "player_id", "player_name", "w"]] for p in parts]],
                         ignore_index=True)  # fmt: skip
    miss = miss.reset_index(drop=True)
    miss["player_id"] = miss["player_id"].astype(np.int64)
    miss["date"] = games.set_index("game_id").loc[miss["game_id"], "date"].to_numpy()

    # his per-game averages over his last 10 appearances before the game
    cols = [f"x_{s}" for s in SHARE_STATS]
    done = df[~df["_up"]]
    incl = done.groupby("player_id", sort=False)[cols].cumsum()
    lag = incl.groupby(done["player_id"], sort=False).shift(L10).fillna(0.0)
    n = np.minimum(done["_pos"].to_numpy() + 1, L10).astype(float)
    recent = done[["player_id", "date"]].copy()
    recent[cols] = (incl - lag).to_numpy() / n[:, None]
    miss[cols] = _asof_before(miss, recent, ["player_id"], cols).fillna(0.0).to_numpy()
    return miss


def _out_features(
    df: pd.DataFrame, miss: pd.DataFrame, states: pd.DataFrame, mask: np.ndarray
) -> None:
    cols = [f"x_{s}" for s in SHARE_STATS]
    done = df[~df["_up"]]
    team_games = done.groupby(["game_id", "team"])[cols].sum().reset_index()
    team_games["date"] = done.drop_duplicates(["game_id", "team"]).set_index(["game_id", "team"])["date"].reindex(
        pd.MultiIndex.from_frame(team_games[["game_id", "team"]])
    ).to_numpy()  # fmt: skip
    team_games = team_games.sort_values(["team", "date"], kind="stable").reset_index(drop=True)
    team_games[cols] = (
        team_games.groupby("team")[cols]
        .rolling(L10, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    keys = (
        df[["game_id", "team", "date"]].drop_duplicates(["game_id", "team"]).reset_index(drop=True)
    )
    denom = _asof_before(keys, team_games, ["team"], cols).to_numpy()
    weighted = miss[cols].mul(miss["w"], axis=0).groupby([miss["game_id"], miss["team"]]).sum()
    numer = (
        weighted.reindex(pd.MultiIndex.from_frame(keys[["game_id", "team"]])).fillna(0.0).to_numpy()
    )
    shares = pd.DataFrame(
        np.nan_to_num(np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)),
        columns=OUT_SHARES,
        index=pd.MultiIndex.from_frame(keys[["game_id", "team"]]),
    )
    row_key = pd.MultiIndex.from_arrays([df["game_id"], df["team"]])
    own = shares.reindex(row_key).fillna(0.0).to_numpy(copy=True)
    # a live Day-To-Day player is in his team's missing set; he is not his own missing teammate
    self_key = pd.MultiIndex.from_arrays([miss["game_id"], miss["team"], miss["player_id"]])
    self_numer = pd.DataFrame(miss[cols].mul(miss["w"], axis=0).to_numpy(), index=self_key)
    self_numer = self_numer.groupby(level=[0, 1, 2]).sum()
    mine = self_numer.reindex(
        pd.MultiIndex.from_arrays([df["game_id"], df["team"], df["player_id"]])
    )
    mine = mine.fillna(0.0).to_numpy()
    row_denom = pd.DataFrame(denom, index=shares.index).reindex(row_key).to_numpy()
    own -= np.nan_to_num(np.divide(mine, row_denom, out=np.zeros_like(mine), where=row_denom > 0))
    opp = shares.reindex(pd.MultiIndex.from_arrays([df["game_id"], df["opp"]])).fillna(0.0)
    df[OUT_SHARES] = np.maximum(own, 0.0)
    df["opp_out_min_share"] = opp["out_min_share"].to_numpy()
    df["opp_out_reb_share"] = opp["out_reb_share"].to_numpy()

    # the highest-minutes missing teammate, and his with/without split this + last season
    # (the two best per team-game, so a missing player's own row falls back to the second)
    ranked = miss[miss["w"] >= 0.5].sort_values("x_min", ascending=False, kind="stable")
    ranked = ranked.assign(_n=ranked.groupby(["game_id", "team"]).cumcount())
    first = ranked[ranked["_n"] == 0].set_index(["game_id", "team"]).reindex(row_key)
    second = ranked[ranked["_n"] == 1].set_index(["game_id", "team"]).reindex(row_key)
    is_self = first["player_id"].to_numpy() == df["player_id"].to_numpy()
    top_id = np.where(is_self, second["player_id"].to_numpy(), first["player_id"].to_numpy())
    top_name = np.where(is_self, second["player_name"].to_numpy(), first["player_name"].to_numpy())
    df["_top"] = top_id.astype(float)
    df["top_out_name"] = pd.Series(
        [n if isinstance(n, str) else None for n in top_name], index=df.index, dtype=object
    )
    df["wowy_min"] = 0.0
    df["wowy_pts"] = 0.0

    need = df[mask & df["_top"].notna()][["player_id", "team", "_top", "season", "date"]]
    if need.empty:
        return
    need = need.assign(_top=need["_top"].astype(np.int64))
    keys3 = ["player_id", "team", "_top"]
    pairs = need[keys3].drop_duplicates()
    joined = done[["player_id", "team", "game_id", "date", "season", "x_min", "x_pts"]].merge(
        pairs, on=keys3[:2]
    )
    flags = states[["game_id", "team", "player_id", "played"]].rename(columns={"player_id": "_top"})
    joined = joined.merge(flags, on=["game_id", "team", "_top"]).assign(n=1.0)
    joined = joined.sort_values([*keys3, "date"], kind="stable").reset_index(drop=True)
    agg_cols = ["n", "x_min", "x_pts"]
    split = {}
    for played in (True, False):
        sub = joined[joined["played"] == played].copy()
        totals = sub.groupby([*keys3, "season"])[agg_cols].sum()
        sub[agg_cols] = sub.groupby([*keys3, "season"], sort=False)[agg_cols].cumsum()
        current = _asof_before(need, sub, [*keys3, "season"], agg_cols).fillna(0.0)
        prev_idx = pd.MultiIndex.from_arrays([need[k] for k in keys3] + [need["season"] - 1])
        split[played] = current.to_numpy() + totals.reindex(prev_idx).fillna(0.0).to_numpy()
    w, wo = split[True], split[False]
    ok = (w[:, 0] >= PROPS_WOWY_MIN_GAMES) & (wo[:, 0] >= PROPS_WOWY_MIN_GAMES) & (w[:, 1] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        wowy_min = np.where(ok, (wo[:, 1] / wo[:, 0]) / (w[:, 1] / w[:, 0]) - 1.0, 0.0)
        pts_ok = ok & (wo[:, 1] > 0) & (w[:, 2] > 0)
        wowy_pts = np.where(pts_ok, (wo[:, 2] / wo[:, 1]) / (w[:, 2] / w[:, 1]) - 1.0, 0.0)
    df.loc[need.index, "wowy_min"] = np.minimum(wowy_min, WOWY_CAP)
    df.loc[need.index, "wowy_pts"] = np.minimum(wowy_pts, WOWY_CAP)


def prop_rows(
    games: pd.DataFrame,
    players: pd.DataFrame,
    margins: pd.Series,
    upcoming: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per (game, player): completed appearances from PROPS_FIRST_SEASON plus upcoming
    players with p_out < 1, with point-in-time features (see the module notes)."""
    games = games.sort_values(["date", "game_id"]).reset_index(drop=True)
    df = _base_frame(games, players, upcoming)
    _player_features(df)
    _schedule_features(df, games, margins)
    _team_features(df, games)
    states = player_states(games, players)
    mask = (df["_up"] | ((df["season"] >= PROPS_FIRST_SEASON) & (df["min"] > 0))).to_numpy()
    _out_features(df, _missing(df, games, players, states, upcoming), states, mask)

    df["dtd"] = df["_up"] & (df["p_out"] > 0) & (df["p_out"] < 1)
    out = df[mask].copy()
    # starters: top 5 of the players expected to play (live: p_out < 0.5); a likely absentee
    # still counts as a starter if his minutes beat that top 5
    pool = out[out["p_out"] < 0.5]
    rank = pool.groupby(["game_id", "team"])["_window_min"].rank(method="first", ascending=False)
    fifth = pool[rank == 5].set_index(["game_id", "team"])["_window_min"]
    cut = fifth.reindex(pd.MultiIndex.from_arrays([out["game_id"], out["team"]])).to_numpy()
    starter = np.where(np.isnan(cut), True, out["_window_min"].to_numpy() > cut)
    starter[out.index.get_indexer(pool.index)] = (rank <= 5).to_numpy()
    out["starter"] = starter.astype(float)
    features = list(dict.fromkeys(
        [*MIN_FEATURES, *(c for cols in RATE_FEATURES.values() for c in cols if not c.startswith("h2h_"))]
    ))  # fmt: skip
    helpers = [
        "h2h_minutes", *[f"h2h_rate_{s}" for s in BASE_STATS], "min_l10",
        *[f"{p}_{s}" for p in ("rate", "avg_l10", "avg_season", "opp_allow") for s in BASE_STATS],
        "exp_poss",
    ]  # fmt: skip
    columns = list(dict.fromkeys([*META_COLUMNS, "min", *BASE_STATS, *features, *helpers]))
    out = out[columns].sort_values(["date", "game_id", "team", "player_id"], kind="stable")
    return out.reset_index(drop=True)
