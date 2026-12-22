"""Synthetic full-league data for integration-style tests (no network)."""

import numpy as np
import pandas as pd

from celtics.data.parse import GAME_COLUMNS
from celtics.teams import TEAMS


def make_league(seasons, current=None, completed_rounds=15, seed=0):
    rng = np.random.default_rng(seed)
    strength = {t: rng.normal(0, 5) for t in TEAMS}
    rows = []
    for season in seasons:
        start = pd.Timestamp(f"{season}-10-20")
        n = 0
        for rnd in range(82):
            order = rng.permutation(TEAMS)
            played = season != current or rnd < completed_rounds
            for k in range(15):
                home, away = order[2 * k], order[2 * k + 1]
                margin = strength[home] - strength[away] + 2.5 + rng.normal(0, 12)
                hp = round(110 + margin / 2)
                ap = round(110 - margin / 2)
                if hp == ap:
                    hp += 1
                rows.append(
                    {
                        "game_id": f"002{season % 100:02d}{n:05d}",
                        "season": season,
                        "date": start + pd.Timedelta(days=2 * rnd),
                        "home_team": home,
                        "away_team": away,
                        "home_pts": float(hp) if played else np.nan,
                        "away_pts": float(ap) if played else np.nan,
                        "poss": 100.0 if played else np.nan,
                    }
                )
                n += 1
    return pd.DataFrame(rows, columns=GAME_COLUMNS)


_BASE_MINUTES = [36, 34, 32, 30, 28, 20, 16, 12, 10, 8]
# per-minute rate ranges (low, high) per stat; each player draws fixed rates once
_RATE_RANGES = {
    "pts": (0.3, 0.8),
    "fga": (0.3, 0.6),
    "fg3a": (0.05, 0.25),
    "fta": (0.05, 0.2),
    "oreb": (0.01, 0.1),
    "dreb": (0.05, 0.25),
    "ast": (0.03, 0.25),
    "stl": (0.01, 0.05),
    "blk": (0.005, 0.06),
    "tov": (0.02, 0.08),
    "pf": (0.03, 0.08),
}


def make_players(games, seed=0):
    """Box-score rows for the completed games of `games`: 10 players per team, fixed rates.

    Player k of team i has id i*100 + k, base minutes _BASE_MINUTES[k] plus noise, and sits
    out each completed game with probability 0.05 (no row, like a DNP).
    """
    from celtics.data.parse import PLAYER_COLUMNS
    from celtics.teams import TEAM_INDEX

    rng = np.random.default_rng(seed)
    roster = {}
    for team, i in TEAM_INDEX.items():
        for k in range(10):
            rates = {s: rng.uniform(lo, hi) for s, (lo, hi) in _RATE_RANGES.items()}
            roster[(team, k)] = (i * 100 + k, f"{team} Player {k}", rates)
    rows = []
    done = games[games["home_pts"].notna()]
    for gid, season, date, home, away in zip(
        done["game_id"],
        done["season"],
        done["date"],
        done["home_team"],
        done["away_team"],
        strict=True,
    ):
        for team in (home, away):
            for k in range(10):
                if rng.random() < 0.05:
                    continue
                pid, name, rates = roster[(team, k)]
                minutes = float(np.clip(_BASE_MINUTES[k] + rng.normal(0, 3), 1, 48))
                c = {s: float(rng.poisson(r * minutes)) for s, r in rates.items()}
                fg3m = float(rng.binomial(int(c["fg3a"]), 0.36))
                fgm = float(max(rng.binomial(int(c["fga"]), 0.46), fg3m))
                ftm = float(rng.binomial(int(c["fta"]), 0.78))
                rows.append(
                    {
                        "game_id": gid, "season": season, "date": date, "team": team,
                        "player_id": pid, "player_name": name, "min": minutes,
                        "pts": c["pts"], "fgm": fgm, "fga": max(c["fga"], fgm), "fg3m": fg3m,
                        "fg3a": c["fg3a"], "ftm": ftm, "fta": c["fta"], "oreb": c["oreb"],
                        "dreb": c["dreb"], "ast": c["ast"], "stl": c["stl"], "blk": c["blk"],
                        "tov": c["tov"], "pf": c["pf"],
                    }
                )  # fmt: skip
    return pd.DataFrame(rows, columns=PLAYER_COLUMNS)
