"""DraftKings player-prop lines via ESPN's public core API."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from celtics.data.fetch import with_retries
from celtics.features.props import ESPN_MARKETS
from celtics.injuries import ESPN_TEAM, normalize_name

log = logging.getLogger(__name__)

SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d}"
PROPS_URL = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{e}"
    "/competitions/{e}/odds/100/propBets?limit=1000&page={n}"
)
ATHLETE_URL = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/athletes/{a}?lang=en&region=us"
LINE_COLUMNS = ["athlete_id", "market", "line", "over_odds", "under_odds", "updated"]


def _get_json(url: str) -> dict:
    def call() -> dict:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        return resp.json()

    return with_retries(call, attempts=3)


@dataclass(frozen=True)
class EspnEvent:
    event_id: str
    home: str
    away: str
    state: str
    start: str


def parse_scoreboard(raw: dict) -> list[EspnEvent]:
    events = []
    for ev in raw.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        teams = {
            c.get("homeAway"): ESPN_TEAM.get((c.get("team") or {}).get("displayName", ""))
            for c in comp.get("competitors", [])
        }
        if not teams.get("home") or not teams.get("away"):
            continue
        events.append(
            EspnEvent(
                str(ev["id"]),
                teams["home"],
                teams["away"],
                (comp.get("status") or {}).get("type", {}).get("state", ""),
                ev.get("date", ""),
            )
        )
    return events


def _american(value: str) -> int:
    v = str(value).strip().upper()
    return 100 if v == "EVEN" else int(v)


def _q(odds: int) -> float:
    return 100 / (odds + 100) if odds > 0 else -odds / (-odds + 100)


def _athlete_id(item: dict) -> str | None:
    ref = (item.get("athlete") or {}).get("$ref", "")
    if "/athletes/" not in ref:
        return None
    return ref.split("/athletes/")[1].split("?")[0].split("/")[0]


def _key(item: dict) -> tuple[str, str, float] | None:
    market = ESPN_MARKETS.get((item.get("type") or {}).get("name", ""))
    athlete = _athlete_id(item)
    try:
        line = float(item["current"]["target"]["value"])
    except (KeyError, TypeError, ValueError):
        return None
    if market is None or athlete is None:
        return None
    return athlete, market, line


def parse_prop_bets(items: list[dict]) -> pd.DataFrame:
    """One main-line row per (athlete, market); adjacent pairs are (Over, Under)."""
    keys = [_key(it) for it in items]
    best: dict[tuple[str, str], tuple[float, dict]] = {}
    i = 0
    while i < len(items):
        j = i
        while j < len(items) and keys[j] == keys[i]:
            j += 1
        if keys[i] is not None and j - i == 2:
            try:
                over = _american(items[i]["odds"]["american"]["value"])
                under = _american(items[i + 1]["odds"]["american"]["value"])
            except (KeyError, TypeError, ValueError):
                over = None
            if over is not None:
                athlete, market, line = keys[i]
                gap = abs(_q(over) - _q(under))
                if (athlete, market) not in best or gap < best[(athlete, market)][0]:
                    updated = max(items[i].get("lastUpdated", ""), items[i + 1].get("lastUpdated", ""))
                    row = {
                        "athlete_id": athlete, "market": market, "line": line,
                        "over_odds": over, "under_odds": under, "updated": updated,
                    }  # fmt: skip
                    best[(athlete, market)] = (gap, row)
        i = max(j, i + 1)
    return pd.DataFrame([r for _, r in best.values()], columns=LINE_COLUMNS)


def fetch_game_lines(event_id: str, get_json: Callable[[str], dict]) -> pd.DataFrame | None:
    """Every page of an event's prop bets, parsed; None if any page fails."""
    try:
        first = get_json(PROPS_URL.format(e=event_id, n=1))
        items = list(first.get("items", []))
        for n in range(2, int(first.get("pageCount", 1)) + 1):
            items += get_json(PROPS_URL.format(e=event_id, n=n)).get("items", [])
    except Exception as exc:  # any page failing drops the whole game
        log.warning("ESPN prop lines failed for event %s: %s", event_id, exc)
        return None
    return parse_prop_bets(items)


def athlete_names(ids: list[str], cache_path: Path, get_json: Callable[[str], dict]) -> dict[str, str]:
    cache: dict[str, str] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except ValueError:
            cache = {}
    for aid in ids:
        if aid in cache:
            continue
        try:
            name = get_json(ATHLETE_URL.format(a=aid)).get("displayName")
        except Exception as exc:
            log.warning("ESPN athlete %s lookup failed: %s", aid, exc)
            continue
        if name:
            cache[aid] = name
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return {a: cache[a] for a in ids if a in cache}


def match_athletes(
    lines: pd.DataFrame,
    names: dict[str, str],
    home: str,
    away: str,
    players: pd.DataFrame,
    season: int,
) -> pd.DataFrame:
    """Attach player_id/player_name/team; unmatched or ambiguous athletes are dropped."""
    cur = players[players["season"] == season]
    if "date" in cur.columns:
        cur = cur.sort_values("date", kind="stable")
    latest = cur.drop_duplicates("player_id", keep="last")
    latest = latest[latest["team"].isin([home, away])].assign(
        norm=lambda d: d["player_name"].map(normalize_name)
    )
    by_norm = {n: g for n, g in latest.groupby("norm")}
    rows = []
    for row in lines.to_dict("records"):
        name = names.get(row["athlete_id"])
        group = by_norm.get(normalize_name(name)) if name else None
        if group is None or len(group) != 1:
            continue
        p = group.iloc[0]
        rows.append({**row, "player_id": int(p["player_id"]), "player_name": p["player_name"], "team": p["team"]})
    return pd.DataFrame(rows, columns=[*lines.columns, "player_id", "player_name", "team"])


@dataclass
class PropsFeed:
    events: list[EspnEvent]
    lines: dict[str, pd.DataFrame] = field(default_factory=dict)  # event_id -> lines
    as_of: str | None = None
    names: dict[str, str] = field(default_factory=dict)  # athlete_id -> displayName


def fetch_props_feed(day: date, names_cache: Path, get_json: Callable[[str], dict] = _get_json) -> PropsFeed | None:
    """Scoreboard, lines for every game, and the athlete names (cached in names_cache)."""
    try:
        events = parse_scoreboard(get_json(SCOREBOARD_URL.format(d=day.strftime("%Y%m%d"))))
    except Exception as exc:
        log.warning("ESPN scoreboard failed: %s", exc)
        return None
    lines = {}
    for ev in events:
        df = fetch_game_lines(ev.event_id, get_json)
        if df is not None:
            lines[ev.event_id] = df
    stamps = [u for df in lines.values() for u in df["updated"] if u]
    ids = sorted({a for df in lines.values() for a in df["athlete_id"]})
    names = athlete_names(ids, names_cache, get_json) if ids else {}
    return PropsFeed(events, lines, max(stamps) if stamps else None, names)
