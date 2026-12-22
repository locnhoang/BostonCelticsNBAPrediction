import json
from pathlib import Path

import pandas as pd

from celtics.data.espn_props import (
    athlete_names,
    fetch_game_lines,
    fetch_props_feed,
    match_athletes,
    parse_prop_bets,
    parse_scoreboard,
)
from celtics.data.fetch import FetchBlockedError

FIX = Path(__file__).parent / "fixtures"


def load(name: str) -> dict:
    return json.loads((FIX / name).read_text())


def _items() -> list[dict]:
    return load("espn_props.json")["items"]


def test_parse_scoreboard():
    ev = parse_scoreboard(load("espn_scoreboard.json"))
    assert [(e.event_id, e.home, e.away, e.state) for e in ev] == [
        ("401910169", "WAS", "TOR", "pre"),
        ("401910171", "GSW", "DAL", "in"),
    ]


def test_parse_scoreboard_skips_unknown_teams():
    raw = load("espn_scoreboard.json")
    raw["events"][0]["competitions"][0]["competitors"][0]["team"]["displayName"] = "Nowhere FC"
    assert [e.event_id for e in parse_scoreboard(raw)] == ["401910171"]


def test_parse_prop_bets_pairs_and_main_line():
    df = parse_prop_bets(_items())
    assert sorted(map(tuple, df[["athlete_id", "market"]].values)) == [("6583", "pts"), ("6583", "stl")]
    pts = df[df.market == "pts"].iloc[0]
    assert (pts.line, pts.over_odds, pts.under_odds) == (22.5, -119, -107)
    stl = df[df.market == "stl"].iloc[0]
    assert (stl.over_odds, stl.under_odds) == (176, -238)
    assert pts.updated == "2026-12-22T22:30Z"


def test_even_odds_parse_as_plus_100():
    a, b = (json.loads(json.dumps(_items()[0])) for _ in range(2))
    for it, odds in ((a, "EVEN"), (b, "-120")):
        it["type"]["name"] = "Total Assists"
        it["athlete"]["$ref"] = it["athlete"]["$ref"].replace("/6583?", "/9?")
        it["odds"]["american"]["value"] = odds
    assert parse_prop_bets([a, b]).iloc[0].over_odds == 100


def test_parse_prop_bets_empty():
    df = parse_prop_bets([])
    assert df.empty and "athlete_id" in df.columns


def _paged(url: str) -> dict:
    items = _items()
    pages = {1: {"pageCount": 2, "items": items[:4]}, 2: {"pageCount": 2, "items": items[4:6]}}
    return pages[int(url.split("page=")[1])]


def test_fetch_game_lines_reads_every_page():
    df = fetch_game_lines("1", get_json=_paged)
    assert set(df.market) == {"pts", "stl"}


def test_fetch_game_lines_page_failure_drops_game():
    def get(url):
        if "page=2" in url:
            raise FetchBlockedError("x")
        return {"pageCount": 2, "items": _items()[:4]}

    assert fetch_game_lines("1", get_json=get) is None


def test_athlete_names_cached(tmp_path):
    calls = []
    get = lambda url: calls.append(url) or {"displayName": "Anthony Davis"}  # noqa: E731
    assert athlete_names(["6583"], tmp_path / "a.json", get) == {"6583": "Anthony Davis"}
    athlete_names(["6583"], tmp_path / "a.json", get)
    assert len(calls) == 1
    assert calls[0].startswith("https://")


def test_athlete_names_failure_not_cached(tmp_path):
    def bad(url):
        raise FetchBlockedError("x")

    assert athlete_names(["7"], tmp_path / "a.json", bad) == {}
    assert json.loads((tmp_path / "a.json").read_text()) == {}


def _players() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2026, 2026, 2026],
            "date": pd.to_datetime(["2026-12-01", "2026-12-01", "2026-12-01"]),
            "team": ["WAS", "CHI", "TOR"],
            "player_id": [1, 2, 3],
            "player_name": ["Anthony Davis", "Jalen Smith", "Scottie Barnes"],
        }
    )


def _lines(ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {"athlete_id": ids, "market": "pts", "line": 20.5, "over_odds": -110, "under_odds": -110, "updated": "u"}
    )


def test_match_athletes_within_two_teams():
    out = match_athletes(
        _lines(["6583", "99"]), {"6583": "Anthony Davis", "99": "Jalen Smith"}, "WAS", "TOR", _players(), 2026
    )
    assert out[["player_id", "team"]].values.tolist() == [[1, "WAS"]]
    assert out.iloc[0].player_name == "Anthony Davis"


def test_match_athletes_uses_latest_team_and_drops_ambiguous():
    p = pd.concat(
        [
            _players(),
            pd.DataFrame(
                {"season": [2026], "date": pd.to_datetime(["2026-12-10"]), "team": ["TOR"],
                 "player_id": [1], "player_name": ["Anthony Davis"]}
            ),
            pd.DataFrame(
                {"season": [2026, 2026], "date": pd.to_datetime(["2026-12-01"] * 2), "team": ["WAS", "TOR"],
                 "player_id": [5, 6], "player_name": ["Twin Name", "Twin Name"]}
            ),
        ],
        ignore_index=True,
    )
    out = match_athletes(
        _lines(["6583", "8"]), {"6583": "Anthony Davis", "8": "Twin Name"}, "WAS", "TOR", p, 2026
    )
    assert out[["player_id", "team"]].values.tolist() == [[1, "TOR"]]


def test_fetch_props_feed(tmp_path):
    def get(url):
        if "scoreboard" in url:
            assert "dates=20261222" in url
            return load("espn_scoreboard.json")
        if "/athletes/" in url:
            return {"displayName": "Anthony Davis"}
        if "401910169" in url:
            return {"pageCount": 1, "items": _items()[:4]}
        raise FetchBlockedError("x")

    from datetime import date

    feed = fetch_props_feed(date(2026, 12, 22), tmp_path / "names.json", get_json=get)
    assert [e.event_id for e in feed.events] == ["401910169", "401910171"]
    assert list(feed.lines) == ["401910169"]
    assert feed.as_of == "2026-12-22T22:30Z"
    assert feed.names == {"6583": "Anthony Davis"}
    assert json.loads((tmp_path / "names.json").read_text()) == {"6583": "Anthony Davis"}


def test_fetch_props_feed_scoreboard_failure(tmp_path):
    from datetime import date

    def bad(url):
        raise FetchBlockedError("x")

    assert fetch_props_feed(date(2026, 12, 22), tmp_path / "n.json", get_json=bad) is None
