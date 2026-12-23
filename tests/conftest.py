import pytest

from celtics.features.build import build_features
from celtics.features.props import pregame_margins
from tests.synth import make_league, make_players


@pytest.fixture(scope="session")
def prop_league():  # 2015..2017, 2017 current with 15 completed rounds
    games = make_league([2015, 2016, 2017], current=2017)
    players = make_players(games)
    margins = pregame_margins(build_features(games, players), "ridge")
    return games, players, margins
