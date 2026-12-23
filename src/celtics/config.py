"""Project-wide constants and small helpers."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

TEAM = "BOS"

FIRST_SEASON = 2014  # warm-up season for Elo / ratings
FIRST_TRAIN_SEASON = 2015
BACKTEST_SEASONS = list(range(2018, 2026))

MODEL_NAME = "ridge_avail"  # adopted: beat ridge by at least AVAIL_ADOPT_MARGIN log loss in the backtest
RETRAIN_DAYS = 7
TRACK_PICKS_FROM = "2026-11-18"  # the model pick record counts Celtics games from this date on
LEAGUE_TRACK_FROM = TRACK_PICKS_FROM  # one continuous record from 2026-11-18; never reset this date
GAMES_PER_TEAM = 82

N_SIMS = 10_000
DEFAULT_TEAM_SD = 2.5  # points; overridden by backtest.json "chosen_team_sd"
TEAM_SD_GRID = [0.0, 1.0, 2.0, 2.5, 3.0, 4.0]
COVERAGE_CHECKPOINT_GAMES = 15
BACKTEST_COVERAGE_SIMS = 2_000

ELO_K = 20.0
ELO_HOME = 100.0
ELO_MEAN = 1500.0
ELO_CARRYOVER = 0.75  # keep 75%, regress 25% to the mean between seasons
ELO_PER_POINT = 28.0

NET_DECAY = 0.97  # per-game decay of the net-rating average
NET_PRIOR_WEIGHT = 8.0  # prior counts as this many games, decaying like a game
NET_PRIOR_SHRINK = 0.67  # prior = 0.67 * last season's average net rating

ROTATION_WINDOW = 10
ROTATION_MIN_GAMES = 5
ROTATION_MIN_MINUTES = 15.0
VALUE_DECAY = 0.95
VALUE_PRIOR_MINUTES = 100.0
EXPECTED_MIN_WINDOW = 10
AVAIL_BASELINE_GAMES = 10
DTD_PRIOR = 0.5
DTD_MIN_CASES = 100
AVAIL_ADOPT_MARGIN = 0.001

REST_CAP = 4
DEFAULT_REST = 2

PROPS_FIRST_SEASON = 2016  # first season with player-prop rows (earlier seasons only warm up features)
PROPS_RATE_PRIOR_MINUTES = 200.0  # per-minute rates shrink toward last season's rate with this weight
PROPS_SEASON_RATE_PRIOR_MINUTES = 50.0  # season-to-date rate shrinks toward rate_{stat}
PROPS_H2H_SEASONS = 3  # history vs the opponent: this season and the two before
PROPS_DEFAULT_H2H_SHRINK = 300.0  # minutes; overridden by the props backtest
PROPS_H2H_SHRINK_GRID = [100.0, 300.0, 1000.0]
PROPS_WOWY_MIN_GAMES = 5  # with/without needs this many games each way
PROPS_DRAWS = 2000  # Monte Carlo draws per player-game
PROPS_GAME_FACTOR_SHAPE = 25.0  # gamma game factor shared by a player's stats (sd 0.2)
PROPS_CALIBRATION_SAMPLE = 20_000  # backtest test rows simulated for the calibration table
PROPS_CALIBRATOR_HOLDOUT = 3  # last test seasons held out to report the calibrators' honest error
PROPS_TRACK_FROM = "2027-01-01"  # placeholder: the props pick record's start date (set at launch)


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def model_dir(self) -> Path:
        return self.root / "data" / "models"

    @property
    def injuries_dir(self) -> Path:
        return self.root / "data" / "injuries"

    @property
    def props_dir(self) -> Path:
        return self.root / "data" / "props"

    @property
    def site_data(self) -> Path:
        return self.root / "site" / "data"


def season_label(season: int) -> str:
    return f"{season}-{(season + 1) % 100:02d}"


def current_season(today: date) -> int:
    return today.year if today.month >= 8 else today.year - 1

PROPS_MIN_EDGE = 0.05  # a prop is a pick only if the model beats the no-vig line by this much
PROPS_MAX_PICKS = 10  # per night
PROPS_MAX_PER_GAME = 3
PROPS_MAX_PER_PLAYER = 1
PROPS_MIN_MINUTES = 20.0  # projected minutes needed to be a candidate
PROPS_VOID_AFTER_DAYS = 2  # a pick whose game is still not final this long after its date is void
