"""JSON contract between the pipeline and the website."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter, model_validator

Prob = Annotated[float, Field(ge=0.0, le=1.0)]
TOL = 5e-3  # values are rounded to 4 decimals, so sums drift slightly


def _sums_to_one(values, name: str) -> None:
    total = sum(values)
    if abs(total - 1.0) > TOL:
        raise ValueError(f"{name} sums to {total}, expected 1")


class TeamSummary(BaseModel):
    team: str
    wins: int = Field(ge=0)
    losses: int = Field(ge=0)
    proj_wins_median: float
    proj_wins_p10: float
    proj_wins_p25: float
    proj_wins_p75: float
    proj_wins_p90: float
    p_50_wins: Prob
    p_playoffs: Prob
    p_top6: Prob
    p_playin: Prob
    p_miss: Prob
    p_seed1: Prob
    win_distribution: dict[str, Prob]

    @model_validator(mode="after")
    def _consistent(self):
        _sums_to_one([self.p_top6, self.p_playin, self.p_miss], "top6+playin+miss")
        _sums_to_one(self.win_distribution.values(), "win_distribution")
        if not self.proj_wins_p10 <= self.proj_wins_median <= self.proj_wins_p90:
            raise ValueError("percentiles out of order")
        return self


class Driver(BaseModel):
    label: str
    value: float


class TeamContext(BaseModel):
    wins: int = Field(ge=0)
    losses: int = Field(ge=0)
    conf_rank: int = Field(ge=1, le=15)
    games_back: float
    last10: str = Field(pattern=r"^\d+-\d+$")
    streak: str = Field(pattern=r"^([WL]\d+)?$")
    off_rating: float
    def_rating: float
    net_rating: float
    off_rank: int = Field(ge=1, le=30)
    def_rank: int = Field(ge=1, le=30)
    net_rank: int = Field(ge=1, le=30)


class GameRow(BaseModel):
    game_id: str
    date: str
    opponent: str
    home: bool
    rest_days: float
    opp_rest_days: float
    b2b: bool
    completed: bool
    win_prob: Prob | None
    pred_margin: float | None
    result: str | None
    pregame_win_prob: Prob | None
    correct: bool | None = None
    drivers: list[Driver] | None
    win_prob_healthy: Prob | None = None


class ConferenceRow(BaseModel):
    team: str
    wins: int
    losses: int
    proj_wins: float
    p_playoffs: Prob
    p_top6: Prob
    p_seed1: Prob


class ModelRecord(BaseModel):
    since: str
    correct: int = Field(ge=0)
    wrong: int = Field(ge=0)


class InjuryPlayer(BaseModel):
    player_id: int | None
    name: str
    status: Literal["Available", "Out", "Day-To-Day"]
    comment: str
    return_date: str | None
    p_out: Prob
    expected_minutes: float = Field(ge=0)
    game_value: float = Field(ge=0)
    rotation: bool


class InjuryReport(BaseModel):
    available: bool
    as_of: str | None
    p_dtd: Prob
    unmatched: list[str]
    teams: dict[str, list[InjuryPlayer]]


class _TeamPage(BaseModel):
    """Fields and checks of a team's page file."""

    generated_at: str
    model_version: str
    season: str
    team_summary: TeamSummary
    games: list[GameRow]
    seed_probabilities: dict[str, Prob]
    conference_table: list[ConferenceRow]
    injury_report: InjuryReport

    @model_validator(mode="after")
    def _seeds(self):
        if list(self.seed_probabilities) != [str(k) for k in range(1, 16)]:
            raise ValueError("seed_probabilities must have keys '1'..'15'")
        _sums_to_one(self.seed_probabilities.values(), "seed_probabilities")
        return self


class TeamMetrics(BaseModel):
    record: ModelRecord


class TeamFile(_TeamPage):
    metrics: TeamMetrics


class League(BaseModel):
    generated_at: str
    model_version: str
    season: str
    completed_games: int = Field(ge=0)
    team_context: dict[str, TeamContext]

    @model_validator(mode="after")
    def _thirty_teams(self):
        if len(self.team_context) != 30:
            raise ValueError(f"team_context has {len(self.team_context)} teams, expected 30")
        return self


class HistoryEntry(BaseModel):
    date: str
    record: str
    projected_wins_median: float
    p10: float
    p90: float
    playoff_prob: Prob
    top6_prob: Prob
    seed1_prob: Prob


class ModelScore(BaseModel):
    n: int
    log_loss: float
    brier: float
    accuracy: Prob


class CalibrationBin(BaseModel):
    bin_lo: Prob
    bin_hi: Prob
    mean_pred: Prob
    observed: Prob
    n: int


class BacktestReport(BaseModel):
    generated_at: str
    test_seasons: list[int]
    main_model: str
    models: dict[str, ModelScore]
    calibration: list[CalibrationBin]
    coverage: dict[str, Prob]
    chosen_team_sd: float
    availability_note: str


class PropMae(BaseModel):
    model: float
    last10: float
    season: float
    n: int


class PropCalibrationBin(BaseModel):
    bin_lo: Prob
    bin_hi: Prob
    n: int = Field(gt=0)
    predicted: Prob
    observed: Prob


class PropH2hVariant(BaseModel):
    shrink: float | None
    mae: dict[str, float]


class PropCalibrator(BaseModel):
    a: float
    b: float


class PropCalError(BaseModel):
    before: float
    after: float


class PropCalibrationHoldout(BaseModel):
    """Calibrators fit on fit_seasons, scored on eval_seasons (base stats pooled in the bins)."""

    fit_seasons: list[int]
    eval_seasons: list[int]
    before: list[PropCalibrationBin]
    after: list[PropCalibrationBin]
    error: dict[str, PropCalError]


class PropsBacktest(BaseModel):
    generated_at: str
    test_seasons: list[int]
    train_from: int
    rate_models: dict[str, Literal["ridge", "gbm"]]
    h2h_shrink_minutes: float | None
    h2h: list[PropH2hVariant]
    mae: dict[str, PropMae]
    enabled_markets: list[str]
    calibration: list[PropCalibrationBin]
    pts_dist: Literal["normal", "nb"] = "normal"
    pts_calibration: dict[Literal["normal", "nb"], list[PropCalibrationBin]] = {}
    calibrators: dict[str, PropCalibrator]
    calibration_holdout: PropCalibrationHoldout | None = None
    note: str

    @model_validator(mode="after")
    def _known_keys(self):
        from celtics.features.props import BASE_STATS, MARKETS

        if set(self.rate_models) != set(BASE_STATS):
            raise ValueError("rate_models must have one entry per base stat")
        if set(self.mae) != set(MARKETS):
            raise ValueError("mae must have one entry per market")
        if set(self.calibrators) != set(MARKETS):
            raise ValueError("calibrators must have one entry per market")
        unknown = set(self.enabled_markets) - set(MARKETS)
        if unknown:
            raise ValueError(f"unknown enabled markets: {sorted(unknown)}")
        return self


class PregameEntry(BaseModel):
    home_win_prob: Prob | None
    pred_margin: float | None
    logged_at: str


PregameLog = TypeAdapter(dict[str, PregameEntry])


class SlateGame(BaseModel):
    game_id: str
    date: str
    home: str
    away: str
    home_record: str
    away_record: str
    completed: bool
    home_win_prob: Prob | None
    home_win_prob_healthy: Prob | None
    pred_margin: float | None
    pick: str | None
    home_pts: int | None
    away_pts: int | None
    pregame_home_win_prob: Prob | None
    correct: bool | None
    drivers: list[Driver] | None
    injuries: dict[str, list[InjuryPlayer]] | None


class SlateDay(BaseModel):
    date: str
    games: list[SlateGame]


class RecordCount(BaseModel):
    correct: int = Field(ge=0)
    wrong: int = Field(ge=0)


class SlateRecord(BaseModel):
    since: str
    yesterday: RecordCount
    total: RecordCount


class SlateInjuryReport(BaseModel):
    """Whether the ESPN injury feed was usable for this run, and its timestamp."""

    available: bool
    as_of: str | None


class Slate(BaseModel):
    generated_at: str
    model_version: str
    days: list[SlateDay]
    record: SlateRecord
    injury_report: SlateInjuryReport


class DtdCase(BaseModel):
    date: str
    team: str
    player_id: int
    name: str
    played: bool | None


DtdLog = TypeAdapter(list[DtdCase])


class PropPick(BaseModel):
    key: str
    date: str
    game_id: str
    player_id: int
    player_name: str
    team: str
    opp: str
    home: bool
    market: str
    side: Literal["over", "under"]
    line: float
    odds: int
    p_model: Prob
    p_implied: Prob
    edge: float
    ev: float
    proj: float
    why: list[str]
    shown_at: str
    result: Literal["win", "loss", "push", "void"] | None = None
    actual: float | None = None
    units: float | None = None


PropsLog = TypeAdapter(list[PropPick])


class PropsRecord(BaseModel):
    since: str
    wins: int = Field(ge=0)
    losses: int = Field(ge=0)
    pushes: int = Field(ge=0)
    voids: int = Field(ge=0)
    units: float


class PropStat(BaseModel):
    mean: float
    p10: float
    p90: float
    line: float | None
    p_over: Prob | None


class ProjectedPlayer(BaseModel):
    player_id: int
    name: str
    team: str
    min: float
    dtd: bool
    stats: dict[str, PropStat]


class GameProjection(BaseModel):
    game_id: str
    home: str
    away: str
    players: list[ProjectedPlayer]


class PropsYesterday(BaseModel):
    date: str
    picks: list[PropPick]
    wins: int = Field(ge=0)
    losses: int = Field(ge=0)
    pushes: int = Field(ge=0)
    units: float


class PropsFile(BaseModel):
    generated_at: str
    date: str
    lines_as_of: str | None
    available: bool
    enabled_markets: list[str]
    picks: list[PropPick]
    projections: list[GameProjection]
    record: PropsRecord
    yesterday: PropsYesterday
