from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING, override

import numpy as np
import pytest

from lazyfpl.application import usecases
from lazyfpl.domain import shadow
from lazyfpl.domain.ids import PlayerId, Price
from lazyfpl.domain.models import CURRENT_SESSION, CurrentTeam, Game, Pick, Player
from lazyfpl.domain.prediction import BackEval, Predict
from tests.factories import KICKOFF, game, league, player
from tests.test_cli_golden import POOL, TEAM

if TYPE_CHECKING:
    from collections.abc import Sequence

    from lazyfpl.domain import planner

NOW = KICKOFF  # factory upcoming games have no deadline: always open


class MemoryRepository:
    def __init__(self, games: list[Game]) -> None:
        self._games = games
        self.model: bytes | None = None

    def games(self) -> list[Game]:
        return self._games

    def prices(self) -> dict[int, int]:
        return {g.player_id: 50 for g in self._games}

    def replace(self, games: list[Game], prices: dict[int, int]) -> None:
        raise NotImplementedError

    def load_model(self) -> bytes | None:
        return self.model

    def save_model(self, model: bytes) -> None:
        self.model = model


class ConstantRegressor:
    """Predicts the mean training target."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> bytes:
        return str(float(y.mean())).encode()

    def predictor(self, model: bytes) -> Predict:
        value = float(model)
        return lambda x: np.full(len(x), value)


class CorruptRegressor(ConstantRegressor):
    @override
    def predictor(self, model: bytes) -> Predict:
        msg = "Not a ridge model; run `fpl update`."
        raise ValueError(msg)


def test_trained_model_gives_xp_over_the_lookahead() -> None:
    # gw 7, a blank gw 8, a double gw 9, gw 10
    repo = MemoryRepository(league(6, upcoming=(1, 0, 2, 1)))
    players, features = usecases.load_players(repo, NOW)

    check = usecases.train(repo, ConstantRegressor(), gameweeks=2)
    assert isinstance(check, BackEval)
    assert repo.model is not None

    rated = usecases.with_xp(players, features, repo, ConstantRegressor(), 3)
    assert len(rated) == 12
    one = float(repo.model)
    assert {p.xP_gw for p in rated} == {(one, 0.0, one + one)}
    assert {p.xP for p in rated} == {round(3 * one, 1)}


def test_a_flagged_players_xp_drops_by_his_chance_of_playing() -> None:
    # gw 7, a blank gw 8, a double gw 9; player 1 is 50% to play gw 7
    games = [
        g.model_copy(update={"chance": 0.5}) if g.upcoming and g.player_id == 1 else g
        for g in league(6, upcoming=(1, 0, 2))
    ]
    repo = MemoryRepository(games)
    repo.model = b"2.0"
    players, features = usecases.load_players(repo, NOW)
    rated = usecases.with_xp(players, features, repo, ConstantRegressor(), 3)
    by_id = {p.id: p for p in rated}
    flagged, fit = by_id[PlayerId(1)], by_id[PlayerId(2)]
    # gw 7 keeps 1 - 0.5 x 1.0, gw 9 keeps 1 - 0.5 x 0.5
    assert (flagged.xP_gw, flagged.xP) == ((1.0, 0.0, 3.0), 4.0)
    assert (fit.xP_gw, fit.xP) == ((2.0, 0.0, 4.0), 6.0)


@pytest.mark.parametrize(
    ("model", "regressor"),
    [(None, ConstantRegressor()), (b"2.0", CorruptRegressor())],
)
def test_without_a_usable_model_xp_is_none(
    model: bytes | None,
    regressor: ConstantRegressor,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = MemoryRepository(league(3, upcoming=(1,)))
    repo.model = model
    players, features = usecases.load_players(repo, NOW)
    rated = usecases.with_xp(players, features, repo, regressor, 3)
    assert [p.xP for p in rated] == [None] * 12
    assert [p.xP_gw for p in rated] == [()] * 12
    (record,) = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "fpl update" in record.getMessage()


def test_candidates_have_a_played_and_an_upcoming_game() -> None:
    games = league(3, upcoming=(1,))
    live = games[0]
    mine = [g for g in games if g.player_code == live.player_code]
    # A departed player kept an element id a live player has now; a new signing
    # has not played.
    departed = [g.model_copy(update={"player_code": 1}) for g in mine[:-1]]
    signing = [mine[-1].model_copy(update={"player_code": 2, "player_id": 99})]

    players, _ = usecases.load_players(
        MemoryRepository(games + departed + signing), NOW
    )

    assert sorted(p.code for p in players) == sorted({g.player_code for g in games})
    (kept,) = [p for p in players if p.id == live.player_id]
    assert kept.fixtures == mine
    assert kept.price == 50


def test_a_locked_gameweek_is_no_longer_upcoming() -> None:
    games = league(3, upcoming=(1, 1))
    deadline = min(g.kickoff for g in games if g.gw == 4)
    games = [
        g.model_copy(update={"deadline": deadline}) if g.gw == 4 else g for g in games
    ]
    players, _ = usecases.load_players(MemoryRepository(games), deadline)
    assert {g.gw for p in players for g in p.fixtures if g.upcoming} == {5}


def test_a_never_played_player_with_only_locked_games_is_skipped() -> None:
    games = league(3, upcoming=(1, 1))
    deadline = min(g.kickoff for g in games if g.gw == 4)
    games = [
        g.model_copy(update={"deadline": deadline}) if g.gw == 4 else g for g in games
    ]
    rookie = game(3, upcoming=True, deadline=deadline, player_id=99, player_code=999)
    players, _ = usecases.load_players(MemoryRepository([*games, rookie]), deadline)
    assert players
    assert 99 not in {p.id for p in players}


def test_train_checks_the_last_finished_gameweeks() -> None:
    repo = MemoryRepository(league(6, upcoming=(1,)))
    result = usecases.train(repo, ConstantRegressor(), gameweeks=2)
    assert isinstance(result, BackEval)
    assert result.gameweeks == [("2024-25", 5), ("2024-25", 6)]


def _palmers() -> list[Player]:
    """Chelsea's midfielder and a goalkeeper, both webnamed Palmer."""
    mid = dataclasses.replace(
        player(3, 1),
        id=PlayerId(2),
        name="Cole Palmer",
        webname="Palmer",
        team="Chelsea",
    )
    gkp = dataclasses.replace(
        mid, id=PlayerId(3), name="Jim Palmer", position="GKP", team="Everton"
    )
    return [player(3, 1), mid, gkp]


def test_an_ambiguous_name_lists_the_matches_and_the_full_name_picks_one() -> None:
    with pytest.raises(ValueError, match=r"Cole Palmer, Chelsea, MID.*full name"):
        plan(fresh(1000), players=_palmers(), include=["Palmer"])
    # the full name, in any case
    assert WEB["Palmer"].id in squad(plan(include=["PALMER NAME"]).weeks[0])


def test_a_player_on_the_floors_is_a_differential() -> None:
    lookahead = 3
    saka = player(3, 3)
    saka = dataclasses.replace(
        saka,
        fixtures=[
            f if f.upcoming else f.model_copy(update={"minutes": 60})
            for f in saka.fixtures
        ],
        selected=usecases.MIN_SELECTED + 1,
        xP=usecases.MIN_XP_PER_GW * lookahead,
    )
    assert saka.mtm(3) == usecases.MIN_MTM
    assert usecases.differentials(
        [saka], None, no_news=False, backtrace=3, lookahead=lookahead
    ) == [saka]


def test_the_xp_floor_follows_the_gameweeks_left() -> None:
    saka = player(3, 1)  # one open gameweek, lookahead 3
    saka = dataclasses.replace(
        saka,
        fixtures=[
            f if f.upcoming else f.model_copy(update={"minutes": 60})
            for f in saka.fixtures
        ],
        selected=usecases.MIN_SELECTED + 1,
        xP=usecases.MIN_XP_PER_GW,
    )
    assert usecases.differentials(
        [saka], None, no_news=False, backtrace=3, lookahead=3
    ) == [saka]


def test_a_blank_does_not_shrink_the_gameweeks_xp_covers() -> None:
    both = dataclasses.replace(player(3, 2), xP=3.0, selected=usecases.MIN_SELECTED + 1)
    blank = dataclasses.replace(
        both,
        id=PlayerId(2),
        webname="Blank",
        name="Blank",
        fixtures=[f for f in both.fixtures if f.gw != 4],  # no game in gw 4
    )

    def found(players: list[Player]) -> list[Player]:
        return usecases.differentials(
            players, None, no_news=False, backtrace=3, lookahead=2
        )

    assert both.mtm(3) == usecases.MIN_MTM
    # Two gameweeks open for the league, so the floor is 4.0 for him too.
    assert found([both, blank]) == []
    assert found([blank]) == [blank]


WEB = {p.webname: p for p in POOL}
PRICE = {p.id: p.price for p in POOL}
OWN = TEAM
SELL = {pick.player: pick.selling_price for pick in OWN.picks}


def plan(
    team: CurrentTeam = OWN,
    *,
    players: Sequence[Player] = POOL,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
) -> planner.Plan:
    return usecases.plan(players, team, include=include, exclude=exclude)


def fresh(budget: int) -> CurrentTeam:
    """No squad yet, and `budget` to build one."""
    return CurrentTeam(picks=(), bank=Price(budget), free_transfers=None)


def squad(week: planner.Week) -> set[PlayerId]:
    return set(week.xi) | set(week.bench)


def bought(result: planner.Plan) -> set[PlayerId]:
    return {i for week in result.weeks for i in week.buys}


def test_plan_moves_the_team_over_the_lookahead() -> None:
    result = plan()
    first = result.weeks[0]
    assert len(result.weeks) == 3
    assert bought(result)
    assert squad(first) == (SELL.keys() - set(first.sells)) | set(first.buys)
    # sold at the selling price, not at today's price
    paid = sum(PRICE[i] for i in first.buys) - sum(SELL[i] for i in first.sells)
    assert paid <= OWN.bank


def test_plan_holds_an_included_player_in_the_first_gameweek() -> None:
    spare = next(p for p in POOL if p.id not in squad(plan().weeks[0]))
    assert spare.id in squad(plan(include=[spare.webname]).weeks[0])


def test_plan_builds_a_new_squad_within_the_budget() -> None:
    first = plan(fresh(995)).weeks[0]
    assert (len(first.buys), first.sells, first.hits) == (15, (), 0)
    assert sum(PRICE[i] for i in first.buys) <= 995
    with pytest.raises(RuntimeError):
        plan(fresh(500))


def test_a_pick_without_xp_stays_in_the_problem() -> None:
    pool = [
        dataclasses.replace(p, xP=None, xP_gw=()) if p.webname == "Botman" else p
        for p in POOL
    ]
    assert len(plan(players=pool).weeks) == 3


def test_plan_never_buys_an_excluded_player_or_team() -> None:
    name = next(p.webname for p in POOL if p.id in bought(plan()))
    assert WEB[name].id not in bought(plan(exclude=[name]))
    club = {p.id for p in POOL if p.team == WEB[name].team}
    assert not club & bought(plan(exclude=[WEB[name].team.lower()]))


def test_plan_needs_known_names_picks_and_xp() -> None:
    with pytest.raises(ValueError, match="--include 'Arsenal'"):  # a team
        plan(include=["Arsenal"])
    with pytest.raises(ValueError, match="--exclude 'Arsenl'"):
        plan(exclude=["Arsenl"])
    gone = (*OWN.picks[1:], Pick(PlayerId(999), Price(50)))
    with pytest.raises(ValueError, match="999"):
        plan(dataclasses.replace(OWN, picks=gone))
    with pytest.raises(ValueError, match="fpl update"):
        plan(players=[dataclasses.replace(p, xP=None, xP_gw=()) for p in POOL])


BY = {p.id: p for p in POOL}
PRICES = {p.id: Price(p.price) for p in POOL}
# the chips of 2025-26: two sets, the first to GW19
SEASON: list[tuple[planner.Kind, int, int]] = [
    ("wildcard", 2, 19),
    ("wildcard", 20, 38),
    ("freehit", 2, 19),
    ("bboost", 1, 19),
    ("3xc", 1, 19),
    ("freehit", 20, 38),
    ("bboost", 20, 38),
    ("3xc", 20, 38),
]


def after(*gameweeks: int) -> list[Player]:
    """POOL without the upcoming fixtures of `gameweeks`: those have been played."""
    return [
        dataclasses.replace(
            p,
            fixtures=[g for g in p.fixtures if not (g.upcoming and g.gw in gameweeks)],
        )
        for p in POOL
    ]


def test_shadow_builds_a_squad_and_then_carries_it() -> None:
    first, found = usecases.shadow(POOL, [], now=NOW, line=1800, chips=[])
    week = found.weeks[0]
    assert found == plan(fresh(1000))
    assert (first.session, first.gameweek, first.deadline) == (CURRENT_SESSION, 5, None)
    assert (first.xi, first.bench, first.captain) == (week.xi, week.bench, week.captain)
    assert (first.buys, first.written, first.line, first.free) == (
        week.buys,
        NOW,
        1800,
        1,
    )
    assert first.bank == 1000 - sum(PRICE[i] for i in week.buys)
    assert first.xp == {i: BY[i].xP_gw[0] for i in squad(week)}
    # decided again before the deadline: the same gameweek, from nothing again
    assert usecases.shadow(POOL, [first], now=NOW, line=1800, chips=[])[0] == first
    # the next gameweek starts from the logged squad
    later = after(5)
    second, onward = usecases.shadow(later, [first], now=NOW, line=1850, chips=[])
    assert onward == plan(shadow.team(first, PRICES), players=later)
    assert (second.gameweek, second.line) == (6, 1850)
    assert squad(onward.weeks[0]) == (squad(week) - set(second.sells)) | set(
        second.buys
    )


def test_a_new_shadow_squad_plays_no_chip() -> None:
    first, found = usecases.shadow(POOL, [], now=NOW, line=None, chips=SEASON)
    assert found == plan(fresh(1000))
    assert first.chip is None


def test_the_shadow_team_plays_a_chip_once() -> None:
    first, _ = usecases.shadow(POOL, [], now=NOW, line=None, chips=[])
    # GW6 plans GW6 to GW8: the window ends in the plan, so no reserve
    season: list[tuple[planner.Kind, int, int]] = [("3xc", 1, 8)]
    second, found = usecases.shadow(after(5), [first], now=NOW, line=None, chips=season)
    assert (second.gameweek, second.chip, found.weeks[0].chip) == (6, "3xc", "3xc")
    # GW7 is in the window too, but the chip is played
    third, _ = usecases.shadow(
        after(5, 6), [first, second], now=NOW, line=None, chips=season
    )
    assert (third.gameweek, third.chip) == (7, None)


def test_shadow_refuses_after_the_deadline() -> None:
    closed = [
        dataclasses.replace(
            p,
            fixtures=[
                g.model_copy(update={"deadline": NOW}) if g.upcoming else g
                for g in p.fixtures
            ],
        )
        for p in POOL
    ]
    with pytest.raises(ValueError, match="deadline"):
        usecases.shadow(closed, [], now=NOW, line=None, chips=[])
    before = NOW - dt.timedelta(seconds=1)
    shadowed = usecases.shadow(closed, [], now=before, line=None, chips=[])
    assert shadowed[0].deadline == NOW


def test_scores_finished_gameweeks_by_the_real_rules() -> None:
    first, _ = usecases.shadow(POOL, [], now=NOW, line=1800, chips=[])
    idle, twice = first.captain, first.vice  # he did not play; he played a double
    games = [
        g.model_copy(
            update={
                "upcoming": False,
                "minutes": 0 if p.id == idle else 90,
                "points": 0 if p.id == idle else 3,
            }
        )
        for p in POOL
        for g in p.fixtures
        if g.upcoming and g.gw == 5
    ]
    second = next(g for g in games if g.player_id == twice)
    games.append(second.model_copy(update={"points": 2, "fixture": 999}))
    points = {p.id: 0 if p.id == idle else 3 for p in POOL} | {twice: 5}
    minutes = {p.id: 0 if p.id == idle else 90 for p in POOL} | {twice: 180}
    row = usecases.Scored(
        gameweek=5,
        points=shadow.score(
            first,
            points=points,
            minutes=minutes,
            position={p.id: p.position for p in POOL},
        ),
        expected=first.expected,
        average=50,
        line=None,
    )
    assert usecases.scores([first], games, {5: 50}) == [row]
    assert usecases.scores([first], games, {4: 50}) == []  # not finished
    after = first.model_copy(update={"gameweek": 6, "line": 1850})
    assert usecases.scores([first, after], games, {5: 50}) == [
        dataclasses.replace(row, line=50)
    ]
    old = first.model_copy(update={"session": "2024-25"})
    assert usecases.scores([old], games, {5: 50}) == []
