from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING

import numpy as np
import pytest

from lazyfpl.domain import prediction
from lazyfpl.domain.features import Features
from lazyfpl.domain.history import POSITION_NAMES, SEASONS, History
from research.pipeline import weeks
from tests.factories import KICKOFF, league, player, unplayed

if TYPE_CHECKING:
    from lazyfpl.domain.models import Game, Player


def features(games: list[Game]) -> Features:
    return Features(History(games))


def players(games: list[Game]) -> list[Player]:
    """One player per code, in code order, holding all his games."""
    codes = sorted({g.player_code for g in games})
    return [
        dataclasses.replace(
            player(0, 0), code=c, fixtures=[g for g in games if g.player_code == c]
        )
        for c in codes
    ]


def played(g: Game) -> Game:
    """An upcoming game with a result."""
    return g.model_copy(
        update={
            "upcoming": False,
            "minutes": 90,
            "points": 15,
            "selected": 1000,
            "team_h_score": 4,
            "team_a_score": 0,
        }
    )


def ones(x: np.ndarray) -> np.ndarray:
    return np.ones(len(x))


def constant(t: float) -> prediction.Predict:
    return lambda x: np.full(len(x), 2.0)


def test_training_set_has_a_row_per_player_fixture_after_his_first() -> None:
    games = league(6)
    x, y, t = prediction.training_set(features(games))
    later = [g for g in games if g.gw > 1]
    assert x.shape == (len(later), len(prediction.FEATURES))
    assert len(y) == len(later)
    assert set(t) == {g.kickoff.timestamp() for g in later}


def test_training_set_skips_players_out_of_their_teams_last_five_matches() -> None:
    games = league(10)
    benched = games[0].player_code
    # He appears in gw 1 only: from gw 7 on, his team's last 5 matches lack him.
    games = [
        g.model_copy(update={"minutes": 0})
        if g.player_code == benched and g.gw > 1
        else g
        for g in games
    ]
    _, y, _ = prediction.training_set(features(games))
    _, everyone, _ = prediction.training_set(features(league(10)))
    assert len(everyone) - len(y) == 4  # gws 7 to 10


def test_training_features_use_only_earlier_games() -> None:
    games = league(8)
    cut = KICKOFF + dt.timedelta(weeks=5)
    changed = [
        g.model_copy(
            update={"points": 20, "minutes": 1, "team_h_score": 5, "team_a_score": 4}
        )
        if g.kickoff >= cut
        else g
        for g in games
    ]
    x, _, t = prediction.training_set(features(games))
    x2, _, t2 = prediction.training_set(features(changed))
    assert not np.array_equal(x, x2, equal_nan=True)
    before = cut.timestamp()
    np.testing.assert_array_equal(x[t < before], x2[t2 < before])


@pytest.mark.parametrize("lookahead", [1, 2, 3, 4, 5])
def test_expected_points_are_per_gameweek_of_the_lookahead(lookahead: int) -> None:
    # gw 5, a blank gw 6, a double gw 7, gw 8
    games = league(4, upcoming=(1, 0, 2, 1))
    first = games[0].player_code
    # A new signing: upcoming games only.
    signing = [
        g.model_copy(update={"player_code": 1})
        for g in games
        if g.upcoming and g.player_code == first
    ]
    squad = players(games + signing)
    f = features(games + signing)
    xp = prediction.expected_points(f, squad, ones, lookahead)
    # one per fixture; 0 for the blank and for a gameweek after the last one
    weekly = (1.0, 0.0, 2.0, 1.0, 0.0)[:lookahead]
    assert xp == [None] + [(weekly, False)] * (len(squad) - 1)


def test_a_player_out_of_the_team_gets_the_structural_estimate() -> None:
    games = league(8, upcoming=(1,))
    benched = games[0].player_code
    # He appears in gw 1 only: none of his team's last 5 matches before gw 9.
    games = [
        g.model_copy(update={"minutes": 0})
        if g.player_code == benched and 1 < g.gw < 9
        else g
        for g in games
    ]
    f, squad = features(games), players(games)
    (g,) = [g for g in games if g.upcoming and g.player_code == benched]
    p, t = np.array([f.d.pidx_of[benched]]), np.array([g.kickoff.timestamp()])
    q = {"p": p, "n": f.d.count_before(p, t), "t": t, "team": np.array([g.team_code])}
    q |= {"opp": np.array([g.opponent_code]), "home": np.array([int(g.is_home)])}
    q |= {"season": np.array([SEASONS.index(g.session)])}
    q |= {"pos": np.array([POSITION_NAMES.index(g.position)])}
    structural = max(float(f.matrix(("ts_xp",), q)[0, 0]), 0.0)
    xp = prediction.expected_points(f, squad, ones, 1)
    assert xp == [((pytest.approx(structural),), True)] + [((1.0,), False)] * (
        len(squad) - 1
    )
    assert structural != 1.0  # not the model's prediction


def test_expected_points_use_features_as_of_the_first_upcoming_kickoff() -> None:
    def recorded(games: list[Game]) -> np.ndarray:
        seen = []

        def predict(x: np.ndarray) -> np.ndarray:
            seen.append(x)
            return ones(x)

        prediction.expected_points(features(games), players(games), predict, 2)
        (x,) = seen
        return x

    games = league(4, upcoming=(1, 1, 1))
    # A gw 7 fixture already has a result: it kicked off after the window's first
    # kickoff, so the features must not see it.
    gw7 = min(g.fixture or 0 for g in games if g.gw == 7)
    late = [played(g) for g in games if g.fixture == gw7]
    rest = [g for g in games if g.fixture != gw7]
    np.testing.assert_array_equal(recorded(rest + late), recorded(rest))


def test_a_gameweek_still_to_play_is_not_finished() -> None:
    # Its fixtures are still to play, so the walk-forward check cannot score it.
    f = features(league(4, upcoming=(1, 2)))
    assert [g for _, g, _ in prediction.finished_gameweeks(f.d, 10)] == [1, 2, 3, 4]


def test_backeval_reports_the_last_finished_gameweeks() -> None:
    games = league(6)
    # gw 6 is not finished: one of its fixtures is still to play.
    playing = min(g.fixture or 0 for g in games if g.gw == 6)
    games = [unplayed(g) if g.fixture == playing else g for g in games]
    result = prediction.backeval(features(games), constant, 3)
    assert result is not None
    assert result.gameweeks == [("2024-25", 3), ("2024-25", 4), ("2024-25", 5)]
    y = np.array([g.points or 0 for g in games if g.gw in (3, 4, 5)], float)
    assert result.rows == len(y) > 0
    assert result.model.mse == pytest.approx(np.mean((2.0 - y) ** 2))


def test_backeval_needs_a_finished_gameweek() -> None:
    # One fixture of every gameweek is still to play.
    games = [unplayed(g) if (g.fixture or 0) % 2 else g for g in league(3)]
    result = prediction.backeval(features(games), constant, 3)
    assert (result.gameweeks, result.rows) == ([], 0)


def test_ties_share_the_mean_rank() -> None:
    x = np.array([3.0, 1.0, 3.0, 2.0])
    assert prediction.rank(x).tolist() == [2.5, 0.0, 2.5, 1.0]
    assert prediction.spearman(x, np.exp(x)) == pytest.approx(1.0)


def test_available_scales_xp_by_the_chance_of_playing() -> None:
    xp = (2.0, 4.0, 6.0)
    assert prediction.available(xp, 1.0) == xp
    assert prediction.available(xp, 0.0) == pytest.approx((0.0, 0.4 * 4.0, 0.5 * 6.0))
    # Past RHO, every gameweek takes its last value.
    assert prediction.available((1.0,) * 5, 0.0) == pytest.approx(
        (0.0, 0.4, 0.5, 0.5, 0.5)
    )


@pytest.mark.parametrize("chance", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_available_is_the_research_rule(chance: float) -> None:
    xp = (2.0, 4.0, 6.0)
    assert prediction.available(xp, chance) == pytest.approx(weeks.rule(xp, chance))
