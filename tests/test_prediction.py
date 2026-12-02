from __future__ import annotations

import dataclasses
import datetime

import numpy as np
import pytest

from lazyfpl.domain import prediction
from lazyfpl.domain.features import Features
from lazyfpl.domain.history import POSITION_NAMES, SEASONS, History
from lazyfpl.domain.models import Game, Player
from tests.factories import KICKOFF, league, player, unplayed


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
    cut = KICKOFF + datetime.timedelta(weeks=5)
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


@pytest.mark.parametrize(("lookahead", "fixtures"), [(1, 1), (2, 1), (3, 3), (4, 4)])
def test_expected_points_sum_the_lookahead_gameweeks(
    lookahead: int, fixtures: int
) -> None:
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
    xp = prediction.expected_points(f, squad, ones, lookahead, KICKOFF)
    assert xp == [None] + [(float(fixtures), False)] * (len(squad) - 1)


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
    xp = prediction.expected_points(f, squad, ones, 1, KICKOFF)
    assert xp == [(pytest.approx(structural), True)] + [(1.0, False)] * (len(squad) - 1)
    assert structural != 1.0  # not the model's prediction


def test_expected_points_use_features_as_of_the_first_upcoming_kickoff() -> None:
    def recorded(games: list[Game]) -> np.ndarray:
        seen = []

        def predict(x: np.ndarray) -> np.ndarray:
            seen.append(x)
            return ones(x)

        prediction.expected_points(features(games), players(games), predict, 2, KICKOFF)
        (x,) = seen
        return x

    games = league(4, upcoming=(1, 1, 1))
    # A gw 7 fixture already has a result: it kicked off after the window's first
    # kickoff, so the features must not see it.
    gw7 = min(g.fixture or 0 for g in games if g.gw == 7)
    late = [played(g) for g in games if g.fixture == gw7]
    rest = [g for g in games if g.fixture != gw7]
    np.testing.assert_array_equal(recorded(rest + late), recorded(rest))


def test_a_locked_gameweek_leaves_the_window_before_any_match_is_finished() -> None:
    # gw 5 then a double gw 6; deadlines 90 minutes before each gameweek's kickoff.
    games = [
        g.model_copy(update={"deadline": g.kickoff - datetime.timedelta(minutes=90)})
        if g.upcoming
        else g
        for g in league(4, upcoming=(1, 2))
    ]
    f, squad = features(games), players(games)
    gw5 = min(g.kickoff for g in games if g.gw == 5)
    # Past gw 5's deadline, before its first kickoff: no match is finished yet.
    now = gw5 - datetime.timedelta(minutes=30)
    assert prediction.expected_points(f, squad, ones, 1, now) == [(2.0, False)] * len(
        squad
    )
    # Its fixtures are still to play, so the walk-forward check cannot score it.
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
