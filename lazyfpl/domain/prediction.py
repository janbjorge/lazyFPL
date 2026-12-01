"""Features, training samples, the xP rollout and back-testing.

Model-agnostic: the network sits behind `Predict` (see application.ports.Regressor).
"""

from __future__ import annotations

import dataclasses
import datetime
import itertools
import math
from typing import Callable, Iterator, Sequence

import more_itertools

from lazyfpl.domain.models import Game, Player, Summary

Window = Sequence[Sequence[float]]  # backtrace games x features
Predict = Callable[[Sequence[Window]], list[float]]


@dataclasses.dataclass(frozen=True)
class Featurizer:
    points: Summary
    minutes: Summary
    teams: tuple[str, ...]

    @staticmethod
    def from_games(games: Sequence[Game]) -> Featurizer:
        return Featurizer(
            points=Summary.fromiter(g.points for g in games if g.points is not None),
            minutes=Summary.fromiter(g.minutes for g in games if g.minutes is not None),
            teams=tuple(sorted({g.team for g in games})),
        )

    def __call__(self, game: Game) -> tuple[float, ...]:
        """Normalized feature vector of a played (or rolled-out) game."""
        assert game.points is not None
        opponent = [0.0] * len(self.teams)
        opponent[self.teams.index(game.opponent)] = 1.0
        return (
            (game.is_home - 0.5) / 0.5,
            self.minutes.unit_variance_normalization(game.minutes or 0),
            *opponent,
            (game.opponent_strength - 3) / 2,
            self.points.unit_variance_normalization(game.points),
        )


def samples(
    fixtures: Sequence[Game],
    featurize: Featurizer,
    upsample: int,
    backtrace: int,
) -> Iterator[tuple[list[tuple[float, ...]], float]]:
    """(context, target) pairs: `backtrace` played games predict the next one's
    points. Recent targets are repeated up to `upsample` times."""
    played = sorted((f for f in fixtures if not f.upcoming), key=lambda x: x.kickoff)
    # time --->
    min_ko = min(f.kickoff for f in played)
    max_ko = max(f.kickoff for f in played)

    if len(played) < backtrace + 1:
        raise ValueError("Too few samples.")

    for *context, target in more_itertools.sliding_window(played, backtrace + 1):
        assert target.points is not None
        repeat = max(
            math.exp((target.kickoff - min_ko) / (max_ko - min_ko) * 2)
            / (math.e**2)
            * upsample,
            1,
        )
        yield from itertools.repeat(
            ([featurize(c) for c in context], float(target.points)),
            round(repeat),
        )


def expected_points(
    player: Player,
    predict: Predict,
    featurize: Featurizer,
    lookahead: int,
    backtrace: int,
) -> list[float]:
    """Predicted points for the next `lookahead` games; each prediction is fed
    back as context for the one after it."""
    fixtures = sorted(player.fixtures, key=lambda x: x.kickoff)
    window = [featurize(f) for f in fixtures if not f.upcoming][-backtrace:]
    minutes = int(player.mtm(backtrace))
    expected = list[float]()
    for nxt in [f for f in fixtures if f.upcoming][:lookahead]:
        (points,) = predict([window])
        expected.append(points)
        # A copy: writing the guess into the shared Game would leak into Player.tp().
        guess = nxt.model_copy(update={"points": round(points), "minutes": minutes})
        window = [*window[1:], featurize(guess)]
    return expected


@dataclasses.dataclass
class PredictionOutcome:
    predicted: float
    target: float
    kickoff: datetime.datetime


def backtest(
    player: Player,
    predict: Predict,
    featurize: Featurizer,
    backtrace: int,
    backstep: int = 10,
) -> list[PredictionOutcome]:
    """Predicts each of the player's last `backstep` played games from the
    `backtrace` games before it."""
    played = sorted(
        (f for f in player.fixtures if not f.upcoming),
        key=lambda x: x.kickoff,
    )[-backstep:]
    windows = list(more_itertools.sliding_window(played, backtrace + 1))
    if not windows:
        return []
    predicted = predict([[featurize(g) for g in w[:-1]] for w in windows])
    return [
        PredictionOutcome(
            predicted=p,
            target=float(w[-1].points or 0),
            kickoff=w[-1].kickoff,
        )
        for p, w in zip(predicted, windows)
    ]
