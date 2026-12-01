from __future__ import annotations

import itertools
import statistics
from typing import Sequence

import pytest

from lazyfpl.domain import prediction
from lazyfpl.domain.models import Summary
from lazyfpl.domain.prediction import Window
from tests.factories import game, player


def featurizer() -> prediction.Featurizer:
    return prediction.Featurizer.from_games(
        [game(i) for i in range(10)] + [game(10, team="Chelsea")]
    )


def test_features_one_hot_the_opponent() -> None:
    features = featurizer()(game(0))
    assert len(features) == 2 + 2 + 2  # home, minutes, 2 teams, strength, points
    assert features[2:4] == (0.0, 1.0)  # teams sorted: Arsenal, Chelsea


def test_samples_need_backtrace_plus_one_played_games() -> None:
    with pytest.raises(ValueError):
        list(prediction.samples(player(3, 1).fixtures, featurizer(), 1, backtrace=3))


def test_samples_upsample_recent_games() -> None:
    pairs = prediction.samples(player(10, 1).fixtures, featurizer(), 16, backtrace=3)
    repeats = [len(list(g)) for _, g in itertools.groupby(pairs, key=id)]
    assert len(repeats) == 10 - 3  # one window per target game
    assert repeats == sorted(repeats)  # newer targets weigh more
    assert repeats[-1] == 16  # the newest target is repeated `upsample` times


def test_rollout_feeds_predictions_back_without_touching_fixtures() -> None:
    seen: list[Window] = []

    def predict(windows: Sequence[Window]) -> list[float]:
        seen.append(windows[0])
        return [7.0]

    subject = player(5, 3)
    tp = subject.tp()
    featurize = featurizer()

    expected = prediction.expected_points(subject, predict, featurize, 3, 3)

    assert expected == [7.0, 7.0, 7.0]
    # The guess for the first upcoming game is the newest context of the second.
    minutes = int(subject.mtm(3))
    assert seen[1][-1] == featurize(game(5, points=7, minutes=minutes))
    # Regression: the rollout used to write guesses into the shared Game objects,
    # inflating TP.
    assert subject.tp() == tp
    assert all(f.points is None for f in subject.fixtures if f.upcoming)


def test_backtest_windows_the_last_played_games() -> None:
    def predict(windows: Sequence[Window]) -> list[float]:
        return [1.0] * len(windows)

    outcomes = prediction.backtest(player(12, 1), predict, featurizer(), 3)
    assert [o.target for o in outcomes] == [float(n % 5) for n in range(5, 12)]


def test_unit_variance_normalization_scales_by_std() -> None:
    values = [0, 90, 90, 45, 0]
    s = Summary.fromiter(values)
    normalized = [s.unit_variance_normalization(v) for v in values]
    assert statistics.stdev(normalized) == pytest.approx(1.0)
