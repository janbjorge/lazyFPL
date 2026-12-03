from __future__ import annotations

import pytest

from research.pipeline import rankreport
from research.pipeline.ranklines import Chip, History, Past, Week
from research.pipeline.rankreport import Line, Now, Repeat

A, B = "2024/25", "2025/26"


def past(season: str, rank: int, points: int, percentage: float = 50) -> Past:
    return Past(
        season_name=season, total_points=points, rank=rank, rank_percentage=percentage
    )


def week(event: int, points: int, rank: int, cost: int = 0, bench: int = 0) -> Week:
    return Week(
        event=event,
        points=points,
        total_points=points,
        overall_rank=rank,
        percentile_rank=None,
        bank=0,
        value=1000,
        event_transfers=0,
        event_transfers_cost=cost,
        points_on_bench=bench,
    )


def history(*rows: Past | Week | Chip) -> History:
    return History(
        past=tuple(r for r in rows if isinstance(r, Past)),
        current=tuple(r for r in rows if isinstance(r, Week)),
        chips=tuple(r for r in rows if isinstance(r, Chip)),
    )


PAIRS = [(300, 30), (100, 50)]


def test_managers_is_the_median_estimate_from_the_lower_half() -> None:
    rows = [past(A, 500, 0, 50), past(A, 808, 0, 80), past(A, 990, 0, 99)]
    assert rankreport.managers([*rows, past(A, 10, 0, 3)]) == 1000.0
    with pytest.raises(ValueError, match="50"):
        rankreport.managers([past(A, 10, 0, 3)])


def test_line_interpolates_between_the_nearest_sampled_ranks() -> None:
    assert rankreport.line(PAIRS, 200.0) == Line(
        cut=200.0, points=40.0, inside=1, better=100, worse=300
    )
    assert rankreport.line(PAIRS, 100.0) == Line(
        cut=100.0, points=50.0, inside=1, better=100, worse=300
    )


def test_line_outside_the_sample_takes_the_nearest_side() -> None:
    assert rankreport.line(PAIRS, 50.0) == Line(
        cut=50.0, points=50.0, inside=0, better=None, worse=100
    )
    assert rankreport.line(PAIRS, 400.0) == Line(
        cut=400.0, points=30.0, inside=2, better=300, worse=None
    )


def test_falls_when_points_never_rise_with_rank() -> None:
    assert rankreport.falls([(3, 80), (1, 90), (2, 90)])
    assert not rankreport.falls([(1, 80), (2, 90)])


def test_repeat_counts_where_the_top_one_percent_finished_next() -> None:
    histories = [
        history(past(A, 5, 100), past(B, 8, 200)),
        history(past(A, 10, 90), past(B, 40, 180)),
        history(past(A, 9, 95), past(B, 500, 190)),
        history(past(A, 9, 95)),
        history(past(A, 600, 20), past(B, 3, 40)),
    ]
    result = rankreport.repeat(
        histories, season=A, following=B, sizes={A: 1000.0, B: 1000.0}
    )
    assert result.correlation == pytest.approx(1.0)
    assert result.model_copy(update={"correlation": 1.0}) == Repeat(
        season=A,
        following=B,
        sampled=3,
        top1=1,
        top5=2,
        top10=2,
        both=4,
        correlation=1.0,
    )


def test_now_describes_the_managers_in_the_top_one_percent() -> None:
    top = history(
        week(1, 60, 5, bench=4),
        week(2, 80, 1, cost=4, bench=6),
        Chip(name="3xc", time="2026-08-20T10:00:00Z", event=2),
    )
    histories = [
        top,
        history(week(1, 50, 150), week(2, 50, 200)),
        history(week(1, 99, 1)),
        history(week(1, 0, 0), week(2, 0, 0)),
    ]
    assert rankreport.now(histories) == Now(
        event=2,
        managers=1,
        weekly=(60.0, 80.0),
        hits=4.0,
        bench=10.0,
        chips={"3xc": {2: 1}},
    )


def test_report_covers_the_sampled_seasons_and_their_pairs() -> None:
    histories = [
        history(past(A, 500, 40, 50), past(B, 600, 35, 60), week(1, 40, 100)),
        history(past(A, 5, 90, 0.5), past(B, 8, 88, 0.8), week(1, 70, 1)),
    ]
    result = rankreport.report(histories)
    assert [s.name for s in result.seasons] == [A, B]
    first = result.seasons[0]
    assert (first.sampled, first.managers, first.best, first.falls) == (
        2,
        1000.0,
        90,
        True,
    )
    assert (first.top1.cut, first.top5.cut, first.top10k.cut) == (10.0, 50.0, 10000.0)
    assert [(r.season, r.following, r.sampled, r.top1) for r in result.repeats] == [
        (A, B, 1, 1)
    ]
    assert result.now.managers == 1
