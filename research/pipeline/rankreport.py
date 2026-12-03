"""Phase 1 rank lines: the points of the top-1% line per season, from the sample.

Run from the repo root, after ranklines has stored the sample:

    uv run python -m research.pipeline.rankreport
"""

from __future__ import annotations

import bisect
import collections
import itertools
import pathlib
import statistics
import sys
from typing import TYPE_CHECKING

import numpy as np
import pydantic

from research.pipeline import ranklines

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from research.pipeline.ranklines import History, Past

RESULT = pathlib.Path(__file__).resolve().parents[1] / "results/ranklines.json"
SEASONS = ("2021/22", "2022/23", "2023/24", "2024/25", "2025/26")
WINNERS = {"2023/24": 2799, "2024/25": 2810}  # winning totals, PLAN.md section 2
_TRUSTED = 50  # managers() uses only rows with rank_percentage from here up


class Line(pydantic.BaseModel, frozen=True):
    cut: float  # the rank of the line
    points: float
    inside: int  # sampled managers with rank <= cut
    better: int | None  # largest sampled rank <= cut
    worse: int | None  # smallest sampled rank > cut


class Season(pydantic.BaseModel, frozen=True):
    name: str
    sampled: int
    managers: float  # estimated, see managers()
    top1: Line
    top5: Line
    top10k: Line
    best: int  # best total in the sample
    falls: bool


class Repeat(pydantic.BaseModel, frozen=True):
    season: str
    following: str
    sampled: int  # in the top 1% of `season` and ranked in `following`
    top1: int  # of those: in the top 1% of `following`
    top5: int
    top10: int
    both: int  # sampled managers with a total in both seasons
    correlation: float  # Pearson, of their season totals


class Now(pydantic.BaseModel, frozen=True):
    event: int  # the latest gameweek in the sample
    managers: int  # sampled managers in the top 1% after `event`
    weekly: tuple[float, ...]  # their mean points in gameweek 1, 2, ..., event
    hits: float  # their mean transfer cost, summed over the season so far
    bench: float  # their mean bench points, summed over the season so far
    chips: dict[str, dict[int, int]]  # chip name -> gameweek -> managers


class Report(pydantic.BaseModel, frozen=True):
    seasons: tuple[Season, ...]
    repeats: tuple[Repeat, ...]
    now: Now


def managers(pasts: Sequence[Past]) -> float:
    """The number of managers in a season, estimated from one season's rows.

    The median of rank * 100 / rank_percentage over the rows with
    rank_percentage >= 50: the API rounds the percentage, so the rows near
    the top give a poor estimate. Raises ValueError when no row qualifies.
    """
    estimates = [
        past.rank * 100 / past.rank_percentage
        for past in pasts
        if past.rank_percentage >= _TRUSTED
    ]
    if not estimates:
        msg = f"no row with rank_percentage >= {_TRUSTED}"
        raise ValueError(msg)
    return statistics.median(estimates)


def line(pairs: Sequence[tuple[int, int]], cut: float) -> Line:
    """The points at rank `cut`, from sampled (rank, points) pairs in any order.

    Linear between the nearest sampled rank at or inside the cut (`better`)
    and the nearest outside it (`worse`). When one side has no sample, the
    points of the other side, and that side is None.
    """
    ranked = sorted(pairs)
    ranks = [rank for rank, _ in ranked]
    inside = bisect.bisect_right(ranks, cut)
    return Line(
        cut=cut,
        # np.interp is linear between neighbours and holds the end value outside
        points=float(np.interp(cut, ranks, [points for _, points in ranked])),
        inside=inside,
        better=ranks[inside - 1] if inside else None,
        worse=ranks[inside] if inside < len(ranks) else None,
    )


def falls(pairs: Sequence[tuple[int, int]]) -> bool:
    """True when points never rise as rank rises, over (rank, points) pairs."""
    ranked = sorted(pairs, key=lambda pair: (pair[0], -pair[1]))
    return all(a >= b for (_, a), (_, b) in itertools.pairwise(ranked))


def season(name: str, histories: Sequence[History]) -> Season:
    """One season's lines: top 1% and top 5% of managers(), and rank 10,000."""
    pasts = [
        past
        for history in histories
        for past in history.past
        if past.season_name == name
    ]
    size = managers(pasts)
    pairs = [(past.rank, past.total_points) for past in pasts]
    return Season(
        name=name,
        sampled=len(pasts),
        managers=size,
        top1=line(pairs, size / 100),
        top5=line(pairs, size * 5 / 100),
        top10k=line(pairs, 10_000.0),
        best=max(points for _, points in pairs),
        falls=falls(pairs),
    )


def repeat(
    histories: Sequence[History],
    *,
    season: str,
    following: str,
    sizes: Mapping[str, float],
) -> Repeat:
    """Where the top 1% of `season` finished in `following`.

    Top x% of a season means rank <= x% of sizes[that season]. A manager
    without a row for `following` is left out of every count.
    """
    rows = [{past.season_name: past for past in history.past} for history in histories]
    both = [
        (row[season], row[following])
        for row in rows
        if season in row and following in row
    ]
    top = [later.rank for earlier, later in both if earlier.rank <= sizes[season] / 100]
    one = sizes[following] / 100
    return Repeat(
        season=season,
        following=following,
        sampled=len(top),
        top1=sum(rank <= one for rank in top),
        top5=sum(rank <= 5 * one for rank in top),
        top10=sum(rank <= 10 * one for rank in top),
        both=len(both),
        correlation=statistics.correlation(
            [earlier.total_points for earlier, _ in both],
            [later.total_points for _, later in both],
        ),
    )


def now(histories: Sequence[History]) -> Now:
    """This season's top 1% of the sample, as they stand after the latest gameweek.

    In: a manager whose last week is the latest gameweek in the sample and
    whose overall_rank is from 1 to 1% of the largest overall_rank in those
    last weeks (the API sends 0 for a manager with no rank).
    """
    # shortcut: the largest sampled rank stands in for total_players, store
    # total_players with the sample if the 1% cut must be exact.
    event = max(history.current[-1].event for history in histories if history.current)
    standing = [
        (history, history.current[-1].overall_rank or 0)
        for history in histories
        if history.current and history.current[-1].event == event
    ]
    cut = max(rank for _, rank in standing) / 100
    top = [history for history, rank in standing if 0 < rank <= cut]
    counts = collections.Counter(
        (chip.name, chip.event) for history in top for chip in history.chips
    )
    chips: dict[str, dict[int, int]] = {}
    for (name, gameweek), played in sorted(counts.items()):
        chips.setdefault(name, {})[gameweek] = played
    return Now(
        event=event,
        managers=len(top),
        weekly=tuple(
            statistics.fmean(
                week.points
                for history in top
                for week in history.current
                if week.event == gameweek
            )
            for gameweek in range(1, event + 1)
        ),
        hits=statistics.fmean(
            sum(week.event_transfers_cost for week in history.current)
            for history in top
        ),
        bench=statistics.fmean(
            sum(week.points_on_bench for week in history.current) for history in top
        ),
        chips=chips,
    )


def report(histories: Sequence[History]) -> Report:
    """Each season of SEASONS in the sample, each consecutive pair of them, and now."""
    names = [
        name
        for name in SEASONS
        if any(
            past.season_name == name for history in histories for past in history.past
        )
    ]
    seasons = tuple(season(name, histories) for name in names)
    sizes = {one.name: one.managers for one in seasons}
    return Report(
        seasons=seasons,
        repeats=tuple(
            repeat(histories, season=first, following=second, sizes=sizes)
            for first, second in itertools.pairwise(names)
            if int(second[:4]) == int(first[:4]) + 1
        ),
        now=now(histories),
    )


def main() -> None:
    """Load the sample, write the report to RESULT, print a table and the checks.

    Checks: `falls` holds in every season; no season's `best` is above its
    WINNERS total. Exits with status 1 when a check fails.
    """
    result = report(ranklines.load(ranklines.OUT))
    RESULT.write_text(result.model_dump_json(indent=2))
    write = sys.stdout.write
    for one in result.seasons:
        marks = (("1%", one.top1), ("5%", one.top5), ("10k", one.top10k))
        lines = "  ".join(
            f"{label} {mark.points:.1f} ({mark.inside} in, {mark.better}..{mark.worse})"
            for label, mark in marks
        )
        write(
            f"{one.name}  sampled {one.sampled}  managers {one.managers:.0f}  {lines}\n"
        )
    for pair in result.repeats:
        write(
            f"{pair.season} to {pair.following}: {pair.sampled} top 1% ranked next,"
            f" {pair.top1} top 1%, {pair.top5} top 5%, {pair.top10} top 10%;"
            f" r {pair.correlation:.2f} over {pair.both}\n"
        )
    current = result.now
    weekly = " ".join(f"{points:.1f}" for points in current.weekly)
    write(
        f"now GW{current.event}: {current.managers} in the top 1%, weekly {weekly},"
        f" hits {current.hits:.1f}, bench {current.bench:.1f}, chips {current.chips}\n"
    )
    checks = {
        f"{one.name} points fall as rank rises": one.falls for one in result.seasons
    }
    checks |= {
        f"{one.name} best {one.best} <= winner {WINNERS[one.name]}": one.best
        <= WINNERS[one.name]
        for one in result.seasons
        if one.name in WINNERS
    }
    for label, ok in checks.items():
        write(f"{'pass' if ok else 'fail'}  {label}\n")
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
