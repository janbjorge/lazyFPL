"""Phase 2 scoreboard: each policy's season totals against the top-1% line.

Run from the repo root, after research.pipeline.export (about 7 minutes on 10 cores):

    uv run python -m research.pipeline.scoreboard

shortcut: no chips in the replay, and the lines are those of real managers,
who play them. Phase 4 adds the chips.
"""

from __future__ import annotations

import functools
import lzma
import math
import multiprocessing
import os
import pathlib
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

import pydantic
from scipy import stats

from research.pipeline import season, shipped, tool, weeks

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from research.pipeline.season import Played, Policy
    from research.pipeline.weeks import Week

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULT = ROOT / "research/results/scoreboard.json"
LINES = ROOT / "research/results/ranklines.json"
SNAPSHOTS = ROOT / ".cache/model_eval/fplcache"
PATHS = 16
NOISE = 0.3  # sd of the noise on the first squad's xP, PLAN.md section 3
RULES = season.Rules(real_prices=True, bank=True, hits=True)
POLICIES: Mapping[str, Policy] = {
    "tool": tool.pick,
    "milp": season.solve,
    "planner": shipped.pick,
}
SEASON = 38  # gameweeks in a season


class Path(pydantic.BaseModel, frozen=True):
    seed: int
    total: float  # points over the replayed gameweeks
    average: float  # edge to the average manager, see row()
    line: float  # edge to the line: total minus Row.line
    base: float  # the picks valued by forecast "base": Played.valued, summed
    flags: float  # the same by forecast "flags"


class Row(pydantic.BaseModel, frozen=True):
    policy: str
    season: str
    gameweeks: int  # replayed
    share: float  # the part of the season that was replayed: 1, or 19 / 38
    line: float  # the top-1% line of the season, times share
    paths: tuple[Path, ...]
    total: float  # mean of Path.total
    edge: float  # mean of Path.line
    sd: float  # of Path.total over the paths; 0 with one path
    above: float  # share of the paths with Path.line above 0


class Overall(pydantic.BaseModel, frozen=True):
    policy: str
    edge: float  # mean over the seasons of the edge per whole season
    low: float  # the 95% interval of that mean
    high: float
    needed: float  # the mean edge that the target asks for, see overall()


class Scoreboard(pydantic.BaseModel, frozen=True):
    rows: tuple[Row, ...]
    overall: tuple[Overall, ...]


class _Top1(pydantic.BaseModel, frozen=True):
    points: float


class _Season(pydantic.BaseModel, frozen=True):
    name: str  # "2024/25"
    top1: _Top1


class _Lines(pydantic.BaseModel, frozen=True):
    seasons: tuple[_Season, ...]


class _Event(pydantic.BaseModel, frozen=True):
    id: int
    average_entry_score: float
    finished: bool


class _Static(pydantic.BaseModel, frozen=True):
    events: tuple[_Event, ...]


def lines(path: pathlib.Path) -> dict[str, float]:
    """Season ("2024-25") -> the points of its top-1% line.

    From the report of research.pipeline.rankreport at `path`: top1.points
    of every season, whose name it writes as "2024/25".
    """
    report = _Lines.model_validate_json(path.read_text())
    return {one.name.replace("/", "-"): one.top1.points for one in report.seasons}


def averages(path: pathlib.Path) -> dict[int, float]:
    """Gameweek -> the average manager's score, from one fplcache snapshot.

    `path` is an xz file of the game's bootstrap-static: average_entry_score
    of every event that is finished.
    """
    static = _Static.model_validate_json(lzma.decompress(path.read_bytes()))
    return {e.id: e.average_entry_score for e in static.events if e.finished}


def row(
    policy: str,
    name: str,
    replays: Sequence[Sequence[Played]],
    *,
    line: float,
    share: float,
    average: Mapping[int, float],
) -> Row:
    """One policy in one season: a Path per replay, and their summary.

    replays[seed] is that seed's replay of the season `name`. `line` is
    already scaled by `share`. Path.average counts only the gameweeks in
    `average`: the points scored in them minus the average manager's.
    """
    paths = tuple(
        Path(
            seed=seed,
            total=sum(one.points for one in replay),
            average=sum(
                one.points - average[one.gameweek]
                for one in replay
                if one.gameweek in average
            ),
            line=sum(one.points for one in replay) - line,
            base=sum(one.valued["base"] for one in replay),
            flags=sum(one.valued["flags"] for one in replay),
        )
        for seed, replay in enumerate(replays)
    )
    totals = [path.total for path in paths]
    return Row(
        policy=policy,
        season=name,
        gameweeks=len(replays[0]),
        share=share,
        line=line,
        paths=paths,
        total=statistics.fmean(totals),
        edge=statistics.fmean(path.line for path in paths),
        sd=statistics.stdev(totals) if len(totals) > 1 else 0.0,
        above=statistics.fmean(path.line > 0 for path in paths),
    )


def overall(policy: str, rows: Sequence[Row]) -> Overall:
    """One policy over its seasons (at least two rows).

    A row counts as its edge per whole season, Row.edge / Row.share. edge is
    their mean; low and high are the 95% t interval of that mean, with one
    degree of freedom less than there are rows.

    needed is the mean edge at which one season ends above the line with a
    chance of 95%, a season's edge taken as normal: the normal 95% point
    times the square root of (the variance of the edges per whole season,
    plus the mean over the rows of Row.sd squared / Row.share).
    """
    edges = [one.edge / one.share for one in rows]
    mean = statistics.fmean(edges)
    half = float(stats.t.ppf(0.975, len(edges) - 1)) * statistics.stdev(edges)
    half /= math.sqrt(len(edges))
    within = statistics.fmean(one.sd**2 / one.share for one in rows)
    return Overall(
        policy=policy,
        edge=mean,
        low=mean - half,
        high=mean + half,
        needed=float(stats.norm.ppf(0.95))
        * math.sqrt(statistics.variance(edges) + within),
    )


def run(
    weeks: Sequence[Week],
    *,
    lines: Mapping[str, float],
    averages: Mapping[str, Mapping[int, float]],
    paths: int = PATHS,
    workers: int = 1,
) -> Scoreboard:
    """Every policy of POLICIES on `weeks`: a Row per season, then an Overall.

    A path is season.play() under RULES on forecast "base" with noise NOISE
    and seed 0, 1, ..., paths - 1. Rows come policy by policy, in the order
    of POLICIES and of the seasons in `weeks`. share is 1, but the last
    gameweek of weeks.RULECHANGE / SEASON for its season.

    The paths are independent: with workers > 1 they are replayed in that
    many processes, and the result is the same as with 1.
    """
    names = list(dict.fromkeys(week.season for week in weeks))
    picks = [pick for pick in POLICIES.values() for _ in range(paths)]
    seeds = [seed for _ in POLICIES for seed in range(paths)]
    replay = functools.partial(_replay, weeks)
    if workers > 1:
        # spawn on every platform: a forked child can hang on the solver's threads
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            replays = list(pool.map(replay, picks, seeds))
    else:
        replays = list(map(replay, picks, seeds))
    rows: list[Row] = []
    for index, policy in enumerate(POLICIES):
        played = replays[index * paths : (index + 1) * paths]
        for name in names:
            part = share(name)
            rows.append(
                row(
                    policy,
                    name,
                    [[one for one in path if one.season == name] for path in played],
                    line=lines[name] * part,
                    share=part,
                    average=averages[name],
                )
            )
    return Scoreboard(
        rows=tuple(rows),
        overall=tuple(
            overall(policy, [one for one in rows if one.policy == policy])
            for policy in POLICIES
        ),
    )


def _replay(weeks: Sequence[Week], policy: Policy, seed: int) -> list[Played]:
    """One path of run(), a module-level function so that a process can run it."""
    return season.play(weeks, rules=RULES, policy=policy, noise=NOISE, seed=seed)


def share(name: str) -> float:
    """The part of season `name` that the scoreboard replays: the last gameweek
    of weeks.RULECHANGE / SEASON for that season, 1.0 for any other."""
    last, gameweek = weeks.RULECHANGE
    return gameweek / SEASON if name == last else 1.0


def main() -> None:
    """Replay weeks.DEV and the weeks.RULECHANGE season, write RESULT, print.

    Lines: lines(LINES). Averages: for a season of weeks.DEV the snapshot
    SNAPSHOTS / season / "season_end.json.xz"; for the weeks.RULECHANGE
    season the snapshot of its last gameweek, "gwNN.json.xz", and no later
    file: the rest of that season is the holdout.

    Prints one line per Row: policy, season, gameweeks, mean total, mean
    edge to the line, sd over paths, share of paths above the line, mean
    edge to the average manager, mean value on "base" and on "flags". Then
    one line per Overall: the mean edge with its interval, and the edge the
    target needs. The paths are replayed in one process per core.
    """
    name, last = weeks.RULECHANGE
    replayed = [
        week
        for week in weeks.load(weeks.OUT)
        if week.season in weeks.DEV or (week.season == name and week.gameweek <= last)
    ]
    snapshots = {one: SNAPSHOTS / one / "season_end.json.xz" for one in weeks.DEV}
    snapshots[name] = SNAPSHOTS / name / f"gw{last:02d}.json.xz"
    result = run(
        replayed,
        lines=lines(LINES),
        averages={one: averages(path) for one, path in snapshots.items()},
        workers=os.process_cpu_count() or 1,
    )
    RESULT.write_text(result.model_dump_json(indent=2))
    write = sys.stdout.write
    for one in result.rows:
        average = statistics.fmean(path.average for path in one.paths)
        base = statistics.fmean(path.base for path in one.paths)
        flags = statistics.fmean(path.flags for path in one.paths)
        write(
            f"{one.policy}  {one.season}  {one.gameweeks} gameweeks"
            f"  total {one.total:.1f}  edge to line {one.edge:+.1f}  sd {one.sd:.1f}"
            f"  above {one.above:.2f}  edge to average {average:+.1f}"
            f"  base {base:.1f}  flags {flags:.1f}\n"
        )
    for one in result.overall:
        write(
            f"{one.policy}  edge per season {one.edge:+.1f}"
            f" (95% {one.low:+.1f} to {one.high:+.1f}), needed {one.needed:+.1f}\n"
        )


if __name__ == "__main__":
    main()
