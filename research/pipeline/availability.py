"""Phase 7 availability rule (T7.1): the shipped planner on forecast "rule"
against the same planner on "base", as PROTOCOL.md A9 fixes it.

Every seed of the scoreboard (0 to scoreboard.PATHS - 1) is one path:
season.play() of the scoreboard's gameweeks with shipped.pick, no chips,
under scoreboard.RULES with scoreboard.NOISE, once on each forecast of
FORECASTS. The two replays of a seed are paired. A9 passes when the mean
paired difference rule - base per gameweek is not negative in realised
points and not negative on the yardstick "flags". One run: the code is fixed
before it.

Run from the repo root, after research.pipeline.export (about 15 minutes in
WORKERS processes: one path took 140 s alone):

    uv run --locked python -m research.pipeline.availability
"""

from __future__ import annotations

import math
import multiprocessing
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

import pydantic

from research.pipeline import scoreboard, season, shipped, weeks

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from research.pipeline.season import Played
    from research.pipeline.weeks import Week

RESULT = scoreboard.ROOT / "research/results/availability.json"
FORECASTS = ("base", "rule")  # the planner's forecast: the shipped one, then A9's
WORKERS = 6  # processes, so that the machine stays usable


class Line(pydantic.BaseModel, frozen=True):
    season: str  # "all": every replayed gameweek
    gameweeks: int
    # each pair: the mean over the paths of rule - base per gameweek, paired by
    # seed, and its standard error
    points: float  # realised points, hits taken off: Played.points
    points_se: float
    base: float  # the picks valued by forecast "base": Played.valued["base"]
    base_se: float
    flags: float  # the same by forecast "flags"
    flags_se: float
    hits_base: float  # hits per gameweek on "base", mean over the paths
    hits_rule: float  # the same on "rule"


class Result(pydantic.BaseModel, frozen=True):
    lines: tuple[Line, ...]  # by season in replay order, then "all"
    passes: bool  # A9: points and flags of "all" are not negative


def run(
    weeks: Sequence[Week], *, paths: int = scoreboard.PATHS, workers: int = WORKERS
) -> Result:
    """report() of season.play() on `weeks` (in time order) with shipped.pick
    under scoreboard.RULES with scoreboard.NOISE, seeds 0 to paths - 1, on
    each forecast of FORECASTS; one path per process, `workers` at a time."""
    jobs = [(weeks, forecast, seed) for forecast in FORECASTS for seed in range(paths)]
    # spawn on every platform: a forked child can hang on the solver's threads
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        replays = list(pool.map(_replay, jobs))
    return report(replays[:paths], replays[paths:])


def report(
    base: Sequence[Sequence[Played]], rule: Sequence[Sequence[Played]]
) -> Result:
    """A Line per season of the replays, then one over all their gameweeks.

    base[seed] and rule[seed] are the replays of one path on "base" and on
    "rule": the same gameweeks in the same order.
    """
    lines = [
        _line(
            name,
            [[one for one in path if one.season == name] for path in base],
            [[one for one in path if one.season == name] for path in rule],
        )
        for name in dict.fromkeys(one.season for one in base[0])
    ]
    lines.append(_line("all", base, rule))
    return Result(
        lines=tuple(lines), passes=lines[-1].points >= 0 and lines[-1].flags >= 0
    )


def _line(
    name: str, base: Sequence[Sequence[Played]], rule: Sequence[Sequence[Played]]
) -> Line:
    """The Line of report() for the replays base and rule of season `name`."""
    gameweeks = len(base[0])

    def paired(value: Callable[[Played], float]) -> tuple[float, float]:
        """The mean over the paths of rule - base per gameweek of `value`, and
        its standard error; 0 with one path."""
        differences = [
            (sum(map(value, mine)) - sum(map(value, other))) / gameweeks
            for other, mine in zip(base, rule, strict=True)
        ]
        n = len(differences)
        se = statistics.stdev(differences) / math.sqrt(n) if n > 1 else 0.0
        return statistics.fmean(differences), se

    points, points_se = paired(lambda one: one.points)
    valued, valued_se = paired(lambda one: one.valued["base"])
    flags, flags_se = paired(lambda one: one.valued["flags"])
    return Line(
        season=name,
        gameweeks=gameweeks,
        points=points,
        points_se=points_se,
        base=valued,
        base_se=valued_se,
        flags=flags,
        flags_se=flags_se,
        hits_base=statistics.fmean(sum(one.hits for one in p) for p in base)
        / gameweeks,
        hits_rule=statistics.fmean(sum(one.hits for one in p) for p in rule)
        / gameweeks,
    )


def _replay(job: tuple[Sequence[Week], str, int]) -> list[Played]:
    """One path of run(), a module-level function so that a process can run it."""
    weeks, forecast, seed = job
    return season.play(
        weeks,
        rules=scoreboard.RULES,
        policy=shipped.pick,
        forecast=forecast,
        noise=scoreboard.NOISE,
        seed=seed,
    )


def main() -> None:
    """run() on the scoreboard's gameweeks: weeks.DEV and the weeks.RULECHANGE
    season up to its last gameweek. Writes RESULT; prints a line per Line and
    the A9 verdict."""
    name, last = weeks.RULECHANGE
    replayed = [
        week
        for week in weeks.load(weeks.OUT)
        if week.season in weeks.DEV or (week.season == name and week.gameweek <= last)
    ]
    result = run(replayed)
    RESULT.write_text(result.model_dump_json(indent=2))
    for one in result.lines:
        sys.stdout.write(
            f"{one.season}  {one.gameweeks} gameweeks  rule - base per gameweek:"
            f"  points {one.points:+.3f} (SE {one.points_se:.3f})"
            f"  base {one.base:+.3f} (SE {one.base_se:.3f})"
            f"  flags {one.flags:+.3f} (SE {one.flags_se:.3f})"
            f"  hits per gameweek: base {one.hits_base:.3f}, rule {one.hits_rule:.3f}\n"
        )
    verdict = "pass" if result.passes else "fail"
    sys.stdout.write(
        f"A9: {verdict} (over all gameweeks, points and flags must not be negative)\n"
    )


if __name__ == "__main__":
    main()
