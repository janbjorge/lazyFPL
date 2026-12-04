"""Phase 5 horizon (T5.1): the shipped planner on six gameweeks of forecast
"far" against the shipped three-week plan on "rule", as PROTOCOL.md A10 and
A11 fix it.

Every seed from 0 to PATHS - 1 is one path: season.play() of
the scoreboard's gameweeks with shipped.pick, no chips, under
scoreboard.RULES with scoreboard.NOISE. The three-week plan plays forecast
"rule" with no decay; the six-week plan plays forecast "far" once per decay
of DECAYS, week t of its plan counting decay ** t. The replays of a seed are
paired. A season is scored at the decay of choose(), which leaves it out.
A10 passes when, over all gameweeks with each season at its decay, the mean
paired difference six weeks - three weeks per gameweek is GATE or more on
the yardstick "flags" and not negative in realised points. One run: the
code is fixed before it.

season.play() starts every season from a new squad, and draws the noise of
its first squad from the seed and the season alone: a season's part of a
path does not depend on the other seasons, so a path is replayed whole.

Run from the repo root, after research.pipeline.export. One six-week path
took about 27 minutes with six of them running at once, before plan() dropped
needless players; A11 runs six such paths (two decays, three seeds):

    uv run --locked python -m research.pipeline.horizon
"""

from __future__ import annotations

import functools
import math
import multiprocessing
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

import pydantic

from research.pipeline import scoreboard, season, shipped, weeks

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from research.pipeline.season import Played
    from research.pipeline.weeks import Week

RESULT = scoreboard.ROOT / "research/results/horizon.json"
DECAYS = (0.84, 1.0)  # of the six-week plan; PROTOCOL.md A11
PATHS = 3  # A11: the six six-week paths run at once
WORKERS = 6  # processes, so that the machine stays usable
GATE = 1.0  # points per gameweek on the yardstick "flags"


class Line(pydantic.BaseModel, frozen=True):
    season: str  # "all": every replayed gameweek
    gameweeks: int
    decay: float | None  # of the six-week plan; None: each season at its own
    # each pair: the mean over the paths of six weeks - three weeks per
    # gameweek, paired by seed, and its standard error
    points: float  # realised points, hits taken off: Played.points
    points_se: float
    flags: float  # the picks valued by forecast "flags": Played.valued["flags"]
    flags_se: float
    rule: float  # the same by forecast "rule"
    rule_se: float
    base: float  # the same by forecast "base"
    base_se: float
    hits_three: float  # hits per gameweek of the three-week plan, mean over paths
    hits_six: float  # the same of the six-week plan


class Result(pydantic.BaseModel, frozen=True):
    lines: tuple[Line, ...]  # by season in replay order at its choose() decay, "all"
    decays: tuple[Line, ...]  # over all gameweeks at each decay: in-sample, reported
    passes: bool  # A10: "all" of lines has flags >= GATE and points >= 0


def run(weeks: Sequence[Week], *, paths: int = PATHS, workers: int = WORKERS) -> Result:
    """report() of season.play() on `weeks` (in time order) with shipped.pick
    under scoreboard.RULES with scoreboard.NOISE, seeds 0 to paths - 1: the
    six-week plan on "far" at each decay of DECAYS, and the three-week plan
    on "rule" at decay 1.0. One path per process, `workers` at a time."""
    # the slow six-week paths first, so that no long one starts last
    arms = [*(("far", decay) for decay in DECAYS), ("rule", 1.0)]
    jobs = [(weeks, *arm, seed) for arm in arms for seed in range(paths)]
    # spawn on every platform: a forked child can hang on the solver's threads
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        replays = []
        for replay in pool.map(_replay, jobs):  # in job order
            replays.append(replay)
            sys.stderr.write(f"{len(replays)} of {len(jobs)} paths done\n")
    six = {
        decay: replays[index * paths : (index + 1) * paths]
        for index, decay in enumerate(DECAYS)
    }
    return report(replays[-paths:], six)


def choose(six: Mapping[float, Sequence[Sequence[Played]]], season: str) -> float:
    """The decay whose six-week replays score the most realised points in the
    seasons other than `season`, summed over the paths; the first decay of
    `six` on a tie."""
    return max(
        six,
        key=lambda decay: sum(
            one.points for path in six[decay] for one in path if one.season != season
        ),
    )


def report(
    three: Sequence[Sequence[Played]], six: Mapping[float, Sequence[Sequence[Played]]]
) -> Result:
    """A Line per season at its choose() decay, one over all gameweeks with
    each season at its decay, and one over all gameweeks per decay.

    three[seed] and six[decay][seed] are the replays of one path by the
    three-week plan and by the six-week plan at that decay: the same
    gameweeks in the same order.
    """
    names = list(dict.fromkeys(one.season for one in three[0]))
    chosen = {name: choose(six, name) for name in names}
    lines = [
        _line(name, chosen[name], _part(three, name), _part(six[chosen[name]], name))
        for name in names
    ]
    own = [
        [one for name in names for one in six[chosen[name]][seed] if one.season == name]
        for seed in range(len(three))
    ]
    lines.append(_line("all", None, three, own))
    return Result(
        lines=tuple(lines),
        decays=tuple(_line("all", decay, three, six[decay]) for decay in six),
        passes=lines[-1].flags >= GATE and lines[-1].points >= 0,
    )


def _part(replays: Sequence[Sequence[Played]], name: str) -> list[list[Played]]:
    """The gameweeks of season `name` in each of `replays`."""
    return [[one for one in path if one.season == name] for path in replays]


def _line(
    name: str,
    decay: float | None,
    three: Sequence[Sequence[Played]],
    six: Sequence[Sequence[Played]],
) -> Line:
    """The Line of report() for the paired replays three and six."""
    gameweeks = len(three[0])

    def paired(value: Callable[[Played], float]) -> tuple[float, float]:
        """The mean over the paths of six - three per gameweek of `value`, and
        its standard error; 0 with one path."""
        differences = [
            (sum(map(value, mine)) - sum(map(value, other))) / gameweeks
            for other, mine in zip(three, six, strict=True)
        ]
        n = len(differences)
        se = statistics.stdev(differences) / math.sqrt(n) if n > 1 else 0.0
        return statistics.fmean(differences), se

    points, points_se = paired(lambda one: one.points)
    flags, flags_se = paired(lambda one: one.valued["flags"])
    rule, rule_se = paired(lambda one: one.valued["rule"])
    base, base_se = paired(lambda one: one.valued["base"])
    return Line(
        season=name,
        gameweeks=gameweeks,
        decay=decay,
        points=points,
        points_se=points_se,
        flags=flags,
        flags_se=flags_se,
        rule=rule,
        rule_se=rule_se,
        base=base,
        base_se=base_se,
        hits_three=statistics.fmean(sum(one.hits for one in p) for p in three)
        / gameweeks,
        hits_six=statistics.fmean(sum(one.hits for one in p) for p in six) / gameweeks,
    )


def _replay(job: tuple[Sequence[Week], str, float, int]) -> list[Played]:
    """One path of run(), a module-level function so that a process can run it."""
    weeks, forecast, decay, seed = job
    return season.play(
        weeks,
        rules=scoreboard.RULES,
        policy=functools.partial(shipped.pick, decay=decay),
        forecast=forecast,
        noise=scoreboard.NOISE,
        seed=seed,
    )


def main() -> None:
    """run() on the scoreboard's gameweeks: weeks.DEV and the weeks.RULECHANGE
    season up to its last gameweek. Writes RESULT; prints a line per Line and
    the A10 verdict."""
    name, last = weeks.RULECHANGE
    replayed = [
        week
        for week in weeks.load(weeks.OUT)
        if week.season in weeks.DEV or (week.season == name and week.gameweek <= last)
    ]
    result = run(replayed)
    RESULT.write_text(result.model_dump_json(indent=2))
    sys.stdout.write("each season at the decay chosen in the other seasons:\n")
    for one in result.lines:
        _write(one)
    sys.stdout.write("in-sample, every season at one decay (reported only):\n")
    for one in result.decays:
        _write(one)
    verdict = "pass" if result.passes else "fail"
    sys.stdout.write(
        f"A10: {verdict} (over all gameweeks, flags must be {GATE} or more and"
        " points must not be negative)\n"
    )


def _write(one: Line) -> None:
    """Print one Line of main()."""
    decay = "own" if one.decay is None else f"{one.decay}"
    sys.stdout.write(
        f"{one.season}  decay {decay}  {one.gameweeks} gameweeks"
        "  six - three weeks per gameweek:"
        f"  points {one.points:+.3f} (SE {one.points_se:.3f})"
        f"  flags {one.flags:+.3f} (SE {one.flags_se:.3f})"
        f"  rule {one.rule:+.3f} (SE {one.rule_se:.3f})"
        f"  base {one.base:+.3f} (SE {one.base_se:.3f})"
        f"  hits per gameweek: three {one.hits_three:.3f}, six {one.hits_six:.3f}\n"
    )


if __name__ == "__main__":
    main()
