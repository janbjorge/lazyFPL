"""Hindsight curve: how much better must the forecast be for the shipped
planner to reach the top-1% line?

An arm per share of SHARES plays forecast "rule" mixed with the points the
players really scored (blend()); share 0.0 is the shipped forecast. Seed 0 to
PATHS - 1 is one path of an arm, paired across the arms: season.play() of the
scoreboard's gameweeks with shipped.pick, no chips, under scoreboard.RULES
with scoreboard.NOISE. Per arm: the season totals against the top-1% line,
the gain per gameweek over share 0.0, and how well its forecast correlates
with the real points. A horizon outside the replayed weeks keeps its
forecast, so the holdout never leaks in.

Run from the repo root, after research.pipeline.export; about 10 minutes in 6
processes, not yet measured:

    uv run --locked python -m research.pipeline.hindsight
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
    from collections.abc import Callable, Mapping, Sequence

    from research.pipeline.season import Played, Policy
    from research.pipeline.weeks import Player, Week

RESULT = scoreboard.ROOT / "research/results/hindsight.json"
SHARES = (0.0, 0.05, 0.1, 0.2, 0.4)  # of the real points in the forecast
PATHS = 4
WORKERS = 6  # processes, so that the machine stays usable
FORECAST = "rule"


class Arm(pydantic.BaseModel, frozen=True):
    share: float  # of the real points in forecast FORECAST, see blend()
    correlation: float  # of its forecast with the real points: correlation()
    rows: tuple[scoreboard.Row, ...]  # one per season, against its top-1% line
    edge: float  # mean over the seasons of Row.edge / Row.share
    # the mean over the paths of this arm - share 0.0 in points per gameweek,
    # paired by seed, over all gameweeks, and its standard error
    gain: float
    gain_se: float


class Result(pydantic.BaseModel, frozen=True):
    arms: tuple[Arm, ...]  # in the order of SHARES


def blend(weeks: Sequence[Week], share: float) -> list[Week]:
    """`weeks` with every player's xp[FORECAST] mixed with the real points.

    Horizon h of a week with gameweek g becomes (1 - share) x xp[FORECAST][h]
    plus share x the points of the player in the week of the same season with
    gameweek g + h: Player.points of his row there, else his points in that
    week's others, else 0.0. A horizon whose week is not in `weeks` keeps
    its forecast. The other forecasts are kept as they are.
    """
    scores = {
        (week.season, week.gameweek): {
            id_: one for id_, (one, _) in week.others.items()
        }
        | {p.id: p.points for p in week.players}
        for week in weeks
    }

    def mixed(week: Week, player: Player) -> Player:
        xp = tuple(
            value
            if (key := (week.season, week.gameweek + h)) not in scores
            else (1 - share) * value + share * scores[key].get(player.id, 0.0)
            for h, value in enumerate(player.xp[FORECAST])
        )
        return player.model_copy(update={"xp": player.xp | {FORECAST: xp}})

    return [
        week.model_copy(update={"players": tuple(mixed(week, p) for p in week.players)})
        for week in weeks
    ]


def replays(
    arms: Mapping[str, Sequence[Week]],
    *,
    paths: int,
    workers: int,
    policies: Mapping[str, Policy] | None = None,
) -> dict[str, list[list[Played]]]:
    """Arm name -> the replays of its weeks (in time order) by seed 0 to
    paths - 1: season.play() with policies[name] (shipped.pick for an arm
    without one) on FORECAST under scoreboard.RULES with scoreboard.NOISE.
    One path per process, `workers` at a time; with one worker in this
    process."""
    picks = policies or {}
    jobs = [
        (arms[name], picks.get(name, shipped.pick), seed)
        for name in arms
        for seed in range(paths)
    ]
    if workers == 1:
        done = [_replay(job) for job in jobs]
    else:
        # spawn on every platform: a forked child can hang on the solver's threads
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            done = []
            for replay in pool.map(_replay, jobs):  # in job order
                done.append(replay)
                sys.stderr.write(f"{len(done)} of {len(jobs)} paths done\n")
    return {
        name: done[index * paths : (index + 1) * paths]
        for index, name in enumerate(arms)
    }


def paired(
    mine: Sequence[Sequence[Played]],
    base: Sequence[Sequence[Played]],
    value: Callable[[Played], float] = lambda one: one.points,
) -> tuple[float, float]:
    """The mean over the paths of mine - base per gameweek of `value` summed
    over a path (the realised points by default), paired by seed, and its
    standard error; 0 with one path."""
    gains = [
        (sum(map(value, path)) - sum(map(value, other))) / len(other)
        for path, other in zip(mine, base, strict=True)
    ]
    se = statistics.stdev(gains) / math.sqrt(len(gains)) if len(gains) > 1 else 0.0
    return statistics.fmean(gains), se


def correlation(weeks: Sequence[Week]) -> float:
    """The Pearson correlation of xp[FORECAST][0] with Player.points over every
    player row with a cost in `weeks`."""
    rows = [p for week in weeks for p in week.players if p.cost is not None]
    return statistics.correlation(
        [p.xp[FORECAST][0] for p in rows], [p.points for p in rows]
    )


def run(
    weeks: Sequence[Week],
    *,
    lines: Mapping[str, float],
    paths: int = PATHS,
    workers: int = WORKERS,
) -> Result:
    """An Arm per share of SHARES: replays() of blend() of `weeks` at that
    share. `lines` maps a season to its top-1% line, scaled by
    scoreboard.share() for the part of the season replayed."""
    blended = {f"share {one}": blend(weeks, one) for one in SHARES}
    played = replays(blended, paths=paths, workers=workers)
    base = played[f"share {0.0}"]
    parts = {week.season: scoreboard.share(week.season) for week in weeks}
    arms = []
    for share, (arm, mine) in zip(SHARES, played.items(), strict=True):
        rows = [
            scoreboard.row(
                arm,
                name,
                [[one for one in path if one.season == name] for path in mine],
                line=lines[name] * part,
                share=part,
                average={},
            )
            for name, part in parts.items()
        ]
        gain, gain_se = paired(mine, base)
        arms.append(
            Arm(
                share=share,
                correlation=correlation(blended[arm]),
                rows=tuple(rows),
                edge=statistics.fmean(row.edge / row.share for row in rows),
                gain=gain,
                gain_se=gain_se,
            )
        )
    return Result(arms=tuple(arms))


def _replay(job: tuple[Sequence[Week], Policy, int]) -> list[Played]:
    """One path of replays(), a module-level function so that a process can run it."""
    weeks, policy, seed = job
    return season.play(
        weeks,
        rules=scoreboard.RULES,
        policy=policy,
        forecast=FORECAST,
        noise=scoreboard.NOISE,
        seed=seed,
    )


def main() -> None:
    """run() on the scoreboard's gameweeks (weeks.DEV and the weeks.RULECHANGE
    season up to its last gameweek) against scoreboard.lines(scoreboard.LINES).
    Writes RESULT; prints a line per Arm, with each season's mean total, edge
    to the line and share of paths above it."""
    name, last = weeks.RULECHANGE
    replayed = [
        week
        for week in weeks.load(weeks.OUT)
        if week.season in weeks.DEV or (week.season == name and week.gameweek <= last)
    ]
    result = run(replayed, lines=scoreboard.lines(scoreboard.LINES))
    RESULT.write_text(result.model_dump_json(indent=2))
    for arm in result.arms:
        seasons = "".join(
            f"  {row.season} total {row.total:.1f} edge {row.edge:+.1f}"
            f" above {row.above:.2f}"
            for row in arm.rows
        )
        sys.stdout.write(
            f"share {arm.share}  correlation {arm.correlation:.3f}"
            f"  edge per season {arm.edge:+.1f}"
            f"  gain per gameweek {arm.gain:+.3f} (SE {arm.gain_se:.3f}){seasons}\n"
        )


if __name__ == "__main__":
    main()
