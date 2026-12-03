"""Phase 4 chips (T4.3b): tune the reserves of shipped.ChipPick, read the gate.

Three steps; each stores its result, so that a later one can start from it:

a. gains(), stored at GAINS: seed 0 of each season replayed with the planner
   without chips (shipped.pick) under RULES, and in every gameweek a Gain for
   every chip in hand that can be played in it.
b. tune(), stored at RESERVES: per season and quantile, reserves() leaving
   that season out.
c. replay() and report(), stored at RESULT: per quantile and season, the
   scoreboard's paths with ChipPick at that season's reserves; per season the
   quantile of choose(), against the planner without chips of
   scoreboard.RESULT, seed by seed. The gate of research/PLAN.md section 5:
   GATE points or more per chip set.

Run from the repo root, after research.pipeline.scoreboard:

    uv run python -m research.pipeline.chips [a|b|c]

The argument is the step to start from, a by default.
"""

from __future__ import annotations

import dataclasses
import math
import multiprocessing
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import pydantic

from lazyfpl.domain import planner
from lazyfpl.domain.planner import Kind
from research.pipeline import scoreboard, season, shipped, weeks

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from research.pipeline.season import Bools, Floats, Ints, Policy, Rules
    from research.pipeline.weeks import Week

GAINS = scoreboard.ROOT / "research/results/chips_gains.json"
RESERVES = scoreboard.ROOT / "research/results/chips_reserves.json"
RESULT = scoreboard.ROOT / "research/results/chips.json"
RULES = dataclasses.replace(scoreboard.RULES, chips=True)
QUANTILES = (0.6, 0.75, 0.9)
PATHS = 4  # seeds 0 to 3 of the scoreboard
WORKERS = 6  # processes, so that the machine stays usable
LIMIT = 60.0  # seconds: the time limit of planner.plan()'s solve
GATE = 20.0  # points per chip set; each replayed part of a season holds one set


class Gain(pydantic.BaseModel, frozen=True):
    season: str
    gameweek: int
    kind: Kind
    # plan()'s objective with this chip playable in the first week at reserve 0,
    # minus the objective without it; 0 when it is not played
    gain: float


class Gains(pydantic.BaseModel, frozen=True):
    gains: tuple[Gain, ...]
    totals: dict[str, float]  # season -> points of the replay: the planner's seed 0
    limited: int  # solves of LIMIT seconds or more


class Reserves(pydantic.BaseModel, frozen=True):
    season: str
    quantile: float
    reserves: dict[Kind, float]  # kind -> points, see reserves()


class Run(pydantic.BaseModel, frozen=True):
    season: str
    quantile: float
    seed: int
    total: float  # points over the replayed gameweeks
    chips: tuple[tuple[Kind, int], ...]  # played: kind, gameweek
    limited: int  # policy calls of LIMIT seconds or more: one solve each


class Season(pydantic.BaseModel, frozen=True):
    season: str
    quantile: float  # choose() leaving this season out
    share: float  # of the season replayed: scoreboard.Row.share
    planner: tuple[float, ...]  # totals by seed: scoreboard.RESULT, "planner"
    chips: tuple[float, ...]  # totals by seed: ChipPick at the quantile
    difference: float  # mean of chips - planner, paired by seed
    se: float  # of that mean; 0 with one path
    whole: float  # difference / share: per whole season
    played: tuple[tuple[tuple[Kind, int], ...], ...]  # Run.chips by seed
    limited: int  # Run.limited, summed


class Result(pydantic.BaseModel, frozen=True):
    runs: tuple[Run, ...]
    seasons: tuple[Season, ...]
    difference: float  # mean of Season.difference: per chip set
    se: float  # of that mean, over the seasons; 0 with one
    whole: float  # mean of Season.whole
    whole_se: float


_TUNED = pydantic.TypeAdapter(tuple[Reserves, ...])


def gains(weeks: Sequence[Week], *, workers: int = WORKERS) -> Gains:
    """Step a on `weeks` (in time order): seed 0 of each of its seasons,
    season.play() under RULES with scoreboard.NOISE and policy _Gains, one
    season per process."""
    names = dict.fromkeys(week.season for week in weeks)
    parts = _map(
        _gains,
        [[one for one in weeks if one.season == name] for name in names],
        workers,
    )
    return Gains(
        gains=tuple(one for part in parts for one in part.gains),
        totals={name: total for part in parts for name, total in part.totals.items()},
        limited=sum(part.limited for part in parts),
    )


def reserves(gains: Sequence[Gain], season: str, quantile: float) -> dict[Kind, float]:
    """Kind -> the `quantile` quantile (numpy's, linear) of its gains in the
    seasons other than `season`."""
    others = [one for one in gains if one.season != season]
    return {
        kind: float(
            np.quantile([one.gain for one in others if one.kind == kind], quantile)
        )
        for kind in dict.fromkeys(one.kind for one in others)
    }


def tune(
    gains: Gains, seasons: Sequence[str], quantiles: Sequence[float] = QUANTILES
) -> tuple[Reserves, ...]:
    """Step b: the reserves() of every season and quantile."""
    return tuple(
        Reserves(season=name, quantile=q, reserves=reserves(gains.gains, name, q))
        for name in seasons
        for q in quantiles
    )


def replay(
    weeks: Sequence[Week],
    tuned: Sequence[Reserves],
    *,
    paths: int = PATHS,
    workers: int = WORKERS,
) -> tuple[Run, ...]:
    """Step c's replays: for each of `tuned`, season.play() of its season of
    `weeks` with ChipPick at its reserves, under RULES with scoreboard.NOISE
    and seeds 0 to paths - 1, one path per process. Runs in that order."""
    return tuple(
        _map(
            _run,
            [
                ([week for week in weeks if week.season == one.season], one, seed)
                for one in tuned
                for seed in range(paths)
            ],
            workers,
        )
    )


def choose(runs: Sequence[Run], season: str) -> float:
    """The quantile whose runs score the most points in the seasons other than
    `season`: their sum, which orders as their mean, as every quantile has as
    many runs. The first quantile of `runs` on a tie."""
    return max(
        dict.fromkeys(one.quantile for one in runs),
        key=lambda q: sum(
            one.total for one in runs if one.quantile == q and one.season != season
        ),
    )


def report(runs: Sequence[Run], board: scoreboard.Scoreboard) -> Result:
    """Each season of `runs` at its choose() quantile, paired by seed with
    board's paths of policy "planner" in that season."""
    rows: list[Season] = []
    for name in dict.fromkeys(one.season for one in runs):
        quantile = choose(runs, name)
        mine = [one for one in runs if one.season == name and one.quantile == quantile]
        row = next(
            one for one in board.rows if one.policy == "planner" and one.season == name
        )
        planned = {path.seed: path.total for path in row.paths}
        differences = [one.total - planned[one.seed] for one in mine]
        rows.append(
            Season(
                season=name,
                quantile=quantile,
                share=row.share,
                planner=tuple(planned[one.seed] for one in mine),
                chips=tuple(one.total for one in mine),
                difference=statistics.fmean(differences),
                se=_se(differences),
                whole=statistics.fmean(differences) / row.share,
                played=tuple(one.chips for one in mine),
                limited=sum(one.limited for one in mine),
            )
        )
    return Result(
        runs=tuple(runs),
        seasons=tuple(rows),
        difference=statistics.fmean(one.difference for one in rows),
        se=_se([one.difference for one in rows]),
        whole=statistics.fmean(one.whole for one in rows),
        whole_se=_se([one.whole for one in rows]),
    )


def table(result: Result) -> str:
    """The lines that main() prints for `result`."""
    lines = [
        f"{one.season}  q {one.quantile}  planner {statistics.fmean(one.planner):.1f}"
        f"  chips {statistics.fmean(one.chips):.1f}"
        f"  difference {one.difference:+.1f} (SE {one.se:.1f})"
        f"  per whole season {one.whole:+.1f}"
        f"  gate {'pass' if one.difference >= GATE else 'fail'}"
        f"  solves at the time limit {one.limited}"
        f"  played {' | '.join(_played(chips) for chips in one.played)}"
        for one in result.seasons
    ]
    gate = "pass" if result.difference >= GATE else "fail"
    lines.append(
        f"per chip set {result.difference:+.1f} (SE {result.se:.1f}, over the seasons)"
        f"  per whole season {result.whole:+.1f} (SE {result.whole_se:.1f})"
        f"  gate {GATE:.0f}: {gate}"
    )
    return "".join(f"{line}\n" for line in lines)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Gains:
    """A season.Policy: shipped.pick(). Each call appends to `gains` the
    Gain.gain of every chip it is given that can be played in the first week,
    by kind, and to `seconds` the time of each plan()."""

    gains: list[dict[Kind, float]]
    seconds: list[float]

    def __call__(
        self,
        xp: Floats,
        *,
        position: Ints,
        team: Ints,
        price: Floats,
        budget: float,
        owned: Bools,
        free: int | None,
        rules: Rules,
        chips: Sequence[planner.Chip],
    ) -> tuple[Bools, Bools, int, Kind | None]:
        def solve(offered: tuple[planner.Chip, ...]) -> planner.Plan:
            start = time.perf_counter()
            plan = planner.plan(
                shipped.problem(
                    xp,
                    position=position,
                    team=team,
                    price=price,
                    budget=budget,
                    owned=owned,
                    free=free,
                    rules=rules,
                    chips=offered,
                )
            )
            self.seconds.append(time.perf_counter() - start)
            return plan

        plain = solve(())
        first = (True, *(False,) * (xp.shape[1] - 1))
        gained: dict[Kind, float] = {}
        for one in chips:
            if one.weeks[0]:
                plan = solve((planner.Chip(kind=one.kind, weeks=first, reserve=0.0),))
                played = plan.weeks[0].chip == one.kind
                gained[one.kind] = (
                    _objective(plan, xp, rules.bench_weight)
                    - _objective(plain, xp, rules.bench_weight)
                    if played
                    else 0.0
                )
        self.gains.append(gained)
        return shipped.first_week(plain, len(xp))


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Timed:
    """A season.Policy: `policy`, appending the time of each call to `seconds`."""

    policy: Policy
    seconds: list[float]

    def __call__(
        self,
        xp: Floats,
        *,
        position: Ints,
        team: Ints,
        price: Floats,
        budget: float,
        owned: Bools,
        free: int | None,
        rules: Rules,
        chips: Sequence[planner.Chip],
    ) -> tuple[Bools, Bools, int, Kind | None]:
        start = time.perf_counter()
        chosen = self.policy(
            xp,
            position=position,
            team=team,
            price=price,
            budget=budget,
            owned=owned,
            free=free,
            rules=rules,
            chips=chips,
        )
        self.seconds.append(time.perf_counter() - start)
        return chosen


def _objective(plan: planner.Plan, xp: Floats, bench: float) -> float:
    """plan()'s objective for a plan of shipped.problem() with no reserve:
    Week.expected, plus `bench` x the bench's xP in a week without a bench
    boost."""
    # shortcut: Week.hits counts by the game's rule, not the solver's hit
    # columns; they differ only when the solver pays a hit early for nothing
    return sum(
        week.expected
        + (
            0.0
            if week.chip == "bboost"
            else bench * float(xp[list(week.bench), t].sum())
        )
        for t, week in enumerate(plan.weeks)
    )


def _gains(weeks: Sequence[Week]) -> Gains:
    """Step a on one season, a module-level function so that a process can run it."""
    policy = _Gains(gains=[], seconds=[])
    played = season.play(
        weeks, rules=RULES, policy=policy, noise=scoreboard.NOISE, seed=0
    )
    return Gains(
        gains=tuple(
            Gain(season=one.season, gameweek=one.gameweek, kind=kind, gain=gain)
            for one, gained in zip(played, policy.gains, strict=True)
            for kind, gain in gained.items()
        ),
        totals={weeks[0].season: sum(one.points for one in played)},
        limited=sum(seconds >= LIMIT for seconds in policy.seconds),
    )


def _run(job: tuple[Sequence[Week], Reserves, int]) -> Run:
    """One path of replay(), a module-level function so that a process can run it."""
    weeks, tuned, seed = job
    policy = _Timed(policy=shipped.ChipPick(reserves=tuned.reserves), seconds=[])
    played = season.play(
        weeks, rules=RULES, policy=policy, noise=scoreboard.NOISE, seed=seed
    )
    return Run(
        season=tuned.season,
        quantile=tuned.quantile,
        seed=seed,
        total=sum(one.points for one in played),
        chips=tuple((one.chip, one.gameweek) for one in played if one.chip is not None),
        limited=sum(seconds >= LIMIT for seconds in policy.seconds),
    )


def _map[T, R](function: Callable[[T], R], items: Iterable[T], workers: int) -> list[R]:
    """function over items, in `workers` processes."""
    # spawn on every platform: a forked child can hang on the solver's threads
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return list(pool.map(function, items))


def _se(values: Sequence[float]) -> float:
    """The standard error of the mean of `values`; 0 for one value."""
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def _played(chips: Sequence[tuple[Kind, int]]) -> str:
    """Run.chips as "3xc GW12, wildcard GW20"."""
    return ", ".join(f"{kind} GW{gameweek}" for kind, gameweek in chips) or "none"


def main() -> None:
    """Steps a to c on weeks.DEV and the weeks.RULECHANGE season up to its last
    gameweek, from the step named by the first argument (a by default); a later
    step reads the files of the ones before it. Prints table().

    Exits before step c when step a's replays are not seed 0 of the planner on
    scoreboard.RESULT: the scoreboard was then made by another planner, and
    report() would pair against it."""
    start = sys.argv[1] if len(sys.argv) > 1 else "a"
    if start not in {"a", "b", "c"}:
        sys.exit("usage: python -m research.pipeline.chips [a|b|c]")
    name, last = weeks.RULECHANGE
    replayed = [
        week
        for week in weeks.load(weeks.OUT)
        if week.season in weeks.DEV or (week.season == name and week.gameweek <= last)
    ]
    if start == "a":
        GAINS.write_text(gains(replayed).model_dump_json(indent=2))
    gained = Gains.model_validate_json(GAINS.read_text())
    board = scoreboard.Scoreboard.model_validate_json(scoreboard.RESULT.read_text())
    seed0 = {
        row.season: row.paths[0].total for row in board.rows if row.policy == "planner"
    }
    if any(total != seed0[one] for one, total in gained.totals.items()):
        sys.exit(f"step a {gained.totals} is not the planner's seed 0 {seed0}")
    if start in {"a", "b"}:
        RESERVES.write_bytes(
            _TUNED.dump_json(tune(gained, [*weeks.DEV, name]), indent=2)
        )
    result = report(replay(replayed, _TUNED.validate_json(RESERVES.read_text())), board)
    RESULT.write_text(result.model_dump_json(indent=2))
    sys.stdout.write(table(result))


if __name__ == "__main__":
    main()
