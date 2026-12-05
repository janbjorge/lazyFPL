"""Play against the field (T6.1, PLAN.md section 7, MASTER.md D31): the
shipped planner on forecast "rule" with a term for the field's ownership.

Every player with an ownership o gets xP - kappa x sigma^2 x (1 - 2 o) at
each horizon of forecast "rule" (tilt()). sigma^2 is the variance of the
points around that forecast for his position and xP band (variances()),
measured in the other seasons. kappa above zero hugs the field: a player
owned by more than half of it gets a bonus. kappa below zero seeks spread.
The planner itself is not changed: it plays the tilted forecast.

An arm per kappa of KAPPAS. Seed 0 to PATHS - 1 is one path of an arm,
paired across the arms: hindsight.replays() of the scoreboard's gameweeks
with shipped.pick, no chips, under scoreboard.RULES with scoreboard.NOISE.
A season plays the kappa of choose(), which leaves it out. The gate passes
when the share of paths above the top-1% line, each season at its kappa, is
larger than at kappa 0. One run: the code is fixed before it.

Run from the repo root, after research.pipeline.export; about 15 minutes in 6
processes, not yet measured:

    uv run --locked python -m research.pipeline.field
"""

from __future__ import annotations

import bisect
import collections
import statistics
import sys
from typing import TYPE_CHECKING

import pydantic

from research.pipeline import hindsight, scoreboard, weeks
from research.pipeline.hindsight import FORECAST

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from research.pipeline.weeks import Player, Week

RESULT = scoreboard.ROOT / "research/results/field.json"
KAPPAS = (0.0, -0.05, -0.02, 0.02, 0.05)  # 0.0 first: it wins a tie in choose()
PATHS = 6
WORKERS = 6  # processes, so that the machine stays usable
BANDS = (1.0, 2.0, 3.0, 4.0)  # xP band edges: below 1, 1 to 2, ..., 4 and above
MIN = 30  # rows a cell of variances() needs


class Arm(pydantic.BaseModel, frozen=True):
    kappa: float  # of the term in forecast FORECAST, see tilt()
    rows: tuple[scoreboard.Row, ...]  # one per season, against its top-1% line
    edge: float  # mean over the seasons of Row.edge / Row.share
    # the mean over the paths of this arm - kappa 0.0 in points per gameweek,
    # paired by seed, over all gameweeks, and its standard error
    gain: float
    gain_se: float


class Result(pydantic.BaseModel, frozen=True):
    arms: tuple[Arm, ...]  # in the order of KAPPAS
    chosen: dict[str, float]  # season -> its kappa, see choose()
    above: float  # mean over the seasons of Row.above at the season's kappa
    above_zero: float  # the same at kappa 0.0
    gain: float  # Arm.gain with each season at its kappa
    gain_se: float
    passes: bool  # the T6.1 gate: above > above_zero


def variances(weeks: Sequence[Week]) -> dict[tuple[int, int], float]:
    """(position, band) -> the population variance of Player.points -
    xp[FORECAST][0] over the player rows with a cost in `weeks`, the band
    being the one of BANDS that holds xp[FORECAST][0]. A cell with fewer than
    MIN rows gets the variance of its position over all bands. Holds every
    position and every band.
    """
    cells = collections.defaultdict[tuple[int, int], list[float]](list)
    for week in weeks:
        for p in week.players:
            if p.cost is not None:
                xp = p.xp[FORECAST][0]
                cells[p.position, bisect.bisect(BANDS, xp)].append(p.points - xp)
    spread: dict[tuple[int, int], float] = {}
    for position in range(4):  # GKP, DEF, MID, FWD
        rows = [cells[position, band] for band in range(len(BANDS) + 1)]
        whole = statistics.pvariance([one for row in rows for one in row])
        for band, row in enumerate(rows):
            spread[position, band] = (
                statistics.pvariance(row) if len(row) >= MIN else whole
            )
    return spread


def tilt(weeks: Sequence[Week], kappa: float) -> list[Week]:
    """`weeks` with every player's xp[FORECAST] tilted by the field's ownership.

    Horizon h of a player with an ownership becomes xp[h] - kappa x the
    variance of his position and of the band of xp[h] x (1 - 2 x owned). The
    variances of a week are variances() of the weeks of the other seasons in
    `weeks`. A player without an ownership keeps his forecast. The other
    forecasts are kept as they are.
    """
    names = dict.fromkeys(week.season for week in weeks)
    spread = {
        name: variances([week for week in weeks if week.season != name])
        for name in names
    }

    def tilted(week: Week, player: Player) -> Player:
        if player.owned is None:
            return player
        cells, sign = spread[week.season], 1 - 2 * player.owned
        xp = tuple(
            value - kappa * cells[player.position, bisect.bisect(BANDS, value)] * sign
            for value in player.xp[FORECAST]
        )
        return player.model_copy(update={"xp": player.xp | {FORECAST: xp}})

    return [
        week.model_copy(
            update={"players": tuple(tilted(week, p) for p in week.players)}
        )
        for week in weeks
    ]


def choose(rows: Mapping[float, Sequence[scoreboard.Row]], season: str) -> float:
    """The kappa of `rows` (kappa -> its Row per season) with the largest mean
    of Row.above over the seasons other than `season`, then the largest sum
    of Row.total there; the first kappa of `rows` on a tie."""

    def score(kappa: float) -> tuple[float, float]:
        others = [row for row in rows[kappa] if row.season != season]
        return statistics.fmean(row.above for row in others), sum(
            row.total for row in others
        )

    return max(rows, key=score)


def run(
    weeks: Sequence[Week],
    *,
    lines: Mapping[str, float],
    paths: int = PATHS,
    workers: int = WORKERS,
) -> Result:
    """An Arm per kappa of KAPPAS: hindsight.replays() of tilt() of `weeks` at
    that kappa. Each season at its choose() kappa gives the Result's above,
    gain and gate. `lines` maps a season to its top-1% line, scaled by
    scoreboard.share() for the part of the season replayed."""
    replayed = hindsight.replays(
        {f"kappa {kappa}": tilt(weeks, kappa) for kappa in KAPPAS},
        paths=paths,
        workers=workers,
    )
    played = {kappa: replayed[f"kappa {kappa}"] for kappa in KAPPAS}
    parts = {week.season: scoreboard.share(week.season) for week in weeks}
    rows = {
        kappa: tuple(
            scoreboard.row(
                f"kappa {kappa}",
                name,
                [[one for one in path if one.season == name] for path in mine],
                line=lines[name] * part,
                share=part,
                average={},
            )
            for name, part in parts.items()
        )
        for kappa, mine in played.items()
    }
    arms = []
    for kappa in KAPPAS:
        gain, gain_se = hindsight.paired(played[kappa], played[0.0])
        arms.append(
            Arm(
                kappa=kappa,
                rows=rows[kappa],
                edge=statistics.fmean(row.edge / row.share for row in rows[kappa]),
                gain=gain,
                gain_se=gain_se,
            )
        )
    chosen = {name: choose(rows, name) for name in parts}
    own = [
        [
            one
            for name in parts
            for one in played[chosen[name]][seed]
            if one.season == name
        ]
        for seed in range(paths)
    ]
    gain, gain_se = hindsight.paired(own, played[0.0])
    above = statistics.fmean(
        rows[chosen[name]][index].above for index, name in enumerate(parts)
    )
    above_zero = statistics.fmean(row.above for row in rows[0.0])
    return Result(
        arms=tuple(arms),
        chosen=chosen,
        above=above,
        above_zero=above_zero,
        gain=gain,
        gain_se=gain_se,
        passes=above > above_zero,
    )


def main() -> None:
    """run() on the scoreboard's gameweeks (weeks.DEV and the weeks.RULECHANGE
    season up to its last gameweek) against scoreboard.lines(scoreboard.LINES).
    Writes RESULT; prints a line per Arm, with each season's mean total, edge
    to the line and share of paths above it, then the kappa of each season,
    the share above at those kappas against kappa 0, and the T6.1 gate."""
    name, last = weeks.RULECHANGE
    replayed = [
        week
        for week in weeks.load(weeks.OUT)
        if week.season in weeks.DEV or (week.season == name and week.gameweek <= last)
    ]
    result = run(replayed, lines=scoreboard.lines(scoreboard.LINES))
    RESULT.write_text(result.model_dump_json(indent=2))
    write = sys.stdout.write
    for arm in result.arms:
        seasons = "".join(
            f"  {row.season} total {row.total:.1f} edge {row.edge:+.1f}"
            f" above {row.above:.2f}"
            for row in arm.rows
        )
        write(
            f"kappa {arm.kappa:+.2f}  edge per season {arm.edge:+.1f}"
            f"  gain per gameweek {arm.gain:+.3f} (SE {arm.gain_se:.3f}){seasons}\n"
        )
    chosen = "  ".join(f"{one} {kappa:+.2f}" for one, kappa in result.chosen.items())
    write(f"kappa chosen in the other seasons: {chosen}\n")
    write(
        f"share above the line: {result.above:.3f} at the chosen kappas,"
        f" {result.above_zero:.3f} at kappa 0\n"
        f"gain per gameweek at the chosen kappas {result.gain:+.3f}"
        f" (SE {result.gain_se:.3f})\n"
        f"T6.1 gate: {'pass' if result.passes else 'fail'}\n"
    )


if __name__ == "__main__":
    main()
