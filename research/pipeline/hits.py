"""The price of a paid transfer (T9.5, MASTER.md D33): the shipped planner on
forecast "rule" counting a hit at a higher price than the game charges.

The game charges season.HIT for a transfer beyond the free ones. An arm per
price of PRICES plays shipped.pick with that price for a paid transfer in its
plan, so that a higher price takes fewer hits; the replay still charges
season.HIT. Seed 0 to PATHS - 1 is one path of an arm, paired across the
arms: hindsight.replays() of the scoreboard's gameweeks, no chips, under
scoreboard.RULES with scoreboard.NOISE. A season plays the price of choose(),
which leaves it out. The gate passes when the gain over price 4 in realised
points per gameweek, each season at its price, is 2 standard errors or more
above zero, and the gain is above zero in at least ABOVE seasons. One run:
the code is fixed before it.

Run from the repo root, after research.pipeline.export; about 15 minutes in 6
processes, not yet measured:

    uv run --locked python -m research.pipeline.hits
"""

from __future__ import annotations

import functools
import statistics
import sys
from typing import TYPE_CHECKING

import pydantic

from research.pipeline import hindsight, scoreboard, shipped, weeks
from research.pipeline.season import HIT

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from research.pipeline.season import Played
    from research.pipeline.weeks import Week

RESULT = scoreboard.ROOT / "research/results/hits.json"
# points the plan counts for a paid transfer; 4 first: the game's price, it wins a tie
PRICES = (4, 6, 8, 12)
PATHS = 6
WORKERS = 6  # processes, so that the machine stays usable
ABOVE = 3  # seasons whose gain the gate asks to be above zero


class Arm(pydantic.BaseModel, frozen=True):
    price: int  # points the plan counts for a paid transfer
    rows: tuple[scoreboard.Row, ...]  # one per season, against its top-1% line
    edge: float  # mean over the seasons of Row.edge / Row.share
    hits: float  # paid transfers per gameweek, mean over the paths
    # the mean over the paths of this arm - price 4 in realised points per
    # gameweek, paired by seed, over all gameweeks, and its standard error
    gain: float
    gain_se: float
    # the same of Played.valued["flags"] minus HIT x Played.hits
    net: float
    net_se: float


class Season(pydantic.BaseModel, frozen=True):
    season: str
    price: int  # see choose()
    # Arm.gain in this season alone at that price
    gain: float
    gain_se: float


class Result(pydantic.BaseModel, frozen=True):
    arms: tuple[Arm, ...]  # in the order of PRICES
    seasons: tuple[Season, ...]
    # Arm.gain and Arm.net with each season at its price
    gain: float
    gain_se: float
    net: float
    net_se: float
    positive: int  # seasons whose Season.gain is above 0
    passes: bool  # the T9.5 gate: gain >= 2 x gain_se, gain > 0, positive >= ABOVE


def choose(played: Mapping[int, Sequence[Sequence[Played]]], season: str) -> int:
    """The price whose replays (price -> its replays by seed) score the most
    realised points in the seasons other than `season`, summed over the
    paths; the first price of `played` on a tie."""
    return max(
        played,
        key=lambda price: sum(
            one.points for path in played[price] for one in path if one.season != season
        ),
    )


def run(
    weeks: Sequence[Week],
    *,
    lines: Mapping[str, float],
    paths: int = PATHS,
    workers: int = WORKERS,
) -> Result:
    """report() of hindsight.replays() of `weeks`, an arm per price of PRICES
    played by shipped.pick with that price for a paid transfer."""
    replayed = hindsight.replays(
        {f"price {price}": weeks for price in PRICES},
        paths=paths,
        workers=workers,
        policies={
            f"price {price}": functools.partial(shipped.pick, hit=price)
            for price in PRICES
        },
    )
    return report({price: replayed[f"price {price}"] for price in PRICES}, lines=lines)


def report(
    played: Mapping[int, Sequence[Sequence[Played]]], *, lines: Mapping[str, float]
) -> Result:
    """An Arm per price of `played` (price -> its replays by seed, the same
    gameweeks in the same order; PRICES[0] among them), a Season per season
    at its choose() price, and the gate. `lines` maps a season to its top-1%
    line, scaled by scoreboard.share() for the part of the season replayed."""
    base = played[PRICES[0]]
    parts = {one.season: scoreboard.share(one.season) for one in base[0]}
    arms = []
    for price, mine in played.items():
        rows = tuple(
            scoreboard.row(
                f"price {price}",
                name,
                _part(mine, name),
                line=lines[name] * part,
                share=part,
                average={},
            )
            for name, part in parts.items()
        )
        gain, gain_se = hindsight.paired(mine, base)
        net, net_se = hindsight.paired(mine, base, _net)
        arms.append(
            Arm(
                price=price,
                rows=rows,
                edge=statistics.fmean(row.edge / row.share for row in rows),
                hits=statistics.fmean(
                    sum(one.hits for one in path) / len(path) for path in mine
                ),
                gain=gain,
                gain_se=gain_se,
                net=net,
                net_se=net_se,
            )
        )
    seasons = []
    for name in parts:
        price = choose(played, name)
        gain, gain_se = hindsight.paired(_part(played[price], name), _part(base, name))
        seasons.append(Season(season=name, price=price, gain=gain, gain_se=gain_se))
    own = [
        [
            one
            for s in seasons
            for one in played[s.price][seed]
            if one.season == s.season
        ]
        for seed in range(len(base))
    ]
    gain, gain_se = hindsight.paired(own, base)
    net, net_se = hindsight.paired(own, base, _net)
    positive = sum(one.gain > 0 for one in seasons)
    return Result(
        arms=tuple(arms),
        seasons=tuple(seasons),
        gain=gain,
        gain_se=gain_se,
        net=net,
        net_se=net_se,
        positive=positive,
        passes=gain >= 2 * gain_se and gain > 0 and positive >= ABOVE,
    )


def _part(replays: Sequence[Sequence[Played]], name: str) -> list[list[Played]]:
    """The gameweeks of season `name` in each of `replays`."""
    return [[one for one in path if one.season == name] for path in replays]


def _net(one: Played) -> float:
    """The pick valued by forecast "flags", minus HIT for every paid transfer."""
    return one.valued["flags"] - HIT * one.hits


def main() -> None:
    """run() on the scoreboard's gameweeks (weeks.DEV and the weeks.RULECHANGE
    season up to its last gameweek) against scoreboard.lines(scoreboard.LINES).
    Writes RESULT; prints a line per Arm, with each season's mean total and
    edge to the line, a line per season at its price, then the gain and net
    at those prices, the seasons above zero and the T9.5 gate."""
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
            for row in arm.rows
        )
        write(
            f"price {arm.price:2d}  hits per gameweek {arm.hits:.3f}"
            f"  edge per season {arm.edge:+.1f}"
            f"  gain per gameweek {arm.gain:+.3f} (SE {arm.gain_se:.3f})"
            f"  net {arm.net:+.3f} (SE {arm.net_se:.3f}){seasons}\n"
        )
    for one in result.seasons:
        write(
            f"{one.season} at price {one.price}, chosen in the other seasons:"
            f"  gain per gameweek {one.gain:+.3f} (SE {one.gain_se:.3f})\n"
        )
    write(
        f"at the chosen prices: gain per gameweek {result.gain:+.3f}"
        f" (SE {result.gain_se:.3f}), net {result.net:+.3f}"
        f" (SE {result.net_se:.3f})\n"
        f"seasons with a gain above zero: {result.positive}"
        f" of {len(result.seasons)}\n"
        f"T9.5 gate: {'pass' if result.passes else 'fail'}\n"
    )


if __name__ == "__main__":
    main()
