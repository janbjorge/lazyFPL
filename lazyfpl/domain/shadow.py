"""The shadow team: the tool's own team on paper, carried from one gameweek's
decision to the next (research/PLAN.md section 9). Pure; no I/O.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from typing import TYPE_CHECKING

import pydantic

from lazyfpl.domain.ids import PlayerId, Price
from lazyfpl.domain.models import SESSIONS, CurrentTeam, Pick, position_order
from lazyfpl.domain.planner import Chip, Kind, Rules

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from lazyfpl.domain.models import POSITIONS
    from lazyfpl.domain.planner import Week

BUDGET = Price(1000)  # the bank of a new team, in tenths of a million
# points a chip must gain to be played while its window runs on after the plan:
# research.pipeline.chips.reserves() over the four replayed seasons at quantile 0.6,
# the quantile every left-out season chose (research/results/chips.json)
RESERVES: Mapping[Kind, float] = {
    "bboost": 7.84,
    "3xc": 6.78,
    "wildcard": 10.57,
    "freehit": 3.43,
}


class Decision(pydantic.BaseModel, frozen=True):
    """What the shadow team does in one gameweek, and what it holds after."""

    session: SESSIONS
    gameweek: int
    deadline: dt.datetime | None  # None: the data has no deadline for it
    written: dt.datetime
    # the first week of the plan, as planner.Week has it
    xi: tuple[PlayerId, ...]
    bench: tuple[PlayerId, ...]  # in substitution order, the keeper last
    captain: PlayerId
    vice: PlayerId
    buys: tuple[PlayerId, ...]
    sells: tuple[PlayerId, ...]
    hits: int
    expected: float
    xp: dict[PlayerId, float]  # each squad player's xP in this gameweek
    # the price each held player was bought at: the squad, after a free hit the
    # squad of before it
    bought: dict[PlayerId, Price]
    bank: Price  # after this gameweek's transfers
    free: int  # free transfers in the next gameweek
    line: int | None  # points on the top-1% rank when written; None: not known
    chip: Kind | None = None  # the chip played in this gameweek


def sell(bought: Price, now: Price) -> Price:
    """What selling raises for a player bought at `bought` who costs `now`:
    `now` when that is lower, otherwise `bought` plus half the rise, the
    half rounded down to a whole tenth."""
    return Price(min(now, bought + (now - bought) // 2))


def team(last: Decision | None, prices: Mapping[PlayerId, Price]) -> CurrentTeam:
    """The shadow team before its next decision.

    Without `last`: no picks, a bank of BUDGET and free_transfers None, a
    new squad. Otherwise the players of last.bought in its order (the
    starters and then the bench of `last`; after a free hit the squad held
    before it), each pick selling at sell(last.bought[id], prices[id]), with
    last.bank and last.free.

    Raises ValueError that names the squad's players that `prices` lacks.
    """
    if last is None:
        return CurrentTeam(picks=(), bank=BUDGET, free_transfers=None)
    squad = tuple(last.bought)
    if missing := [i for i in squad if i not in prices]:
        msg = f"No price for the shadow team's players {missing}."
        raise ValueError(msg)
    return CurrentTeam(
        picks=tuple(Pick(i, sell(last.bought[i], prices[i])) for i in squad),
        bank=last.bank,
        free_transfers=last.free,
    )


def decide(
    last: Decision | None,
    week: Week,
    *,
    session: SESSIONS,
    gameweek: int,
    deadline: dt.datetime | None,
    written: dt.datetime,
    prices: Mapping[PlayerId, Price],
    xp: Mapping[PlayerId, float],
    line: int | None,
) -> Decision:
    """The decision that plays `week`, the first week of the plan for
    team(last, prices), and its chip, by the rules of the replay
    (research.pipeline.season).

    bought: for a player kept, last.bought; for a buy, prices[id].
    bank: the bank before (BUDGET without `last`), plus sell() of every
    sell, minus prices[id] of every buy.
    A "freehit" with `last` keeps the squad held before it: bought is
    last.bought and bank is last.bank. Without `last` it has none to go
    back to, and the week's squad is kept.
    free: 1 without `last`; after a "wildcard" or "freehit", last.free under
    planner.Rules().chip_keeps_free and 1 without it; otherwise what
    last.free left unused by the buys, plus 1, at most planner.Rules().banked.
    xp: the entries of `xp` for the week's squad.

    shortcut: a gameweek without a decision earns no extra free transfer;
    upgrade when the log shows missed gameweeks.
    """
    before = team(last, prices)
    squad = (*week.xi, *week.bench)
    if last is not None and week.chip == "freehit":
        bought, bank = last.bought, last.bank
    else:
        selling = {pick.player: pick.selling_price for pick in before.picks}
        held = {} if last is None else last.bought
        bought = {i: prices[i] if i in week.buys else held[i] for i in squad}
        bank = Price(
            before.bank
            + sum(selling[i] for i in week.sells)
            - sum(prices[i] for i in week.buys)
        )
    rules = Rules()
    if last is None:
        free = 1
    elif week.chip in {"wildcard", "freehit"}:
        free = last.free if rules.chip_keeps_free else 1
    else:
        free = min(rules.banked, max(last.free - len(week.buys), 0) + 1)
    return Decision(
        session=session,
        gameweek=gameweek,
        deadline=deadline,
        written=written,
        xi=week.xi,
        bench=week.bench,
        captain=week.captain,
        vice=week.vice,
        buys=week.buys,
        sells=week.sells,
        hits=week.hits,
        expected=week.expected,
        xp={i: xp[i] for i in squad},
        bought=bought,
        bank=bank,
        free=free,
        line=line,
        chip=week.chip,
    )


def score(
    decision: Decision,
    *,
    points: Mapping[PlayerId, int],
    minutes: Mapping[PlayerId, int],
    position: Mapping[PlayerId, POSITIONS],
) -> int:
    """The points of `decision` by the game's rules, with planner.Rules().

    A player missing from `points` and `minutes` did not play. The bench
    comes on in its order: a bench player who played replaces the first
    starter who did not, when the eleven still has xi_min to xi_max per
    position after the swap. The captain's points count twice; when he did
    not play, the vice-captain's do; when neither played, nobody's. Every
    hit costs Rules().hit. The chip as research.pipeline.season.score()
    scores it: with "bboost" no bench player comes on and every bench
    player's points count; with "3xc" the captain's (or the vice's) points
    count three times.
    """
    rules = Rules()
    played = {i for i, n in minutes.items() if n > 0}

    def fits(xi: list[PlayerId]) -> bool:
        count = Counter(position_order(position[i]) for i in xi)
        limits = zip(rules.xi_min, rules.xi_max, strict=True)
        return all(low <= count[p] <= high for p, (low, high) in enumerate(limits))

    boost = decision.chip == "bboost"
    xi = list(decision.xi)
    for sub in (i for i in decision.bench if i in played and not boost):
        for slot, starter in enumerate(xi):
            swapped = [*xi[:slot], sub, *xi[slot + 1 :]]
            if starter not in played and fits(swapped):
                xi = swapped
                break
    leader = (decision.captain, decision.vice)
    extra = next((points.get(i, 0) for i in leader if i in played), 0)
    extra *= 2 if decision.chip == "3xc" else 1
    counted = [*xi, *decision.bench] if boost else xi
    return sum(points.get(i, 0) for i in counted) + extra - rules.hit * decision.hits


def chips(
    season: Sequence[tuple[Kind, int, int]],
    played: Sequence[Decision],
    *,
    gameweek: int,
    weeks: int,
) -> tuple[Chip, ...]:
    """The chips in hand for a plan of `weeks` gameweeks from `gameweek`, as
    research.pipeline.season._play offers them and shipped.ChipPick narrows
    the offer.

    `season` holds the season's chips: kind, first and last gameweek it can
    be played in. In hand: `season` less, for each Decision of `played`
    with a chip, the first chip still in hand of that kind whose window holds
    the Decision's gameweek; none when no chip matches.

    A chip in hand is returned, in the order of `season`, when its window
    holds a planned gameweek. "3xc" and "bboost": Chip.weeks marks the
    planned gameweeks in the window. "wildcard" and "freehit": only the
    first planned gameweek, and the chip is not returned when the window
    does not hold it. Chip.reserve is RESERVES[kind] when the window ends
    after the last planned gameweek, otherwise 0.0.
    """
    hand = list(season)
    for decision in played:
        used = next(
            (
                one
                for one in hand
                if one[0] == decision.chip and one[1] <= decision.gameweek <= one[2]
            ),
            None,
        )
        if used is not None:
            hand.remove(used)
    planned = range(gameweek, gameweek + weeks)
    offered = []
    for kind, start, end in hand:
        mask = tuple(
            start <= one <= end and (one == gameweek or kind in {"3xc", "bboost"})
            for one in planned
        )
        if any(mask):
            reserve = RESERVES[kind] if end > planned[-1] else 0.0
            offered.append(Chip(kind=kind, weeks=mask, reserve=reserve))
    return tuple(offered)
