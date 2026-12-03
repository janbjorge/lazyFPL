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
from lazyfpl.domain.planner import Rules

if TYPE_CHECKING:
    from collections.abc import Mapping

    from lazyfpl.domain.models import POSITIONS
    from lazyfpl.domain.planner import Week

BUDGET = Price(1000)  # the bank of a new team, in tenths of a million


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
    bought: dict[PlayerId, Price]  # the price each squad player was bought at
    bank: Price  # after this gameweek's transfers
    free: int  # free transfers in the next gameweek
    line: int | None  # points on the top-1% rank when written; None: not known
    # shortcut: no chip field, phase 4 adds it with the chips


def sell(bought: Price, now: Price) -> Price:
    """What selling raises for a player bought at `bought` who costs `now`:
    `now` when that is lower, otherwise `bought` plus half the rise, the
    half rounded down to a whole tenth."""
    return Price(min(now, bought + (now - bought) // 2))


def team(last: Decision | None, prices: Mapping[PlayerId, Price]) -> CurrentTeam:
    """The shadow team before its next decision.

    Without `last`: no picks, a bank of BUDGET and free_transfers None, a
    new squad. Otherwise the squad of `last`, its starters and then its
    bench, each pick selling at sell(last.bought[id], prices[id]), with
    last.bank and last.free.

    Raises ValueError that names the squad's players that `prices` lacks.
    """
    if last is None:
        return CurrentTeam(picks=(), bank=BUDGET, free_transfers=None)
    squad = (*last.xi, *last.bench)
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
    team(last, prices).

    bought: for a player kept, last.bought; for a buy, prices[id].
    bank: the bank before (BUDGET without `last`), plus sell() of every
    sell, minus prices[id] of every buy.
    free: 1 without `last`; otherwise what last.free left unused by the
    buys, plus 1, at most planner.Rules().banked.
    xp: the entries of `xp` for the squad.

    shortcut: a gameweek without a decision earns no extra free transfer;
    upgrade when the log shows missed gameweeks.
    """
    before = team(last, prices)
    selling = {pick.player: pick.selling_price for pick in before.picks}
    held = {} if last is None else last.bought
    squad = (*week.xi, *week.bench)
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
        bought={i: prices[i] if i in week.buys else held[i] for i in squad},
        bank=Price(
            before.bank
            + sum(selling[i] for i in week.sells)
            - sum(prices[i] for i in week.buys)
        ),
        free=1
        if last is None
        else min(Rules().banked, max(last.free - len(week.buys), 0) + 1),
        line=line,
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
    hit costs Rules().hit.
    """
    rules = Rules()
    played = {i for i, n in minutes.items() if n > 0}

    def fits(xi: list[PlayerId]) -> bool:
        count = Counter(position_order(position[i]) for i in xi)
        limits = zip(rules.xi_min, rules.xi_max, strict=True)
        return all(low <= count[p] <= high for p, (low, high) in enumerate(limits))

    xi = list(decision.xi)
    for sub in (i for i in decision.bench if i in played):
        for slot, starter in enumerate(xi):
            swapped = [*xi[:slot], sub, *xi[slot + 1 :]]
            if starter not in played and fits(swapped):
                xi = swapped
                break
    leader = (decision.captain, decision.vice)
    extra = next((points.get(i, 0) for i in leader if i in played), 0)
    return sum(points.get(i, 0) for i in xi) + extra - rules.hit * decision.hits
