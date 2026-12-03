"""The planner: transfers, lineup and captain for the next gameweeks, as one program.

Pure. It builds the matrices with numpy and calls scipy's solver itself
(research/DESIGN.md sections 4 and 10). Every value here is plain frozen data
of ids and numbers: dataclasses.asdict() of it goes into JSON.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from lazyfpl.domain.models import position_order

if TYPE_CHECKING:
    import numpy.typing as npt

    from lazyfpl.domain.ids import PlayerId, Price
    from lazyfpl.domain.models import POSITIONS

type Quota = tuple[int, int, int, int]  # GKP, DEF, MID, FWD
type _Floats = npt.NDArray[np.float64]
type _Ints = npt.NDArray[np.int64]
type _Bools = npt.NDArray[np.bool_]

GAP = 1e-3  # the solver stops within this share of the best objective


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Rules:
    squad: Quota = (2, 5, 5, 3)
    xi_min: Quota = (1, 3, 2, 1)
    xi_max: Quota = (1, 5, 5, 3)
    per_team: int = 3  # most players of one club in a squad
    hit: int = 4  # points for a transfer beyond the free ones
    banked: int = 5  # most free transfers held; 2 before 2024-25


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Weights:
    decay: float = 1.0  # the week t weeks ahead counts decay ** t
    bench: float = 0.1  # a bench player's xP counts this share of a starter's


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Candidate:
    id: PlayerId
    position: POSITIONS
    team: str
    xp: tuple[float, ...]  # expected points in each planned gameweek, the next first
    buy: Price  # what buying him costs
    sell: Price | None = None  # what selling him raises; None: he is not owned


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Problem:
    players: tuple[Candidate, ...]  # each with an xp for every planned gameweek
    bank: Price  # money outside the squad; the whole budget when nobody is owned
    free: int | None  # free transfers in the first week; None: no limit in it
    include: tuple[PlayerId, ...] = ()  # players the first week's squad must hold
    rules: Rules = Rules()
    weights: Weights = Weights()


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Week:
    xi: tuple[PlayerId, ...]  # the 11 starters, in the order of Problem.players
    bench: tuple[PlayerId, ...]  # the other 4: the highest xP first, the keeper last
    captain: PlayerId
    vice: PlayerId
    buys: tuple[PlayerId, ...]  # in the order of Problem.players, as sells
    sells: tuple[PlayerId, ...]
    hits: int  # transfers paid for
    expected: float  # xP of the XI, plus the captain's once more, minus the hits


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Plan:
    weeks: tuple[Week, ...]  # one per planned gameweek, the next first


def plan(problem: Problem) -> Plan:
    """The best moves for the planned gameweeks, as one mixed-integer program.

    Maximises, over the weeks t = 0, 1, ...: weights.decay ** t x (the xP of
    the XI, plus the captain's xP once more, plus weights.bench x the xP of
    the bench), minus rules.hit for every paid transfer (not decayed).

    Every week has a squad of rules.squad per position with at most
    rules.per_team of a team, an XI of 11 from it with rules.xi_min to
    rules.xi_max per position, and a captain from the XI. A week's squad is
    the squad before it (the first week: the owned players) minus its sells
    plus its buys. The first week's squad holds every player of
    problem.include.

    The bank starts at problem.bank and never falls below 0. A buy takes
    Candidate.buy from it. A sell adds Candidate.sell, and Candidate.buy for
    a player who is not owned at the start.

    A week's buys beyond its free transfers are paid: Week.hits. The first
    week has problem.free free transfers. A later week has what the week
    before left unused, plus 1, at most rules.banked. With problem.free None
    the first week has no limit and no hit (there is no squad yet, or the
    game sets no limit), and the second week has 1 free transfer.

    After the solve: Week.vice has the highest xP in the XI after the
    captain; Week.bench is in the order of xP, the keeper last.

    Raises RuntimeError with the solver's message when there is no solution,
    for one when the bank cannot pay for a squad.
    """
    rules, weights, players = problem.rules, problem.weights, problem.players
    n, horizon = len(players), len(players[0].xp)
    xp = np.array([one.xp for one in players]).T  # weeks x players
    # no limit: a squad's worth of free transfers this week, and 1 the next
    first = sum(rules.squad) if problem.free is None else problem.free
    # per week: squad, starter but not captain, captain and buy of each player;
    # hits, free
    width = 4 * n + 2
    index = np.arange(horizon * width).reshape(horizon, width)
    player = index[:, : 4 * n].reshape(horizon, 4, n)
    hits, free = index[:, 4 * n :].T
    gain = np.zeros(index.size)
    scale = weights.decay ** np.arange(horizon)[:, None] * xp
    gain[player[:, 0]] = weights.bench * scale
    gain[player[:, 1]] = (1 - weights.bench) * scale
    gain[player[:, 2]] = (2 - weights.bench) * scale
    gain[hits] = -rules.hit
    lower, upper = np.zeros(index.size), np.ones(index.size)
    upper[hits] = np.inf
    upper[free] = rules.banked
    lower[free[0]] = upper[free[0]] = first
    if problem.free is None:
        upper[free[1:2]] = 1
    lower[player[0, 0][np.isin([one.id for one in players], problem.include)]] = 1
    integrality = np.ones(index.size)
    # continuous: for a whole squad the XI and captain rows are totally unimodular
    integrality[player[:, 1:3]] = 0
    result = milp(
        -gain,
        constraints=_constraints(problem, player, hits, free),
        integrality=integrality,
        bounds=Bounds(lower, upper),
        options={"time_limit": 60, "mip_rel_gap": GAP},
    )
    if result.x is None:
        raise RuntimeError(result.message)
    chosen = result.x[player].round().astype(bool)
    xi = chosen[:, 1] | chosen[:, 2]
    return Plan(
        weeks=_weeks(problem, np.stack([chosen[:, 0], xi, chosen[:, 2]], 1), xp)
    )


def _constraints(
    problem: Problem, player: _Ints, hits: _Ints, free: _Ints
) -> LinearConstraint:
    """The rows of plan(); player[week, kind] are the columns of each player,
    kind 0 to 3: squad, starter but not captain, captain, buy."""
    rules, players = problem.rules, problem.players
    position = np.array([position_order(one.position) for one in players])
    team = np.array([one.team for one in players])
    owned = np.array([one.sell is not None for one in players], float)
    buy = np.array([one.buy for one in players], float)
    # shortcut: a player bought inside the plan sells at his buy price, an owned
    # one at today's sell price in every week; upgrade when prices are forecast.
    sell = np.array(
        [one.buy if one.sell is None else one.sell for one in players], float
    )
    # the bank after week t: worth - sell @ squad - rebuy @ the buys up to t
    worth, rebuy = problem.bank + sell @ owned, buy - sell
    again = rebuy != 0
    ones = np.ones(len(players))
    rows: list[_Ints] = []
    columns: list[_Ints] = []
    values: list[_Floats] = []
    low: list[float] = []
    high: list[float] = []

    def add(
        cols: _Ints, coefs: _Floats | float, lo: _Floats | float, hi: _Floats | float
    ) -> None:
        """One row per line of cols, with coefs on its columns."""
        count, size = cols.shape
        rows.append(np.repeat(np.arange(len(low), len(low) + count), size))
        columns.append(cols.ravel())
        values.append(np.broadcast_to(coefs, cols.shape).ravel())
        low.extend(np.broadcast_to(lo, count))
        high.extend(np.broadcast_to(hi, count))

    for t in range(len(player)):
        s, y, c, b = (player[t, kind] for kind in range(4))
        # a buy is in the squad now and not before; the sells follow from the squads
        if t == 0:
            add(np.stack([b, s], 1), np.array([1.0, -1.0]), -owned, np.inf)
        else:
            before = player[t - 1]
            add(np.stack([b, s, before[0]], 1), np.array([1.0, -1.0, 1.0]), 0, np.inf)
            # free: at most what the week before left unused, plus 1
            add(
                np.r_[free[t], free[t - 1], hits[t - 1], before[3]][None],
                np.r_[1.0, -1.0, -1.0, ones],
                -np.inf,
                1,
            )
        bought = player[: t + 1, 3][:, again].ravel()
        add(
            np.r_[s, bought][None],
            np.r_[sell, np.tile(rebuy[again], t + 1)],
            -np.inf,
            worth,
        )
        add(np.r_[b, free[t], hits[t]][None], np.r_[ones, -1.0, -1.0], -np.inf, 0)
        add(np.stack([y, c, s], 1), np.array([1.0, 1.0, -1.0]), -np.inf, 0)
        add(np.r_[y, c][None], 1.0, 11, 11)
        add(c[None], 1.0, 1, 1)
        quotas = zip(rules.squad, rules.xi_min, rules.xi_max, strict=True)
        for p, (quota, least, most) in enumerate(quotas):
            add(s[position == p][None], 1.0, quota, quota)
            add(np.r_[y[position == p], c[position == p]][None], 1.0, least, most)
        for club in np.unique(team):
            add(s[team == club][None], 1.0, 0, rules.per_team)
    matrix = coo_array(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
        shape=(len(low), int(free[-1]) + 1),  # the last free is the last column
    )
    return LinearConstraint(matrix.tocsr(), low, high)


def _weeks(problem: Problem, chosen: _Bools, xp: _Floats) -> tuple[Week, ...]:
    """The weeks of a solution; chosen[week, kind], kind 0 to 2: squad, XI,
    captain."""
    rules, players = problem.rules, problem.players
    ids = [one.id for one in players]
    keeper = np.array([one.position == "GKP" for one in players])
    held = np.array([one.sell is not None for one in players])
    left = problem.free
    weeks: list[Week] = []
    for t in range(len(xp)):
        points, squad, xi, captain = xp[t], chosen[t, 0], chosen[t, 1], chosen[t, 2]
        bought = squad & ~held
        moves = int(bought.sum())
        # by the game's rule: the solver may pay a hit early to bank a transfer
        paid = 0 if left is None else max(moves - left, 0)
        left = 1 if left is None else min(rules.banked, max(left - moves, 0) + 1)
        best = int(np.argmax(captain))
        starters = np.flatnonzero(xi)
        others = starters[starters != best]
        bench = np.flatnonzero(squad & ~xi)
        bench = bench[np.lexsort((-points[bench], keeper[bench]))]
        weeks.append(
            Week(
                xi=tuple(ids[i] for i in starters),
                bench=tuple(ids[i] for i in bench),
                captain=ids[best],
                vice=ids[others[np.argmax(points[others])]],
                buys=tuple(ids[i] for i in np.flatnonzero(bought)),
                sells=tuple(ids[i] for i in np.flatnonzero(held & ~squad)),
                hits=paid,
                expected=float(points[xi].sum() + points[best]) - rules.hit * paid,
            )
        )
        held = squad
    return tuple(weeks)
