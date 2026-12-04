"""The planner: transfers, lineup and captain for the next gameweeks, as one program.

Pure. It builds the matrices with numpy and calls scipy's solver itself
(research/DESIGN.md sections 4 and 10). Every value here is plain frozen data
of ids and numbers: dataclasses.asdict() of it goes into JSON.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from lazyfpl.domain.models import position_order

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from lazyfpl.domain.ids import PlayerId, Price
    from lazyfpl.domain.models import POSITIONS

type Quota = tuple[int, int, int, int]  # GKP, DEF, MID, FWD
type Kind = Literal["wildcard", "freehit", "bboost", "3xc"]  # the game's own names
type _Floats = npt.NDArray[np.float64]
type _Ints = npt.NDArray[np.int64]
type _Bools = npt.NDArray[np.bool_]
type _Row = tuple[_Ints, _Floats | float, _Floats | float, _Floats | float]

GAP = 1e-3  # the solver stops within this share of the best objective


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Rules:
    squad: Quota = (2, 5, 5, 3)
    xi_min: Quota = (1, 3, 2, 1)
    xi_max: Quota = (1, 5, 5, 3)
    per_team: int = 3  # most players of one club in a squad
    hit: int = 4  # points for a transfer beyond the free ones
    banked: int = 5  # most free transfers held; 2 before 2024-25
    # after a wildcard or free hit the free transfers are what they were before
    # it; False: 1, the rule before 2024-25
    chip_keeps_free: bool = True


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
class Chip:
    kind: Kind
    weeks: tuple[bool, ...]  # the planned weeks in which it may be played
    reserve: float = 0.0  # points it must gain to be played: its worth after the plan


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Problem:
    players: tuple[Candidate, ...]  # each with an xp for every planned gameweek
    bank: Price  # money outside the squad; the whole budget when nobody is owned
    free: int | None  # free transfers in the first week; None: no limit in it
    include: tuple[PlayerId, ...] = ()  # players the first week's squad must hold
    chips: tuple[Chip, ...] = ()  # the chips in hand, each playable once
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
    chip: Kind | None = None  # the chip played in the week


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

    Chips: a chip of problem.chips is played in at most one week, a week
    where its `weeks` is set, and a week has at most one chip: Week.chip. A
    played chip takes its reserve off the objective (not decayed), and
    Week.expected counts the points it adds.
    - "3xc": the captain's xP counts a third time in that week.
    - "bboost": the bench's xP counts in full in that week.
    - "wildcard": that week's buys are free: no hit and no limit.
    - "freehit": that week is played by a squad of its own: any squad of the
      rules that costs, each player at his sell price (Candidate.sell, or
      Candidate.buy when it is None), at most the bank plus what the held
      squad raises at those prices. The held squad makes no transfer in that
      week, and the next week starts from it. The week's Week.buys and
      Week.sells are the moves from the held squad to the week's squad, with
      no hit.
    After a wildcard or a free hit the next week has the free transfers that
    week had under rules.chip_keeps_free, and 1 without it.

    After the solve: Week.vice has the highest xP in the XI after the
    captain; Week.bench is in the order of xP, the keeper last.

    Raises RuntimeError with the solver's message when there is no solution,
    for one when the bank cannot pay for a squad.
    """
    problem = _useful(problem)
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
    extra, play, size = _chip_columns(problem, horizon, n, index.size)
    # the squad that plays a week: the free hit's own, or the squad held
    played = np.where(extra[:, 2] >= 0, extra[:, 2], player[:, 0])
    gain = np.zeros(size)
    scale = weights.decay ** np.arange(horizon)[:, None] * xp
    gain[played] = weights.bench * scale
    gain[player[:, 1]] = (1 - weights.bench) * scale
    gain[player[:, 2]] = (2 - weights.bench) * scale
    # a triple captain and a boosted bench player, above the bench share
    for kind, share in ((0, 3.0), (1, 1.0)):
        cols = extra[:, kind]
        gain[cols[cols >= 0]] = ((share - weights.bench) * scale)[cols >= 0]
    gain[hits] = -rules.hit
    reserve = np.array([chip.reserve for chip in problem.chips])
    gain[play[play >= 0]] = -reserve[np.nonzero(play >= 0)[0]]
    lower, upper = np.zeros(size), np.ones(size)
    upper[hits] = np.inf
    upper[free] = rules.banked
    lower[free[0]] = upper[free[0]] = first
    if problem.free is None:
        upper[free[1:2]] = 1
    lower[played[0][np.isin([one.id for one in players], problem.include)]] = 1
    integrality = np.ones(size)
    # continuous: for a whole squad and whole chips the XI, captain, triple
    # captain and boosted bench rows have whole vertices (see _chip_columns)
    integrality[player[:, 1:3]] = 0
    lined = extra[:, :2]
    integrality[lined[lined >= 0]] = 0
    result = milp(
        -gain,
        constraints=_constraints(problem, player, hits, free, extra, play),
        integrality=integrality,
        bounds=Bounds(lower, upper),
        options={"time_limit": 60, "mip_rel_gap": GAP},
    )
    if result.x is None:
        raise RuntimeError(result.message)
    on = result.x.round() > 0
    taken = (extra >= 0) & on[extra]
    captain = on[player[:, 2]] | taken[:, 0]
    xi = on[player[:, 1]] | captain
    chips = [
        next(
            (
                one.kind
                for one, col in zip(problem.chips, cols, strict=True)
                if col >= 0 and on[col]
            ),
            None,
        )
        for cols in play.T
    ]
    chosen = np.stack([on[played], xi, captain], 1)
    return Plan(weeks=_weeks(problem, chosen, xp, on[player[:, 0]], chips))


def _useful(problem: Problem) -> Problem:
    """problem without the players that some best plan does without.

    Such a player is not owned and not in problem.include, and has at least
    min(rules.per_team, the squad quota of his position) dominators: players
    of his team and position, not owned, whose buy price is at most his and
    whose xP is at least his in every week; on a tie the earlier one
    dominates. A plan that holds him in weeks where a dominator is not held
    can hold the dominator in those weeks instead, in the squad held or a
    free hit's: the counts per team and position stay, no buy is added, the
    bank does not fall (an unowned player sells at his buy price), and the
    objective does not fall. So a best plan holds him only with all his
    dominators, more than his team or position allows.
    """
    players = problem.players
    xp = np.array([one.xp for one in players])
    buy = np.array([one.buy for one in players])
    team = np.array([one.team for one in players])
    position = np.array([position_order(one.position) for one in players])
    unowned = np.array([one.sell is None for one in players])
    # better[q, p]: q costs at most p and has at least his xP in every week
    better = (xp[:, None] >= xp[None]).all(2) & (buy[:, None] <= buy[None])
    order = np.arange(len(players))
    dominates = (
        better
        & ~(better.T & (order[:, None] >= order[None]))
        & (team[:, None] == team[None])
        & (position[:, None] == position[None])
        & unowned[:, None]
    )
    most = np.minimum(problem.rules.per_team, np.array(problem.rules.squad)[position])
    useless = unowned & (dominates.sum(0) >= most)
    useless &= ~np.isin([one.id for one in players], problem.include)
    return dataclasses.replace(
        problem,
        players=tuple(
            one for one, out in zip(players, useless, strict=True) if not out
        ),
    )


def _chip_columns(
    problem: Problem, horizon: int, n: int, start: int
) -> tuple[_Ints, _Ints, int]:
    """The chips' columns from `start`, and the number of columns after them.

    extra[week, kind] are n columns, kind 0 to 2: the triple captain (a captain
    whose xP counts a third time), a boosted bench player, the free hit's
    squad; -1 in a week where no chip of that kind may be played. play[chip,
    week] is the chip's 0/1 column, -1 where it may not be played.

    The triple captain and the boosted bench are continuous. Given whole
    squads and chips, a week without a bench boost has its boosted bench at 0,
    and its XI and captain rows split into two laminar families (player within
    position within XI; triple captain within captain): totally unimodular. A
    week with one has every squad player in the XI or the boosted bench, which
    fixes the bench by the XI: the rows of the week without chips.
    """
    may = np.array([chip.weeks for chip in problem.chips], bool).reshape(-1, horizon)
    play = np.full(may.shape, -1)
    play[may] = start + np.arange(int(may.sum()))
    size = start + int(may.sum())
    kinds = np.array([chip.kind for chip in problem.chips], np.str_)
    extra = np.full((horizon, 3, n), -1)
    for k, kind in enumerate(("3xc", "bboost", "freehit")):
        weeks = may[kinds == kind].any(0)
        count = int(weeks.sum()) * n
        extra[weeks, k] = (size + np.arange(count)).reshape(-1, n)
        size += count
    return extra, play, size


def _constraints(
    problem: Problem,
    player: _Ints,
    hits: _Ints,
    free: _Ints,
    extra: _Ints,
    play: _Ints,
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
    big = sum(rules.squad)  # more buys than a week can make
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
        s, y, c, b, triple, boost, own = np.r_[player[t], extra[t]]
        squad = own if own[0] >= 0 else s  # the squad that plays the week
        # a buy is in the squad now and not before; the sells follow from the squads
        if t == 0:
            add(np.stack([b, s], 1), np.array([1.0, -1.0]), -owned, np.inf)
        else:
            before = player[t - 1]
            add(np.stack([b, s, before[0]], 1), np.array([1.0, -1.0, 1.0]), 0, np.inf)
            # free: at most what the week before left unused, plus 1; after a
            # wildcard or free hit, what that week had (or 1)
            chipped = _chips(problem, play, t - 1, "wildcard", "freehit")
            add(
                np.r_[free[t], free[t - 1], hits[t - 1], before[3], chipped][None],
                np.r_[1.0, -1.0, -1.0, ones, np.full(chipped.size, -big)],
                -np.inf,
                1,
            )
        bought = player[: t + 1, 3][:, again].ravel()
        add(
            np.r_[squad, bought][None],
            np.r_[sell, np.tile(rebuy[again], t + 1)],
            -np.inf,
            worth,
        )
        wild = _chips(problem, play, t, "wildcard")  # a wildcard's buys are free
        add(
            np.r_[b, free[t], hits[t], wild][None],
            np.r_[ones, -1.0, -1.0, np.full(wild.size, -big)],
            -np.inf,
            0,
        )
        # the XI: starters, captain and, when it may be played, the triple captain
        xi = np.stack([y, c, *([triple] if triple[0] >= 0 else [])])
        lined = np.r_[xi, *([[boost]] if boost[0] >= 0 else []), [squad]]
        add(lined.T, np.r_[np.ones(len(lined) - 1), -1.0], -np.inf, 0)
        add(xi.ravel()[None], 1.0, 11, 11)
        add(xi[1:].ravel()[None], 1.0, 1, 1)
        quotas = zip(rules.squad, rules.xi_min, rules.xi_max, strict=True)
        for p, (quota, least, most) in enumerate(quotas):
            add(s[position == p][None], 1.0, quota, quota)
            add(xi[:, position == p].ravel()[None], 1.0, least, most)
        for club in np.unique(team):
            add(s[team == club][None], 1.0, 0, rules.per_team)
        for row in _chip_rows(problem, player, free, extra, play, t):
            add(*row)
    # a chip is played at most once, and a week has at most one chip
    for cols in (*play, *play.T):
        if (cols >= 0).sum() > 1:
            add(cols[cols >= 0][None], 1.0, 0, 1)
    matrix = coo_array(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
        shape=(
            len(low),
            max(int(free[-1]), int(extra.max()), int(play.max(initial=-1))) + 1,
        ),
    )
    return LinearConstraint(matrix.tocsr(), low, high)


def _chips(problem: Problem, play: _Ints, t: int, *names: Kind) -> _Ints:
    """The 0/1 columns of the chips of these kinds that may be played in week t."""
    kinds = np.array([chip.kind for chip in problem.chips], np.str_)
    cols = play[np.isin(kinds, names), t]
    return cols[cols >= 0]


def _chip_rows(
    problem: Problem,
    player: _Ints,
    free: _Ints,
    extra: _Ints,
    play: _Ints,
    t: int,
) -> list[_Row]:
    """The rows of plan() that only chips need in week t, as _constraints adds
    them; extra and play as from _chip_columns()."""
    rules, players = problem.rules, problem.players
    position = np.array([position_order(one.position) for one in players])
    team = np.array([one.team for one in players])
    ones, big = np.ones(len(players)), sum(rules.squad)
    s, b = player[t, 0], player[t, 3]
    triple, boost, own = extra[t]
    rows: list[_Row] = []
    after = _chips(problem, play, t - 1, "wildcard", "freehit") if t else play[:0, 0]
    if after.size and rules.chip_keeps_free:
        # after a wildcard or free hit: at most the free transfers of its week
        most = np.full(after.size, rules.banked)
        cols = np.r_[free[t], free[t - 1], after][None]
        rows.append((cols, np.r_[1.0, -1.0, most], -np.inf, rules.banked))
    elif after.size:  # or 1
        most = np.full(after.size, rules.banked - 1)
        rows.append(
            (np.r_[free[t], after][None], np.r_[1.0, most], -np.inf, rules.banked)
        )
    if triple[0] >= 0:  # a triple captain only with a "3xc"
        tripled = _chips(problem, play, t, "3xc")
        coefs = np.r_[ones, -np.ones(tripled.size)]
        rows.append((np.r_[triple, tripled][None], coefs, 0, 0))
    if boost[0] >= 0:  # a bench boost boosts the whole bench
        boosted = _chips(problem, play, t, "bboost")
        coefs = np.r_[ones, np.full(boosted.size, 11 - big)]
        rows.append((np.r_[boost, boosted][None], coefs, 0, 0))
    if own[0] >= 0:
        hit = _chips(problem, play, t, "freehit")
        # without a free hit the squad held plays; with one it makes no transfer
        gate = np.broadcast_to(hit, (len(players), hit.size))
        coefs = np.r_[1.0, -1.0, -np.ones(hit.size)]
        rows.append((np.column_stack([own, s, gate]), coefs, -np.inf, 0))
        rows.append((np.column_stack([s, own, gate]), coefs, -np.inf, 0))
        rows.append(
            (np.r_[b, hit][None], np.r_[ones, np.full(hit.size, big)], -np.inf, big)
        )
        rows.extend(
            (own[position == p][None], 1.0, quota, quota)
            for p, quota in enumerate(rules.squad)
        )
        rows.extend(
            (own[team == club][None], 1.0, 0, rules.per_team)
            for club in np.unique(team)
        )
    return rows


def _weeks(
    problem: Problem,
    chosen: _Bools,
    xp: _Floats,
    held: _Bools,
    chips: Sequence[Kind | None],
) -> tuple[Week, ...]:
    """The weeks of a solution; chosen[week, kind], kind 0 to 2: squad, XI,
    captain."""
    rules, players = problem.rules, problem.players
    ids = [one.id for one in players]
    keeper = np.array([one.position == "GKP" for one in players])
    before = np.array([one.sell is not None for one in players])
    left = problem.free
    weeks: list[Week] = []
    for t in range(len(xp)):
        points, squad, xi, captain = xp[t], chosen[t, 0], chosen[t, 1], chosen[t, 2]
        chip = chips[t]
        bought = squad & ~before
        moves = int(bought.sum())
        if chip in {"wildcard", "freehit"}:
            paid = 0
            left = left if rules.chip_keeps_free and left is not None else 1
        else:
            # by the game's rule: the solver may pay a hit early to bank a transfer
            paid = 0 if left is None else max(moves - left, 0)
            left = 1 if left is None else min(rules.banked, max(left - moves, 0) + 1)
        best = int(np.argmax(captain))
        starters = np.flatnonzero(xi)
        others = starters[starters != best]
        bench = np.flatnonzero(squad & ~xi)
        bench = bench[np.lexsort((-points[bench], keeper[bench]))]
        bonus = (
            points[best]
            if chip == "3xc"
            else points[bench].sum()
            if chip == "bboost"
            else 0.0
        )
        weeks.append(
            Week(
                xi=tuple(ids[i] for i in starters),
                bench=tuple(ids[i] for i in bench),
                captain=ids[best],
                vice=ids[others[np.argmax(points[others])]],
                buys=tuple(ids[i] for i in np.flatnonzero(bought)),
                sells=tuple(ids[i] for i in np.flatnonzero(before & ~squad)),
                hits=paid,
                expected=float(points[xi].sum() + points[best] + bonus)
                - rules.hit * paid,
                chip=chip,
            )
        )
        before = held[t]
    return tuple(weeks)
