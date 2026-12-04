"""Phase 2 season simulator: replay seasons under the real scoring rules.

Each gameweek a MILP (scipy, HiGHS) picks the squad, the XI per horizon and
the captain from a forecast. The real rules then score the gameweek:
auto-subs in bench order, the vice-captain when the captain does not play.
A port of research/scratch/season_sim.py (solve, score and Sim.play in
"season" mode) that reads the tables of research.pipeline.weeks.

Rules() are the rules of the old simulator: one free transfer, no chips,
and every price is the player's last value before the deadline.

shortcut: the assistant-manager chip of 2024-25 is not played.

Run the old-rule check from the repo root, after research.pipeline.export:

    uv run python -m research.pipeline.season
"""

from __future__ import annotations

import dataclasses
import sys
from typing import TYPE_CHECKING, Protocol

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from lazyfpl.domain.planner import Chip
from research.pipeline.weeks import DEV, FORECASTS, OUT, SQUAD, load

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from lazyfpl.domain.planner import Kind
    from research.pipeline.weeks import Player, Week

type Floats = npt.NDArray[np.float64]
type Ints = npt.NDArray[np.int64]
type Bools = npt.NDArray[np.bool_]

XI_MIN, XI_MAX = (1, 3, 2, 1), (1, 5, 5, 3)  # GKP, DEF, MID, FWD in an XI
BUDGET = 1000.0  # tenths of a million
HIT = 4.0  # points for a transfer beyond the free ones
BANK_FROM = "2024-25"  # from this season 5 free transfers can be held, before it 2
# gameweeks and points of Rules() on "base" over weeks.DEV from GW6:
# research/scratch/season_sim_rules.json, "1 FT, no bank, no hits"
OLD_RULES = (98, 6203.0)
# season -> its chips: kind, first and last gameweek it can be played in
# (research/DATA.md section 8)
CHIPS: Mapping[str, tuple[tuple[Kind, int, int], ...]] = {
    "2022-23": (
        ("wildcard", 2, 16),
        ("wildcard", 18, 38),
        ("freehit", 2, 38),
        ("bboost", 1, 38),
        ("3xc", 1, 38),
    ),
    "2023-24": (
        ("wildcard", 2, 20),
        ("wildcard", 21, 38),
        ("freehit", 2, 38),
        ("bboost", 1, 38),
        ("3xc", 1, 38),
    ),
    "2024-25": (
        ("wildcard", 2, 19),
        ("wildcard", 20, 38),
        ("freehit", 2, 38),
        ("bboost", 1, 38),
        ("3xc", 1, 38),
    ),
    "2025-26": (
        ("wildcard", 2, 19),
        ("wildcard", 20, 38),
        ("freehit", 2, 19),
        ("freehit", 20, 38),
        ("bboost", 1, 19),
        ("bboost", 20, 38),
        ("3xc", 1, 19),
        ("3xc", 20, 38),
    ),
}
TOPPED_UP = ("2025-26", 16)  # every manager's free transfers were set to 5
_LINK = np.array([1.0, -1.0])  # member - its container in [-1, 0]: no member alone


@dataclasses.dataclass(frozen=True, kw_only=True)
class Rules:
    bank: bool = False  # an unused free transfer is kept for a later week
    hits: bool = False  # transfers beyond the free ones are allowed, at HIT each
    bench_weight: float = 0.1  # weight of the bench in the objective, see solve()
    real_prices: bool = False  # the prices of the game and its sell rule, see play()
    banked: int = 1  # most free transfers in hand; play() sets it for the policy
    chips: bool = False  # the season's CHIPS are in hand, see play()


@dataclasses.dataclass(frozen=True, kw_only=True)
class Score:
    total: float  # the XI after auto-subs, plus the captain's extra points
    xi: float  # the picked XI, before auto-subs
    autosubs: float  # what the auto-subs added
    captain: float  # the extra points of the captain, or of the vice-captain


@dataclasses.dataclass(frozen=True, kw_only=True)
class Played:
    season: str
    gameweek: int
    points: float  # Score.total minus HIT for every paid transfer
    xi: float  # Score.xi
    autosubs: float  # Score.autosubs
    captain: float  # Score.captain
    transfers: int  # players bought; 0 in the week a squad is built
    hits: int  # transfers paid for
    # forecast name -> horizon-1 xP of the XI plus the captain's once more,
    # for every forecast of the week: the pick valued by each yardstick
    valued: Mapping[str, float]
    chip: Kind | None = None  # the chip played


class Policy(Protocol):
    """Picks the squad, the XI and the captain of one gameweek, as solve() does,
    and the chip to play, or None.

    chips are the chips in hand that can be played in a horizon of xp:
    Chip.weeks says in which horizons, and Chip.reserve is 1.0 when the chip
    can still be played after the last horizon and 0.0 when it cannot (a
    policy puts its own reserve in its place). () without rules.chips.
    """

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
        chips: Sequence[Chip],
    ) -> tuple[Bools, Bools, int, Kind | None]: ...


def solve(
    xp: Floats,
    *,
    position: Ints,
    team: Ints,
    price: Floats,
    budget: float,
    owned: Bools,
    free: int | None,
    rules: Rules,
    chips: Sequence[Chip],
) -> tuple[Bools, Bools, int, None]:
    """The best squad, XI and captain for one gameweek, as a MILP.

    xp is players x horizons; the other arrays are per player. free is the
    number of free transfers, None when there is no squad yet (any 15).

    Maximises, with b = rules.bench_weight: b x the squad's xP over all
    horizons, plus (1 - b) x the XI's xP in each horizon, plus the captain's
    xP in horizon 1, minus HIT x the paid transfers.

    Subject to: weeks.SQUAD players per position; at most 3 of a team; price
    within budget; with a squad, at least 15 - free - paid of the owned
    players are kept, and paid is 0 unless rules.hits; in each horizon an XI
    of 11 from the squad with XI_MIN to XI_MAX per position; one captain,
    from the XI of horizon 1.

    Returns the squad mask, the XI mask of horizon 1, the captain's index and
    None: it plays no chip, whatever `chips` holds. Raises RuntimeError with
    the solver's message when there is no solution.
    """
    del chips  # solve() plays no chip: the fourth value is None
    n, horizons = xp.shape
    captains = n * (1 + horizons)  # after the squad and an XI per horizon
    gain = np.zeros(captains + n + 1)  # the last variable counts the paid transfers
    gain[-1] = -HIT
    gain[:n] += rules.bench_weight * xp.sum(1)
    for h in range(horizons):
        gain[n * (1 + h) : n * (2 + h)] = (1 - rules.bench_weight) * xp[:, h]
    gain[captains:-1] = xp[:, 0]
    paid = 15.0 if rules.hits and free is not None else 0.0
    result = milp(
        -gain,
        constraints=_constraints(
            horizons,
            position=position,
            team=team,
            price=price,
            budget=budget,
            owned=owned,
            free=free,
        ),
        integrality=np.ones(gain.size),
        bounds=Bounds(0, np.r_[np.ones(gain.size - 1), paid]),
        options={"time_limit": 60, "mip_rel_gap": 1e-4},
    )
    if result.x is None:
        raise RuntimeError(result.message)
    chosen = result.x.round().astype(bool)
    return chosen[:n], chosen[n : 2 * n], int(np.argmax(result.x[captains:-1])), None


def _constraints(
    horizons: int,
    *,
    position: Ints,
    team: Ints,
    price: Floats,
    budget: float,
    owned: Bools,
    free: int | None,
) -> LinearConstraint:
    """The rows of solve() in the old simulator's order: HiGHS picks among
    near-equal optima by the order of the rows."""
    n = position.size
    size = n * (2 + horizons) + 1
    players = np.arange(n)
    rows: list[tuple[Ints, Floats]] = []  # the columns and coefficients of a row
    low: list[float] = []
    high: list[float] = []

    def add(columns: Ints, lo: float, hi: float, values: Floats | None = None) -> None:
        rows.append((columns, np.ones(columns.size) if values is None else values))
        low.append(lo)
        high.append(hi)

    def link(member: int, container: int) -> None:
        for i in players:
            add(np.array([member + i, container + i]), -1, 0, _LINK)

    for p, quota in enumerate(SQUAD):
        add(players[position == p], quota, quota)
    for t in np.unique(team):
        add(players[team == t], 0, 3)
    add(players, 0, budget, price)
    if free is not None:
        add(np.r_[players[owned], size - 1], 15 - free, 30)
    for h in range(horizons):
        xi = n * (1 + h)
        add(xi + players, 11, 11)
        for p in range(4):
            add(xi + players[position == p], XI_MIN[p], XI_MAX[p])
        link(xi, 0)
    captains = n * (1 + horizons)
    add(captains + players, 1, 1)
    link(captains, n)
    columns = [row for row, _ in rows]
    rows_of = np.repeat(np.arange(len(rows)), [row.size for row in columns])
    matrix = coo_array(
        (
            np.concatenate([values for _, values in rows]),
            (rows_of, np.concatenate(columns)),
        ),
        shape=(len(rows), size),
    )
    return LinearConstraint(matrix.tocsr(), low, high)


def score(
    xi: Sequence[int],
    bench: Sequence[int],
    *,
    captain: int,
    vice: int,
    points: Floats,
    minutes: Floats,
    position: Ints,
    chip: Kind | None = None,  # the chip played, scored as play() says
) -> Score:
    """The real scoring of one gameweek, for player indices into the arrays.

    bench is in substitution order: the outfield players, then the keeper.
    A bench player who played replaces the first XI player who did not,
    when the XI still has XI_MIN to XI_MAX per position after the swap. The
    captain's points count twice; when he did not play, the vice-captain's
    do; when neither played, nobody's.
    """
    boost = chip == "bboost"
    team = list(xi)
    count = np.bincount(position[team], minlength=4)
    for sub in bench:
        if boost or minutes[sub] <= 0:
            continue
        for slot, player in enumerate(team):
            if minutes[player] > 0:
                continue
            after = count.copy()
            after[position[player]] -= 1
            after[position[sub]] += 1
            if all(XI_MIN[p] <= after[p] <= XI_MAX[p] for p in range(4)):
                team[slot], count = sub, after
                break
    picked, fielded = float(points[list(xi)].sum()), float(points[team].sum())
    benched = float(points[list(bench)].sum()) if boost else 0.0
    extra = float(next((points[p] for p in (captain, vice) if minutes[p] > 0), 0.0))
    extra *= 2 if chip == "3xc" else 1
    return Score(
        total=fielded + benched + extra,
        xi=picked,
        autosubs=fielded - picked,
        captain=extra,
    )


def sell(bought: float, cost: float) -> float:
    """What an owned player raises, in tenths of a million.

    The cost he was bought at plus half of the rise since, the half rounded
    down to a whole tenth; his cost now when it is below the cost he was
    bought at.
    """
    return min(cost, bought + (cost - bought) // 2)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Held:
    squad: Mapping[int, Player]  # id -> his last record
    bought: Mapping[int, float]  # id -> the price he was bought at
    bank: float
    free: int
    chips: tuple[tuple[Kind, int, int], ...]  # in hand, as in CHIPS


def play(
    weeks: Sequence[Week],
    *,
    rules: Rules,
    policy: Policy = solve,
    forecast: str = "base",
    first: int = 1,
    noise: float = 0.0,
    seed: int = 0,
) -> list[Played]:
    """Replay `weeks` (in time order) with one squad per season.

    One Played per week with gameweek >= first; earlier weeks are skipped.
    The first played week of a season builds a squad from BUDGET with no
    transfer counted. After it, the budget is the bank (what the last pick
    left) plus the current price of the owned players, and there is 1 free
    transfer. Under rules.bank an unused free transfer is kept, up to 2 in
    hand, and up to 5 from BANK_FROM. Under rules.hits more transfers are
    allowed, each paid with HIT points. The policy gets the rules with
    banked set to the most free transfers in hand that week: 1, 2 or 5.

    The pick is policy() on xp[forecast] of week.players. An owned player
    with no forecast this week stays in the problem with an xP of 0 and his
    last known position, team and price; his points and minutes come from
    week.others, 0 without an entry. Vice-captain: the XI player with the
    best horizon-1 xP who is not the captain. Bench: the outfield players
    by horizon-1 xP, best first, then the keeper.

    Without rules.real_prices every price is Player.price, bought or sold.
    Under rules.real_prices the prices are those of the game: a player is
    bought at Player.cost, and an owned player counts, in the budget and in
    the pick, at sell(the cost he was bought at, his cost now). A player
    without a cost is then handled like a player without a forecast: he is
    not offered to the policy; when owned he stays with an xP of 0 and his
    last cost, and scores the points and minutes of his own record.

    With noise > 0 a season does not start from the policy's own squad. The
    first squad is then solve()'s squad from BUDGET on xp[forecast] plus
    normal noise of sd `noise` per player and horizon, drawn from
    np.random.default_rng([seed, the season's first year]); the policy plays
    that first week from it like any later week, with 1 free transfer. One
    (noise, seed) pair is one path through the seasons.

    Under rules.chips the season starts with its CHIPS in hand, and the
    policy gets those it can play in a horizon (see Policy). A chip is in
    hand until it is played or its last gameweek has passed. The chip the
    policy returns is played by the game's rules and is in Played.chip:
    - "3xc": the captain's points count three times; the vice-captain's
      when the captain did not play.
    - "bboost": the points of the bench are added.
    - "wildcard": no transfer of the week is paid for.
    - "freehit": the week is played with the returned squad, which must fit
      the budget as any pick; no transfer is paid for; the squad held
      before, the prices it was bought at and the bank stay as they were.
    After a wildcard or a free hit the free transfers are those the week
    had, and 1 in the seasons before BANK_FROM. In the gameweek TOPPED_UP
    the week has 5 free transfers, whatever was in hand. Played.valued does
    not count a chip. Raises RuntimeError when the policy returns a chip
    that is not among those it was given, or one that cannot be played in
    the first horizon. The noisy first squad is built without a chip.
    """
    played: list[Played] = []
    held: _Held | None = None
    season = None
    for week in weeks:
        if week.season != season:
            season, held = week.season, None
        if week.gameweek >= first:
            if held is None and noise:
                rng = np.random.default_rng([seed, int(week.season[:4])])
                start = _Noisy(noise=noise, rng=rng)
                # the noisy pick is thrown away, only its squad is kept
                _, held = _play(
                    week, None, rules=rules, policy=start, forecast=forecast
                )
            one, held = _play(week, held, rules=rules, policy=policy, forecast=forecast)
            played.append(one)
    return played


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Noisy:
    """A Policy: solve() on xp plus normal noise of sd `noise` from `rng`."""

    noise: float
    rng: np.random.Generator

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
        chips: Sequence[Chip],
    ) -> tuple[Bools, Bools, int, None]:
        return solve(
            xp + self.rng.normal(0.0, self.noise, xp.shape),
            position=position,
            team=team,
            price=price,
            budget=budget,
            owned=owned,
            free=free,
            rules=rules,
            chips=chips,
        )


def _players(week: Week, held: Mapping[int, Player], *, real: bool) -> list[Player]:
    """week.players and the held players without a forecast, by id.

    Under real prices a player without a cost is left out, and a held one
    comes back from his held record, scoring his own points and minutes.
    """
    present = {p.id: p for p in week.players if not real or p.cost is not None}
    scores = week.others | {p.id: (p.points, p.minutes) for p in week.players}
    for id_, player in held.items():
        if id_ not in present:
            points, minutes = scores.get(id_, (0.0, 0.0))
            update = {"xp": {}, "points": points, "minutes": minutes}
            present[id_] = player.model_copy(update=update)
    return [present[id_] for id_ in sorted(present)]


def _play(
    week: Week, held: _Held | None, *, rules: Rules, policy: Policy, forecast: str
) -> tuple[Played, _Held]:
    """One week of play(): the pick, its score and what the season carries on."""
    players = _players(week, held.squad if held else {}, real=rules.real_prices)
    position = np.array([p.position for p in players], dtype=np.int64)
    bought = held.bought if held else {}
    price = (
        _prices(players, bought)
        if rules.real_prices
        else np.array([p.price for p in players])
    )
    points = np.array([p.points for p in players])
    xp = {  # an owned player without a forecast gets 0 in every horizon
        name: np.array([p.xp.get(name, (0.0,) * horizons) for p in players])
        for name, horizons in FORECASTS.items()
    }
    owned = np.array([held is not None and p.id in held.squad for p in players])
    budget = held.bank + price[owned].sum() if held else BUDGET
    cap = (5 if week.season >= BANK_FROM else 2) if rules.bank else 1
    free = held.free if held else None
    if held and (week.season, week.gameweek) == TOPPED_UP:
        free = cap  # 5 under rules.bank; without it 1, what is in hand anyway
    hand = held.chips if held else (CHIPS[week.season] if rules.chips else ())
    horizons = range(week.gameweek, week.gameweek + xp[forecast].shape[1])
    squad, picked, captain, chip = policy(
        xp[forecast],
        position=position,
        team=np.array([p.team for p in players], dtype=np.int64),
        price=price,
        budget=budget,
        owned=owned,
        free=free,
        rules=dataclasses.replace(rules, banked=cap),
        chips=[
            Chip(
                kind=kind,
                weeks=tuple(start <= gameweek <= end for gameweek in horizons),
                reserve=1.0 if end > horizons[-1] else 0.0,
            )
            for kind, start, end in hand
            if start <= horizons[-1] and end >= horizons[0]
        ],
    )
    used = next(
        (one for one in hand if one[0] == chip and one[1] <= week.gameweek <= one[2]),
        None,
    )
    if chip is not None and used is None:
        msg = f"{chip} cannot be played in {week.season} GW{week.gameweek}"
        raise RuntimeError(msg)
    first = xp[forecast][:, 0]
    xi = np.flatnonzero(picked)
    vice = next(i for i in xi[np.argsort(-first[xi], kind="stable")] if i != captain)
    rest = np.flatnonzero(squad & ~picked)
    outfield = rest[position[rest] != 0]
    bench = np.r_[
        outfield[np.argsort(-first[outfield], kind="stable")], rest[position[rest] == 0]
    ]
    result = score(
        xi.tolist(),
        bench.tolist(),
        captain=captain,
        vice=int(vice),
        points=points,
        minutes=np.array([p.minutes for p in players]),
        position=position,
        chip=chip,
    )
    swapped = chip in {"wildcard", "freehit"}  # buys are free, see play()
    moved = int((squad & ~owned).sum()) if free is not None else 0
    paid = max(0, moved - free) if free is not None and not swapped else 0
    if free is None:
        after = 1
    elif swapped:
        after = free if week.season >= BANK_FROM else 1
    else:
        after = min(cap, max(free - moved, 0) + 1)
    hand = tuple(one for one in hand if one != used)
    one = Played(
        season=week.season,
        gameweek=week.gameweek,
        points=result.total - HIT * paid,
        xi=result.xi,
        autosubs=result.autosubs,
        captain=result.captain,
        transfers=moved,
        hits=paid,
        valued={
            name: float(values[xi, 0].sum() + values[captain, 0])
            for name, values in xp.items()
        },
        chip=chip,
    )
    if chip == "freehit" and held:
        # the held squad comes back, with this week's records
        records = {p.id: p for p in players if p.id in held.squad}
        return one, dataclasses.replace(held, squad=records, free=after, chips=hand)
    # a free hit in the week a squad is built has none to go back to: it is kept
    return one, _Held(
        squad={players[i].id: players[i] for i in np.flatnonzero(squad)},
        bought={
            players[i].id: bought.get(players[i].id, float(price[i]))
            for i in np.flatnonzero(squad)
        },
        bank=budget - price[squad].sum(),
        free=after,
        chips=hand,
    )


def _prices(players: Sequence[Player], bought: Mapping[int, float]) -> Floats:
    """Real prices: Player.cost, or sell() of it for a player in `bought`."""
    # no cost is None here: _players keeps a held player's last cost
    cost = np.array([p.cost for p in players], dtype=np.float64).tolist()
    return np.array(
        [
            sell(bought[p.id], now) if p.id in bought else now
            for p, now in zip(players, cost, strict=True)
        ]
    )


def main() -> None:
    """The old-rule check: weeks.DEV from GW6 under Rules() on "base".

    Loads weeks.OUT. Prints one line per season (gameweeks, points) and the
    totals, then a "pass" or "fail" line for each of: the gameweeks count
    OLD_RULES[0]; the points sum to OLD_RULES[1]. Exits with status 1 on a
    fail.
    """
    dev = [week for week in load(OUT) if week.season in DEV]
    played = play(dev, rules=Rules(), first=6)
    write = sys.stdout.write
    for name in DEV:
        mine = [one.points for one in played if one.season == name]
        write(f"{name}  {len(mine)} gameweeks  {sum(mine):.0f} points\n")
    gameweeks, points = len(played), sum(one.points for one in played)
    write(f"total  {gameweeks} gameweeks  {points:.0f} points\n")
    checks = {
        f"{OLD_RULES[0]} gameweeks": gameweeks == OLD_RULES[0],
        f"{OLD_RULES[1]:.0f} points": points == OLD_RULES[1],
    }
    for label, ok in checks.items():
        write(f"{'pass' if ok else 'fail'}  {label}\n")
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
