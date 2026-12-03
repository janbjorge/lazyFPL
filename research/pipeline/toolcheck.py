"""T2.3 check: the policy `tool` against the tool's own code.

Run from the repo root, after research.pipeline.export:

    uv run python -m research.pipeline.toolcheck

T3.4 deletes the old search, and this module with it.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numpy as np

from lazyfpl.application.usecases import best_transfers
from lazyfpl.domain.ids import PlayerCode, PlayerId, Price
from lazyfpl.domain.models import Player
from lazyfpl.domain.squad import best_lineup
from research.pipeline import season, tool
from research.pipeline.weeks import DEV, OUT, load

if TYPE_CHECKING:
    from lazyfpl.domain.models import POSITIONS
    from research.pipeline.season import Bools, Floats, Ints

CUTOFFS = 20
_POSITIONS: tuple[POSITIONS, ...] = ("GKP", "DEF", "MID", "FWD")


def reference(
    value: Floats,
    *,
    position: Ints,
    team: Ints,
    price: Floats,
    budget: float,
    owned: Bools,
) -> tuple[Bools, Bools, int]:
    """The squad, XI and captain that lazyfpl's own code makes of `owned`.

    Builds a lazyfpl.domain.models.Player per index with xP = value, then:
    lazyfpl.domain.transfer.transfer() with every player as the pool, one
    transfer and bank = budget - price[owned].sum(), ranked by gain as
    usecases.best_transfers ranks it; the best one is made when it gains.
    XI: lazyfpl.domain.squad.best_lineup(). Captain: the highest xP in it.
    Prices are whole tenths.
    """
    players = [
        Player(
            id=PlayerId(i),
            code=PlayerCode(i),
            fixtures=[],
            name=str(i),
            news="",
            position=_POSITIONS[position[i]],
            price=round(price[i]),
            selected=0,
            team=str(team[i]),
            team_short=str(team[i]),
            webname=str(i),
            xP=float(value[i]),
        )
        for i in range(value.size)
    ]
    squad = [players[i] for i in np.flatnonzero(owned)]
    bank = Price(round(budget - price[owned].sum()))
    # best_transfers() calls transfer() and returns the best last
    found = best_transfers(squad, players, [], 1, bank, 1)
    if found and found[-1].bought.xP > found[-1].sold.xP:
        (out,), (into,) = found[-1].sold.players, found[-1].bought.players
        squad = [into if p == out else p for p in squad]
    xi = best_lineup(squad)
    captain = max(xi, key=lambda p: p.xP or 0.0)
    return _mask(squad, value.size), _mask(xi, value.size), captain.id


def _mask(players: list[Player], n: int) -> Bools:
    mask = np.zeros(n, dtype=bool)
    mask[[p.id for p in players]] = True
    return mask


def main() -> None:
    """Compare tool.pick() with reference() on CUTOFFS real gameweeks.

    The gameweeks: CUTOFFS weeks of weeks.DEV, spread evenly over them. In
    each: the owned squad is season.solve()'s squad from nothing on forecast
    "flags" at Player.price; the decision is then made on forecast "base"
    with 1 free transfer and what that squad left of season.BUDGET.

    Prints one line per gameweek: season, gameweek, same squad, same XI,
    same captain; where one differs, the difference in summed xP of the two
    squads and of the two XIs. Then a "pass" or "fail" line for each of the
    three, over all gameweeks. Exits with status 1 on a fail.
    """
    dev = [week for week in load(OUT) if week.season in DEV]
    picked = np.linspace(0, len(dev) - 1, CUTOFFS).round().astype(int)
    write = sys.stdout.write
    same = {"squad": 0, "XI": 0, "captain": 0}
    for week in (dev[i] for i in picked):
        players = week.players
        xp = {
            name: np.array([p.xp[name] for p in players]) for name in ("base", "flags")
        }
        position = np.array([p.position for p in players], dtype=np.int64)
        team = np.array([p.team for p in players], dtype=np.int64)
        price = np.array([p.price for p in players])
        owned, _, _ = season.solve(
            xp["flags"],
            position=position,
            team=team,
            price=price,
            budget=season.BUDGET,
            owned=np.zeros(len(players), dtype=bool),
            free=None,
            rules=season.Rules(),
        )
        mine = tool.pick(
            xp["base"],
            position=position,
            team=team,
            price=price,
            budget=season.BUDGET,
            owned=owned,
            free=1,
            rules=season.Rules(),
        )
        value = xp["base"].sum(1)
        theirs = reference(
            value,
            position=position,
            team=team,
            price=price,
            budget=season.BUDGET,
            owned=owned,
        )
        agree = {
            "squad": bool((mine[0] == theirs[0]).all()),
            "XI": bool((mine[1] == theirs[1]).all()),
            "captain": mine[2] == theirs[2],
        }
        line = f"{week.season}  GW{week.gameweek:>2}" + "".join(
            f"  {name} {'same' if ok else 'differs'}" for name, ok in agree.items()
        )
        if not all(agree.values()):
            line += (
                f"  squad xP {value[mine[0]].sum() - value[theirs[0]].sum():+.2f}"
                f"  XI xP {value[mine[1]].sum() - value[theirs[1]].sum():+.2f}"
            )
        write(f"{line}\n")
        for name, ok in agree.items():
            same[name] += ok
    for name, count in same.items():
        write(
            f"{'pass' if count == CUTOFFS else 'fail'}"
            f"  same {name} in {count} of {CUTOFFS} gameweeks\n"
        )
    if min(same.values()) < CUTOFFS:
        sys.exit(1)


if __name__ == "__main__":
    main()
