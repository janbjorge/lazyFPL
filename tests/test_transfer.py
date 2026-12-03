from __future__ import annotations

import collections
import dataclasses
import itertools
import random
from typing import TYPE_CHECKING

from lazyfpl.domain import transfer
from lazyfpl.domain.ids import PlayerId, Price
from tests.factories import player

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pytest

    from lazyfpl.domain.models import Player


def test_add_that_no_transfer_size_can_hold_is_skipped() -> None:
    base = dataclasses.replace(player(0, 0), xP=1.0, price=50)
    own = [dataclasses.replace(base, id=PlayerId(i), team=f"T{i}") for i in (1, 2)]
    star = dataclasses.replace(base, xP=7.0)
    salah = dataclasses.replace(star, id=PlayerId(3), name="Salah", team="T3")
    palmer = dataclasses.replace(star, id=PlayerId(4), name="Palmer", team="T4")

    # a 1-player buy cannot hold both --add players
    both = list(transfer.transfer(own, [salah, palmer], [salah, palmer], 2, Price(100)))
    assert [set(t.bought.players) for t in both] == [{salah, palmer}]

    # salah is already owned, so no buy can hold him
    assert list(transfer.transfer([salah], [salah], [salah], 1, Price(100))) == []


def test_a_pricier_buy_over_budget_does_not_hide_a_cheaper_one() -> None:
    own = dataclasses.replace(player(0, 0), id=PlayerId(1), xP=1.0, price=50)
    pricey = dataclasses.replace(own, id=PlayerId(2), xP=5.0, price=80)
    cheap = dataclasses.replace(own, id=PlayerId(3), xP=3.0, price=55)
    # pricey comes first: without the price sort, the budget stop drops cheap
    (only,) = transfer.transfer([own], [pricey, cheap], [], 1, Price(10))
    assert only.bought.players == (cheap,)


def test_buys_are_built_only_from_the_sold_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = dataclasses.replace(player(0, 0), xP=1.0, price=50, position="MID")
    own = dataclasses.replace(base, id=PlayerId(1))
    other_mid = dataclasses.replace(base, id=PlayerId(2), xP=3.0)
    defs = [
        dataclasses.replace(base, id=PlayerId(10 + i), position="DEF", xP=3.0)
        for i in range(30)
    ]
    priced = 0
    real = transfer.squad_price

    def counting(lineup: Sequence[Player]) -> int:
        nonlocal priced
        priced += 1
        return real(lineup)

    monkeypatch.setattr(transfer, "squad_price", counting)
    (only,) = transfer.transfer([own], [other_mid, *defs], [], 1, Price(10))
    assert only.bought.players == (other_mid,)
    # the 30 DEF buys are never built: only the sold side and 1 MID buy are priced
    assert priced <= 5


def test_transfers_match_a_brute_force_search() -> None:
    rng = random.Random(7)

    def make(i: int) -> Player:
        return dataclasses.replace(
            player(0, 0),
            id=PlayerId(i),
            position=rng.choice(("GKP", "DEF", "MID", "FWD")),
            team=f"T{rng.randrange(4)}",
            price=rng.randrange(40, 70),
            xP=float(rng.randrange(1, 9)),
        )

    everyone = [make(i) for i in range(1, 19)]
    current, pool = everyone[:6], everyone[2:]  # the pool overlaps the squad
    for max_transfers, bank, add in [
        (1, 5, []),
        (2, 10, []),
        (3, 15, []),
        (2, 10, [everyone[10]]),
        (3, 20, [everyone[12]]),
    ]:
        got = {
            (
                frozenset(p.id for p in t.sold.players),
                frozenset(p.id for p in t.bought.players),
            )
            for t in transfer.transfer(current, pool, add, max_transfers, Price(bank))
        }
        free = [p for p in pool if p not in current]
        want = set()
        for n in range(1, max_transfers + 1):
            for sold in itertools.combinations(current, n):
                for bought in itertools.combinations(free, n):
                    squad = [p for p in current if p not in sold] + list(bought)
                    teams = collections.Counter(p.team for p in squad)
                    if (
                        sorted(p.position for p in sold)
                        == sorted(p.position for p in bought)
                        and sum(p.price for p in bought) - sum(p.price for p in sold)
                        <= bank
                        and max(teams.values()) <= 3
                        and sum(p.xP or 0 for p in bought)
                        >= sum(p.xP or 0 for p in sold)
                        and all(a in bought for a in add)
                    ):
                        want.add(
                            (
                                frozenset(p.id for p in sold),
                                frozenset(p.id for p in bought),
                            )
                        )
        assert want or max_transfers == 1
        assert got == want
