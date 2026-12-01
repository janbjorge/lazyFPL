from __future__ import annotations

import dataclasses

from lazyfpl.domain import transfer
from lazyfpl.domain.ids import PlayerId, Price
from tests.factories import player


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
