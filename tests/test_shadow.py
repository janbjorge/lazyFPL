from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING

import numpy as np
import pytest

from lazyfpl.domain import shadow
from lazyfpl.domain.ids import PlayerId, Price
from lazyfpl.domain.models import CurrentTeam, Pick
from lazyfpl.domain.planner import Chip, Rules, Week
from lazyfpl.domain.shadow import Decision
from research.pipeline import season

if TYPE_CHECKING:
    from lazyfpl.domain.models import POSITIONS
    from lazyfpl.domain.planner import Kind

NAMES: tuple[POSITIONS, ...] = ("GKP", "DEF", "MID", "FWD")
# 16 players: a squad of 15 (ids 0 to 14) and one more midfielder
ORDER = (0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 0, 1, 2, 3, 2)
POSITION = {PlayerId(i): NAMES[p] for i, p in enumerate(ORDER)}
XI = tuple(PlayerId(i) for i in range(11))
BENCH = tuple(PlayerId(i) for i in (12, 13, 14, 11))
SQUAD = (*XI, *BENCH)
PRICES = {PlayerId(i): Price(40 + 3 * i) for i in range(16)}
XP = {PlayerId(i): 2.0 + i / 10 for i in range(16)}
WHEN = dt.datetime(2026, 12, 4, 18, 30, tzinfo=dt.UTC)
OUT, IN = PlayerId(13), PlayerId(15)  # a benched midfielder and the one not owned
KEEPER = PlayerId(0)


def week(buys: tuple[PlayerId, ...] = (), sells: tuple[PlayerId, ...] = ()) -> Week:
    bench = tuple(IN if i in sells else i for i in BENCH)
    return Week(
        xi=XI,
        bench=bench,
        captain=PlayerId(10),
        vice=PlayerId(9),
        buys=buys,
        sells=sells,
        hits=0,
        expected=40.5,
    )


def decide(
    last: Decision | None, played: Week, prices: dict[PlayerId, Price], gameweek: int
) -> Decision:
    return shadow.decide(
        last,
        played,
        session="2026-27",
        gameweek=gameweek,
        deadline=WHEN,
        written=WHEN - dt.timedelta(hours=2),
        prices=prices,
        xp=XP,
        line=1234,
    )


FIRST = week(buys=SQUAD)
# the chips of 2025-26: kind, first and last gameweek
SEASON: tuple[tuple[Kind, int, int], ...] = (
    ("wildcard", 2, 19),
    ("freehit", 2, 19),
    ("bboost", 1, 19),
    ("3xc", 1, 19),
    ("wildcard", 20, 38),
    ("freehit", 20, 38),
    ("bboost", 20, 38),
    ("3xc", 20, 38),
)


def chipped(played: Week, chip: Kind) -> Week:
    return dataclasses.replace(played, chip=chip)


@pytest.mark.parametrize("bought", [40, 55, 60])
def test_sell_follows_the_rule_of_the_replay(bought: int) -> None:
    for now in range(30, 90):
        assert shadow.sell(Price(bought), Price(now)) == season.sell(bought, now)


@pytest.mark.parametrize("chip", [None, "bboost", "3xc"])
@pytest.mark.parametrize("seed", range(20))
def test_score_follows_the_scoring_of_the_replay(seed: int, chip: Kind | None) -> None:
    rng = np.random.default_rng(seed)
    minutes = np.where(rng.random(15) < 0.7, 90, 0)
    points = np.where(minutes > 0, rng.integers(0, 13, 15), 0)
    hits = int(rng.integers(0, 3))
    one = decide(None, FIRST, PRICES, 1).model_copy(update={"hits": hits, "chip": chip})
    expected = season.score(
        list(XI),
        list(BENCH),
        captain=one.captain,
        vice=one.vice,
        points=points.astype(float),
        minutes=minutes.astype(float),
        position=np.array(ORDER[:15]),
        chip=chip,
    )
    played = np.flatnonzero(minutes)  # who did not play is left out
    assert (
        shadow.score(
            one,
            points={PlayerId(int(i)): int(points[i]) for i in played},
            minutes={PlayerId(int(i)): int(minutes[i]) for i in played},
            position=POSITION,
        )
        == expected.total - Rules().hit * hits
    )


def test_a_new_team_has_the_budget_and_no_limit() -> None:
    assert shadow.team(None, PRICES) == CurrentTeam(
        picks=(), bank=shadow.BUDGET, free_transfers=None
    )


def test_the_first_decision_buys_the_squad_from_the_budget() -> None:
    one = decide(None, FIRST, PRICES, 1)
    assert (one.xi, one.bench, one.captain, one.vice) == (XI, BENCH, 10, 9)
    assert (one.buys, one.sells, one.hits, one.expected) == (SQUAD, (), 0, 40.5)
    assert one.bought == {i: PRICES[i] for i in SQUAD}
    assert one.bank == shadow.BUDGET - sum(PRICES[i] for i in SQUAD)
    assert one.xp == {i: XP[i] for i in SQUAD}
    assert (one.free, one.line, one.gameweek, one.deadline) == (1, 1234, 1, WHEN)
    assert Decision.model_validate_json(one.model_dump_json()) == one


def test_the_team_sells_at_the_selling_price() -> None:
    one = decide(None, FIRST, PRICES, 1)
    risen = PRICES | {OUT: Price(PRICES[OUT] + 3), KEEPER: Price(PRICES[KEEPER] - 2)}
    assert shadow.team(one, risen) == CurrentTeam(
        picks=tuple(Pick(i, shadow.sell(PRICES[i], risen[i])) for i in SQUAD),
        bank=one.bank,
        free_transfers=1,
    )
    gone = {i: price for i, price in risen.items() if i != OUT}
    with pytest.raises(ValueError, match=str(OUT)):
        shadow.team(one, gone)


def test_a_transfer_moves_the_bank_and_the_buy_prices() -> None:
    one = decide(None, FIRST, PRICES, 1)
    risen = PRICES | {OUT: Price(PRICES[OUT] + 3)}
    two = decide(one, week(buys=(IN,), sells=(OUT,)), risen, 2)
    assert two.bank == one.bank + shadow.sell(PRICES[OUT], risen[OUT]) - risen[IN]
    assert two.bought == {i: PRICES[i] for i in SQUAD if i != OUT} | {IN: risen[IN]}
    assert two.xp.keys() == two.bought.keys()
    assert two.free == 1  # the free transfer was used


def test_unused_free_transfers_are_kept_up_to_the_cap() -> None:
    last = decide(None, FIRST, PRICES, 1)
    held = []
    for gameweek in range(2, 8):
        last = decide(last, week(), PRICES, gameweek)
        held.append(last.free)
    cap = Rules().banked
    assert held == [min(n, cap) for n in range(2, 8)]


def test_a_triple_captain_counts_the_vice_when_the_captain_did_not_play() -> None:
    one = decide(None, chipped(FIRST, "3xc"), PRICES, 1)
    played = [i for i in SQUAD if i != one.captain]
    points = dict.fromkeys(played, 1) | {one.vice: 5}
    # the first bench player comes on for the captain
    assert (
        shadow.score(
            one,
            points=points,
            minutes=dict.fromkeys(played, 90),
            position=POSITION,
        )
        == 9 + 1 + 3 * 5
    )


def test_the_decision_records_its_chip() -> None:
    one = decide(None, chipped(FIRST, "3xc"), PRICES, 1)
    assert one.chip == "3xc"
    assert Decision.model_validate_json(one.model_dump_json()) == one
    written_before = one.model_dump_json(exclude={"chip"})
    assert Decision.model_validate_json(written_before).chip is None


def test_a_wildcard_keeps_the_free_transfers() -> None:
    one = decide(None, FIRST, PRICES, 1)
    two = decide(one, week(), PRICES, 2)
    wild = decide(two, chipped(week(buys=(IN,), sells=(OUT,)), "wildcard"), PRICES, 3)
    assert (two.free, wild.free) == (2, 2)
    assert wild.bought == {i: PRICES[i] for i in (*SQUAD, IN) if i != OUT}


def test_a_free_hit_keeps_the_held_squad() -> None:
    one = decide(None, FIRST, PRICES, 1)
    risen = PRICES | {OUT: Price(PRICES[OUT] + 3), IN: Price(PRICES[IN] + 1)}
    hit = decide(one, chipped(week(buys=(IN,), sells=(OUT,)), "freehit"), risen, 2)
    assert (hit.buys, hit.sells, hit.chip) == ((IN,), (OUT,), "freehit")
    assert IN in hit.bench
    assert IN in hit.xp
    assert (hit.bought, hit.bank, hit.free) == (one.bought, one.bank, one.free)
    assert shadow.team(hit, risen) == CurrentTeam(
        picks=tuple(Pick(i, shadow.sell(PRICES[i], risen[i])) for i in SQUAD),
        bank=one.bank,
        free_transfers=1,
    )
    after = Decision.model_validate_json(hit.model_dump_json())
    assert shadow.team(after, risen) == shadow.team(hit, risen)


def test_a_free_hit_without_a_team_keeps_its_squad() -> None:
    one = decide(None, chipped(FIRST, "freehit"), PRICES, 1)
    assert one.bought == {i: PRICES[i] for i in SQUAD}
    assert one.bank == shadow.BUDGET - sum(PRICES[i] for i in SQUAD)


def test_chips_in_hand_leave_when_played() -> None:
    played = (
        decide(None, chipped(FIRST, "bboost"), PRICES, 5),
        decide(None, FIRST, PRICES, 6),
    )
    late = (False, False, False, True, True)
    assert shadow.chips(SEASON, played, gameweek=17, weeks=5) == (
        Chip(kind="wildcard", weeks=(True, False, False, False, False)),
        Chip(kind="freehit", weeks=(True, False, False, False, False)),
        Chip(kind="3xc", weeks=(True, True, True, False, False)),
        Chip(kind="bboost", weeks=late, reserve=shadow.RESERVES["bboost"]),
        Chip(kind="3xc", weeks=late, reserve=shadow.RESERVES["3xc"]),
    )


def test_chips_wildcard_and_free_hit_only_in_their_window_in_the_first_week() -> None:
    assert shadow.chips(SEASON, (), gameweek=1, weeks=2) == (
        Chip(kind="bboost", weeks=(True, True), reserve=shadow.RESERVES["bboost"]),
        Chip(kind="3xc", weeks=(True, True), reserve=shadow.RESERVES["3xc"]),
    )
    assert shadow.chips(SEASON, (), gameweek=20, weeks=1)[:2] == (
        Chip(kind="wildcard", weeks=(True,), reserve=shadow.RESERVES["wildcard"]),
        Chip(kind="freehit", weeks=(True,), reserve=shadow.RESERVES["freehit"]),
    )
