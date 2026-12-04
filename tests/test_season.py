from __future__ import annotations

import collections
import dataclasses
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

from lazyfpl.domain.planner import Chip
from research.pipeline import season, tool
from research.pipeline.season import Rules, Score
from research.pipeline.weeks import Player, Week

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from lazyfpl.domain.planner import Kind
    from research.pipeline.season import Bools, Floats, Ints, Policy

type Pick = tuple[list[int], list[int], int]  # squad, XI, captain as indices

POSITIONS: tuple[Literal[0, 1, 2, 3], ...] = (
    *(0, 0, 0),
    *(1, 1, 1, 1, 1, 1, 1),
    *(2, 2, 2, 2, 2, 2, 2),
    *(3, 3, 3, 3, 3),
)
N = len(POSITIONS)
POSITION = np.array(POSITIONS)
TEAM = np.arange(N) % 8
PRICE = np.full(N, 50.0)
# a better player costs 3 more: the first squad then leaves a bank of 1
TIGHT = [100.0 - 3 * index for index in range(N)]
# a lower index is a better player; square roots keep every sum distinct
XP = np.repeat((6 - np.sqrt(np.arange(N) + 1.0))[:, None], 3, axis=1)
NOBODY = np.zeros(N, dtype=bool)
PLAIN = Rules()
RISERS = {8: 9.0, 15: 8.0}  # a defender and a midfielder outside the first squad

# The expected picks and scores are those of solve() and score() in
# research/scratch/season_sim.py on the same input.
SQUAD = [0, 1, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 17, 18, 19]
XI = [0, 3, 4, 5, 6, 7, 10, 11, 12, 13, 17]
FIRST: Pick = (SQUAD, XI, 0)
ONE: Pick = (
    [0, 1, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 17, 18, 19],
    [0, 3, 4, 5, 6, 8, 10, 11, 12, 13, 17],
    8,
)
TWO: Pick = (
    [0, 1, 3, 4, 5, 6, 8, 10, 11, 12, 13, 15, 17, 18, 19],
    [0, 3, 4, 5, 6, 8, 10, 11, 12, 15, 17],
    8,
)

EACH = 2.0  # points of every player who plays
FULL = 11 * EACH + EACH  # an XI that all played, and the captain once more


def rising(risers: dict[int, float]) -> npt.NDArray[np.float64]:
    xp = XP.copy()
    for index, value in risers.items():
        xp[index] = value
    return xp


def solve(
    xp: npt.NDArray[np.float64] = XP,
    *,
    team: npt.NDArray[np.int64] = TEAM,
    price: npt.NDArray[np.float64] = PRICE,
    owned: npt.NDArray[np.bool_] = NOBODY,
    free: int | None = None,
    rules: Rules = PLAIN,
) -> Pick:
    squad, xi, captain, _ = season.solve(
        xp,
        position=POSITION,
        team=team,
        price=price,
        budget=float(price[owned].sum()) if owned.any() else season.BUDGET,
        owned=owned,
        free=free,
        rules=rules,
        chips=(),
    )
    return np.flatnonzero(squad).tolist(), np.flatnonzero(xi).tolist(), captain


def week(
    gameweek: int,
    risers: dict[int, float] | None = None,
    *,
    name: str = "2024-25",
    absent: tuple[int, ...] = (),
    idle: tuple[int, ...] = (),
    others: dict[int, tuple[float, float]] | None = None,
    tight: bool = False,
    cost: dict[int, float | None] | None = None,
    points: dict[int, float] | None = None,
) -> Week:
    xp = rising(risers or {})
    price = TIGHT if tight else PRICE.tolist()
    return Week(
        season=name,
        gameweek=gameweek,
        players=tuple(
            Player(
                id=100 + index,
                position=position,
                team=int(TEAM[index]),
                price=price[index],
                cost=(cost or {}).get(index, price[index]),
                xp={
                    "base": (xp[index, 0], xp[index, 1], xp[index, 2]),
                    "flags": (1.0, 1.0, 1.0),
                    "rule": (0.5, 0.5, 0.5),
                    "far": (0.25,) * 6,
                },
                points=0.0 if index in idle else (points or {}).get(index, EACH),
                minutes=0.0 if index in idle else 90.0,
            )
            for index, position in enumerate(POSITIONS)
            if index not in absent
        ),
        others=others or {},
    )


def test_solve_builds_the_best_legal_squad() -> None:
    assert solve() == FIRST


def test_solve_takes_at_most_three_of_a_team() -> None:
    team = TEAM.copy()
    team[[3, 4, 5, 6]] = 9
    assert solve(team=team) == (
        [0, 1, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 17, 18, 19],
        [0, 3, 4, 5, 7, 8, 10, 11, 12, 13, 17],
        0,
    )


def test_solve_stays_inside_the_budget() -> None:
    price = np.array(TIGHT)
    squad, xi, captain = solve(price=price)
    assert (squad, xi, captain) == (
        [0, 2, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 19, 20, 21],
        [0, 5, 6, 7, 8, 9, 12, 13, 14, 15, 19],
        0,
    )
    assert price[squad].sum() == 999.0


@pytest.mark.parametrize(
    ("free", "hits", "expected"),
    [(1, False, ONE), (1, True, TWO), (2, False, TWO), (0, True, TWO)],
)
def test_solve_transfers_within_the_free_ones_unless_hits_are_allowed(
    free: int, *, hits: bool, expected: Pick
) -> None:
    owned = np.isin(np.arange(N), SQUAD)
    assert solve(rising(RISERS), owned=owned, free=free, rules=Rules(hits=hits)) == (
        expected
    )


def test_solve_takes_no_hit_for_a_small_gain() -> None:
    owned = np.isin(np.arange(N), SQUAD)
    xp = rising({8: float(XP[7, 0]) + 0.5})
    assert solve(xp, owned=owned, free=0, rules=Rules(hits=True)) == FIRST


# 15 players: an XI of 0..10 (keeper 0), a bench of 12, 13, 14 and keeper 11;
# player i scores i points; captain 10, vice-captain 9.
@pytest.mark.parametrize(
    ("out", "expected"),
    [
        # a defender and the captain out: 12 and 13 come on, the vice counts
        ((1, 10), Score(total=78.0, xi=55.0, autosubs=14.0, captain=9.0)),
        ((9, 10), Score(total=61.0, xi=55.0, autosubs=6.0, captain=0.0)),
        ((0,), Score(total=76.0, xi=55.0, autosubs=11.0, captain=10.0)),
        # two defenders and the bench defender out: no swap keeps 3 defenders
        ((1, 2, 12), Score(total=65.0, xi=55.0, autosubs=0.0, captain=10.0)),
    ],
)
def test_score_follows_the_real_rules(out: tuple[int, ...], expected: Score) -> None:
    minutes = np.full(15, 90.0)
    minutes[list(out)] = 0.0
    assert (
        season.score(
            list(range(11)),
            [12, 13, 14, 11],
            captain=10,
            vice=9,
            points=np.arange(15.0),
            minutes=minutes,
            position=np.array([0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 0, 1, 2, 3]),
        )
        == expected
    )


def test_play_makes_one_free_transfer_a_week() -> None:
    played = season.play([week(1), week(2, RISERS)], rules=PLAIN)
    assert [(p.season, p.gameweek, p.transfers, p.hits) for p in played] == [
        ("2024-25", 1, 0, 0),
        ("2024-25", 2, 1, 0),
    ]
    assert [(p.xi, p.autosubs, p.captain, p.points) for p in played] == [
        (11 * EACH, 0.0, EACH, FULL)
    ] * 2


def test_play_pays_four_points_for_a_transfer_beyond_the_free_one() -> None:
    played = season.play([week(1), week(2, RISERS)], rules=Rules(hits=True))
    assert [(p.transfers, p.hits, p.points) for p in played] == [
        (0, 0, FULL),
        (2, 1, FULL - season.HIT),
    ]


@pytest.mark.parametrize(("rules", "transfers"), [(PLAIN, 1), (Rules(bank=True), 2)])
def test_play_keeps_an_unused_transfer_only_under_bank(
    rules: Rules, transfers: int
) -> None:
    played = season.play([week(1), week(2), week(3, RISERS)], rules=rules)
    assert [(p.transfers, p.hits) for p in played] == [(0, 0), (0, 0), (transfers, 0)]


@pytest.mark.parametrize(("name", "transfers"), [("2023-24", 2), ("2024-25", 3)])
def test_play_holds_two_free_transfers_and_five_from_2024(
    name: str, transfers: int
) -> None:
    idle = [week(gameweek, name=name) for gameweek in (1, 2, 3)]
    played = season.play(
        [*idle, week(4, {**RISERS, 20: 7.0}, name=name)], rules=Rules(bank=True)
    )
    assert [p.transfers for p in played] == [0, 0, 0, transfers]


def test_play_builds_a_new_squad_each_season_and_skips_early_weeks() -> None:
    weeks = [week(38, name="2023-24"), week(1, RISERS), week(2, RISERS)]
    assert [p.transfers for p in season.play(weeks, rules=PLAIN)] == [0, 0, 0]
    late = season.play(weeks, rules=PLAIN, first=2)
    assert [(p.season, p.gameweek, p.transfers) for p in late] == [
        ("2023-24", 38, 0),
        ("2024-25", 2, 0),
    ]


def test_play_keeps_and_scores_an_owned_player_without_a_forecast() -> None:
    # week 2: the bench keeper (1) and the only other keeper (2) have no
    # forecast, the first keeper (0, the captain) does not play
    second = week(2, absent=(1, 2), idle=(0,), others={101: (7.0, 90.0)})
    played = season.play([week(1), second], rules=PLAIN)[1]
    assert (played.transfers, played.xi, played.autosubs, played.captain) == (
        0,
        10 * EACH,
        7.0,
        EACH,
    )


def test_play_values_the_pick_by_every_forecast() -> None:
    (played,) = season.play([week(1)], rules=PLAIN)
    assert played.valued == {
        "base": pytest.approx(XP[XI, 0].sum() + XP[0, 0]),
        "flags": pytest.approx(11 * 1.0 + 1.0),
        "rule": pytest.approx(11 * 0.5 + 0.5),
        "far": pytest.approx(11 * 0.25 + 0.25),
    }


@pytest.mark.parametrize(
    ("bought", "cost", "raises"),
    [
        (50.0, 50.0, 50.0),
        (50.0, 51.0, 50.0),
        (50.0, 52.0, 51.0),
        (50.0, 53.0, 51.0),
        (50.0, 47.0, 47.0),
    ],
)
def test_sell_keeps_half_the_rise_rounded_down(
    bought: float, cost: float, raises: float
) -> None:
    assert season.sell(bought, cost) == raises


@pytest.mark.parametrize(("rise", "transfers"), [(2.0, 0), (4.0, 1)])
def test_play_sells_for_half_the_rise_under_real_prices(
    rise: float, transfers: int
) -> None:
    # defender 4 is better than the owned defender 5 and costs 3 more; the
    # bank is 1, so the swap needs 5 to raise 2 more than he was bought at
    weeks = [week(1, tight=True), week(2, tight=True, cost={5: TIGHT[5] + rise})]
    played = season.play(weeks, rules=Rules(real_prices=True))
    assert [p.transfers for p in played] == [0, transfers]
    assert [p.transfers for p in season.play(weeks, rules=PLAIN)] == [0, 0]


def test_play_buys_only_players_with_a_cost_under_real_prices() -> None:
    # the best keeper (0, the captain) scores 100 and the game does not list him
    weeks = [week(1, cost={0: None}, points={0: 100.0})]
    (old,) = season.play(weeks, rules=PLAIN)
    (real,) = season.play(weeks, rules=Rules(real_prices=True))
    assert (old.xi, old.captain) == (10 * EACH + 100.0, 100.0)
    assert (real.xi, real.captain) == (11 * EACH, EACH)


def test_play_keeps_and_scores_an_owned_player_without_a_cost() -> None:
    # week 2: the game no longer lists the bench keeper (1), the only other
    # keeper (2) has no forecast, the first keeper (0, the captain) is out
    second = week(2, absent=(2,), idle=(0,), cost={1: None}, points={1: 7.0})
    played = season.play([week(1), second], rules=Rules(real_prices=True))[1]
    assert (played.transfers, played.xi, played.autosubs, played.captain) == (
        0,
        10 * EACH,
        7.0,
        EACH,
    )


def test_play_starts_a_path_from_a_noisy_squad() -> None:
    weeks = [week(1), week(2)]
    (best, _) = season.play(weeks, rules=PLAIN)
    one, same, other = (
        season.play(weeks, rules=PLAIN, noise=3.0, seed=seed) for seed in (2, 2, 3)
    )
    assert one == same
    assert one != other
    # the noise scrambles the first squad; one free transfer does not mend it
    assert one[0].transfers <= 1
    assert one[0].valued["base"] < best.valued["base"]
    assert season.play(weeks, rules=PLAIN, noise=0.0, seed=7) == [best, _]


@pytest.mark.parametrize(
    ("rules", "caps"), [(Rules(bank=True), [2, 2, 5, 5]), (PLAIN, [1] * 4)]
)
def test_play_tells_the_policy_how_many_free_transfers_can_be_held(
    rules: Rules, caps: list[int]
) -> None:
    seen: list[int] = []

    def policy(
        xp: npt.NDArray[np.float64],
        *,
        position: npt.NDArray[np.int64],
        team: npt.NDArray[np.int64],
        price: npt.NDArray[np.float64],
        budget: float,
        owned: npt.NDArray[np.bool_],
        free: int | None,
        rules: Rules,
        chips: Sequence[Chip],
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], int, Kind | None]:
        seen.append(rules.banked)
        return season.solve(
            xp,
            position=position,
            team=team,
            price=price,
            budget=budget,
            owned=owned,
            free=free,
            rules=rules,
            chips=chips,
        )

    weeks = [week(1, name="2023-24"), week(2, name="2023-24"), week(1), week(2)]
    season.play(weeks, rules=rules, policy=policy)
    assert seen == caps


CHIPS = Rules(chips=True)
KINDS: tuple[Kind, ...] = ("wildcard", "freehit", "bboost", "3xc")


@dataclasses.dataclass(frozen=True, kw_only=True)
class Seen:
    """What play() gave a scripted policy in one call."""

    chips: tuple[Chip, ...]
    owned: npt.NDArray[np.bool_]
    free: int | None
    budget: float
    horizons: int  # of xp


def scripted(
    seen: list[Seen],
    plays: Sequence[Kind | None] = (),
    picks: Mapping[int, Pick] | None = None,
) -> Policy:
    """A Policy that appends what it is given to `seen`. In call c (from 0) it
    plays plays[c], None past the end, with the pick picks[c] when there is
    one. Otherwise it holds its squad, or takes season.solve()'s when it has
    none, and fields tool.lineup() of it with the best xP as captain."""

    def policy(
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
    ) -> tuple[Bools, Bools, int, Kind | None]:
        call = len(seen)
        seen.append(
            Seen(
                chips=tuple(chips),
                owned=owned.copy(),
                free=free,
                budget=budget,
                horizons=xp.shape[1],
            )
        )
        chip = plays[call] if call < len(plays) else None
        if picks is not None and call in picks:
            squad, xi, captain = picks[call]
            return (
                np.isin(np.arange(N), squad),
                np.isin(np.arange(N), xi),
                captain,
                chip,
            )
        if free is None:
            owned = season.solve(
                xp,
                position=position,
                team=team,
                price=price,
                budget=budget,
                owned=owned,
                free=free,
                rules=rules,
                chips=(),
            )[0]
        xi = tool.lineup(xp[:, 0], position, owned)
        return owned, xi, int(np.flatnonzero(xi)[np.argmax(xp[xi, 0])]), chip

    return policy


def elsewhere() -> Pick:
    """A squad far from SQUAD: solve()'s when the order of the players is turned."""
    return solve(XP[::-1])


def offered(
    kinds: Sequence[Kind], weeks: tuple[bool, ...], reserve: float
) -> list[Chip]:
    return [Chip(kind=kind, weeks=weeks, reserve=reserve) for kind in kinds]


def test_play_plans_on_every_horizon_of_the_forecast() -> None:
    seen: list[Seen] = []
    # the bench keeper (1) has no forecast in week 2: he gets 0 in every horizon
    weeks = [week(1), week(2, absent=(1,))]
    season.play(weeks, rules=PLAIN, policy=scripted(seen), forecast="far")
    assert [one.horizons for one in seen] == [6, 6]


def test_play_offers_no_chip_without_the_rule() -> None:
    seen: list[Seen] = []
    season.play([week(1), week(2)], rules=PLAIN, policy=scripted(seen))
    assert [one.chips for one in seen] == [(), ()]


@pytest.mark.parametrize(
    ("name", "gameweek", "chips"),
    [
        # the second wildcard starts in GW20; the first and the free hit in GW2
        (
            "2024-25",
            1,
            [
                *offered(("wildcard", "freehit"), (False, True, True), 1.0),
                *offered(("bboost", "3xc"), (True, True, True), 1.0),
            ],
        ),
        # the first set ends in GW19, the second starts in GW20
        (
            "2025-26",
            18,
            [
                *offered(KINDS, (True, True, False), 0.0),
                *offered(KINDS, (False, False, True), 1.0),
            ],
        ),
    ],
    ids=["2024-25 gameweek 1", "2025-26 gameweek 18"],
)
def test_play_offers_the_chips_in_hand_with_their_horizons(
    name: str, gameweek: int, chips: list[Chip]
) -> None:
    seen: list[Seen] = []
    season.play([week(gameweek, name=name)], rules=CHIPS, policy=scripted(seen))
    assert collections.Counter(seen[0].chips) == collections.Counter(chips)


def test_play_no_longer_offers_a_chip_once_played() -> None:
    seen: list[Seen] = []
    season.play([week(1), week(2)], rules=CHIPS, policy=scripted(seen, ("3xc",)))
    assert collections.Counter(seen[1].chips) == collections.Counter(
        offered(("wildcard", "freehit", "bboost"), (True, True, True), 1.0)
    )


def test_play_no_longer_offers_a_chip_whose_last_gameweek_has_passed() -> None:
    # 2024-25: the first wildcard ends in GW19, the second starts in GW20
    seen: list[Seen] = []
    season.play([week(19), week(20)], rules=CHIPS, policy=scripted(seen))
    rest = offered(("freehit", "bboost", "3xc"), (True, True, True), 1.0)
    assert collections.Counter(seen[0].chips) == collections.Counter(
        [
            Chip(kind="wildcard", weeks=(True, False, False), reserve=0.0),
            Chip(kind="wildcard", weeks=(False, True, True), reserve=1.0),
            *rest,
        ]
    )
    assert collections.Counter(seen[1].chips) == collections.Counter(
        [Chip(kind="wildcard", weeks=(True, True, True), reserve=1.0), *rest]
    )


@pytest.mark.parametrize(
    "idle", [(), (FIRST[2],)], ids=["captain plays", "captain out"]
)
def test_play_counts_the_triple_captain_or_his_vice_three_times(
    idle: tuple[int, ...],
) -> None:
    # the squad of the first week is FIRST's; its captain plays in the second or not
    policy = scripted([], (None, "3xc"), {1: FIRST})
    played = season.play([week(1), week(2, idle=idle)], rules=CHIPS, policy=policy)
    assert (played[1].chip, played[1].points, played[1].captain) == (
        "3xc",
        FULL + EACH,
        2 * EACH,
    )


@pytest.mark.parametrize("out", [0, 1])
def test_play_adds_the_bench_that_played_under_a_bench_boost(out: int) -> None:
    bench = sorted(set(FIRST[0]) - set(FIRST[1]))
    policy = scripted([], (None, "bboost"), {1: FIRST})
    second = week(2, idle=tuple(bench[:out]))
    played = season.play([week(1), second], rules=CHIPS, policy=policy)
    assert (played[1].chip, played[1].points) == ("bboost", FULL + (4 - out) * EACH)


def test_play_pays_no_hit_for_the_transfers_of_a_wildcard() -> None:
    seen: list[Seen] = []
    other = elsewhere()
    policy = scripted(seen, (None, "wildcard"), {1: other})
    played = season.play([week(1), week(2)], rules=CHIPS, policy=policy)[1]
    bought = len(set(other[0]) - set(np.flatnonzero(seen[1].owned).tolist()))
    assert (seen[1].free, bought > 1) == (1, True)  # more than the free one
    assert (played.chip, played.transfers, played.hits, played.points) == (
        "wildcard",
        bought,
        0,
        FULL,
    )


def test_play_returns_to_the_held_squad_and_bank_after_a_free_hit() -> None:
    seen: list[Seen] = []
    other = elsewhere()
    # the free hit squad costs less than the held one, and the held players it
    # leaves out do not play
    new = set(other[0]) - set(SQUAD)
    gone = tuple(sorted(set(SQUAD) - set(other[0])))
    second = week(2, idle=gone, cost=dict.fromkeys(new, 40.0))
    played = season.play(
        [week(1), second, week(3)],
        rules=Rules(chips=True, real_prices=True),
        policy=scripted(seen, (None, "freehit"), {1: other}),
    )
    assert (played[1].chip, played[1].hits, played[1].points) == ("freehit", 0, FULL)
    assert np.array_equal(seen[2].owned, seen[1].owned)
    assert seen[2].budget == seen[1].budget


@pytest.mark.parametrize(("name", "after"), [("2023-24", 1), ("2024-25", 2)])
@pytest.mark.parametrize("moved", [False, True], ids=["held", "moved"])
@pytest.mark.parametrize("chip", ["wildcard", "freehit"])
def test_play_gives_the_free_transfers_of_the_chip_week_after_it_from_2024(
    name: str, after: int, *, moved: bool, chip: Kind
) -> None:
    # 2 free transfers in hand in GW3, the chip played there with the squad
    # held or with many moves
    seen: list[Seen] = []
    policy = scripted(seen, (None, None, chip), {2: elsewhere()} if moved else None)
    weeks = [week(gameweek, name=name) for gameweek in (1, 2, 3, 4)]
    season.play(weeks, rules=Rules(bank=True, chips=True), policy=policy)
    assert [one.free for one in seen] == [None, 1, 2, after]


@pytest.mark.parametrize(("name", "free"), [(season.TOPPED_UP[0], 5), ("2024-25", 1)])
def test_play_tops_the_free_transfers_up_to_five_in_one_gameweek(
    name: str, free: int
) -> None:
    seen: list[Seen] = []
    gameweek = season.TOPPED_UP[1]
    weeks = [week(gameweek - 1, name=name), week(gameweek, name=name)]
    season.play(weeks, rules=Rules(bank=True, chips=True), policy=scripted(seen))
    assert [one.free for one in seen] == [None, free]


@pytest.mark.parametrize(
    ("rules", "weeks", "plays"),
    [
        (PLAIN, [week(1)], ("3xc",)),
        (CHIPS, [week(1), week(2)], ("3xc", "3xc")),
        (CHIPS, [week(1)], ("wildcard",)),
        (CHIPS, [week(1)], ("freehit",)),
        # 2022-23 GW17: the second wildcard is offered for GW18 and GW19
        (CHIPS, [week(17, name="2022-23")], ("wildcard",)),
    ],
    ids=[
        "no chips",
        "played before",
        "wildcard in gameweek 1",
        "freehit in gameweek 1",
        "between the wildcards",
    ],
)
def test_play_refuses_a_chip_not_offered_or_not_playable_this_week(
    rules: Rules, weeks: list[Week], plays: tuple[Kind, ...]
) -> None:
    with pytest.raises(RuntimeError):
        season.play(weeks, rules=rules, policy=scripted([], plays))


@pytest.mark.parametrize("chip", KINDS)
def test_play_names_the_chip_and_values_the_pick_without_it(chip: Kind) -> None:
    weeks = [week(1), week(2)]
    plain = season.play(weeks, rules=CHIPS, policy=scripted([]))[1]
    chipped = season.play(weeks, rules=CHIPS, policy=scripted([], (None, chip)))[1]
    assert (plain.chip, chipped.chip) == (None, chip)
    assert chipped.valued == plain.valued
