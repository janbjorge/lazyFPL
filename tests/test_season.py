from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

from research.pipeline import season
from research.pipeline.season import Rules, Score
from research.pipeline.weeks import Player, Week

if TYPE_CHECKING:
    import numpy.typing as npt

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
    squad, xi, captain = season.solve(
        xp,
        position=POSITION,
        team=team,
        price=price,
        budget=float(price[owned].sum()) if owned.any() else season.BUDGET,
        owned=owned,
        free=free,
        rules=rules,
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
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], int]:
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
        )

    weeks = [week(1, name="2023-24"), week(2, name="2023-24"), week(1), week(2)]
    season.play(weeks, rules=rules, policy=policy)
    assert seen == caps
