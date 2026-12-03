from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from research.pipeline import chips
from research.pipeline.chips import Gain, Run

if TYPE_CHECKING:
    from lazyfpl.domain.planner import Kind

# season -> kind -> its gains; the last season's are far above the others'
GAINS: dict[str, dict[Kind, tuple[float, ...]]] = {
    "2022-23": {"3xc": (0.0, 10.0), "bboost": (1.0,)},
    "2023-24": {"3xc": (2.0, 4.0, 6.0), "bboost": (5.0, 3.0, 7.0, 9.0)},
    "2024-25": {"3xc": (100.0,), "bboost": (100.0,), "wildcard": (50.0,)},
}
TABLE = [
    Gain(season=season, gameweek=gameweek, kind=kind, gain=gain)
    for season, kinds in GAINS.items()
    for kind, values in kinds.items()
    for gameweek, gain in enumerate(values, 1)
]


@pytest.mark.parametrize(
    ("season", "quantile", "expected"),
    [
        # 3xc [0, 2, 4, 6, 10], bboost [1, 3, 5, 7, 9]; no wildcard elsewhere
        ("2024-25", 0.75, {"3xc": 6.0, "bboost": 7.0}),
        # 3xc [2, 4, 6, 100], bboost [3, 5, 7, 9, 100], wildcard [50]
        ("2022-23", 0.5, {"3xc": 5.0, "bboost": 7.0, "wildcard": 50.0}),
    ],
)
def test_reserves_are_the_quantile_of_the_gains_in_the_other_seasons(
    season: str, quantile: float, expected: dict[Kind, float]
) -> None:
    assert chips.reserves(TABLE, season, quantile) == expected


def run(season: str, quantile: float, total: float) -> Run:
    return Run(
        season=season, quantile=quantile, seed=0, total=total, chips=(), limited=0
    )


# quantile -> season -> points
TOTALS = {
    0.6: {"2022-23": 100.0, "2023-24": 100.0, "2024-25": 300.0},
    0.9: {"2022-23": 150.0, "2023-24": 120.0, "2024-25": 100.0},
}


@pytest.mark.parametrize(
    ("season", "expected"),
    [("2022-23", 0.6), ("2024-25", 0.9)],
    ids=["0.6: 400 against 220", "0.9: 270 against 200"],
)
def test_choose_takes_the_quantile_that_scores_most_in_the_other_seasons(
    season: str, expected: float
) -> None:
    runs = [
        run(name, quantile, total)
        for quantile, seasons in TOTALS.items()
        for name, total in seasons.items()
    ]
    assert chips.choose(runs, season) == expected
