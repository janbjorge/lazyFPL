from __future__ import annotations

import json
import lzma
import math
import statistics
from typing import TYPE_CHECKING

import pytest
from scipy import stats

from research.pipeline import scoreboard
from research.pipeline.scoreboard import Path, Row
from research.pipeline.season import Played
from tests.test_season import FULL, week

if TYPE_CHECKING:
    import pathlib

A, B = "2023-24", "2024-25"


def played(gameweek: int, points: float, base: float, flags: float) -> Played:
    return Played(
        season=A,
        gameweek=gameweek,
        points=points,
        xi=points,
        autosubs=0.0,
        captain=0.0,
        transfers=0,
        hits=0,
        valued={"base": base, "flags": flags},
    )


def summary(edge: float, sd: float, share: float) -> Row:
    return Row(
        policy="milp",
        season=A,
        gameweeks=2,
        share=share,
        line=0.0,
        paths=(),
        total=0.0,
        edge=edge,
        sd=sd,
        above=0.0,
    )


def test_lines_reads_the_top_one_percent_line_of_each_season(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "ranklines.json"
    path.write_text(
        json.dumps(
            {
                "seasons": [
                    {"name": "2023/24", "top1": {"points": 2481.6}, "sampled": 5000},
                    {"name": "2024/25", "top1": {"points": 2505.1}, "sampled": 5000},
                ],
                "repeats": [],
            }
        )
    )
    assert scoreboard.lines(path) == {A: 2481.6, B: 2505.1}


def test_averages_reads_the_finished_gameweeks(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "gw03.json.xz"
    events = [
        {"id": 1, "average_entry_score": 57, "finished": True, "name": "Gameweek 1"},
        {"id": 2, "average_entry_score": 64, "finished": True, "name": "Gameweek 2"},
        {"id": 3, "average_entry_score": 0, "finished": False, "name": "Gameweek 3"},
    ]
    path.write_bytes(lzma.compress(json.dumps({"events": events}).encode()))
    assert scoreboard.averages(path) == {1: 57.0, 2: 64.0}


def test_row_sets_each_path_against_the_line_and_the_average() -> None:
    replays = [
        [played(1, 60.0, 50.0, 40.0), played(2, 40.0, 30.0, 20.0)],
        [played(1, 70.0, 55.0, 45.0), played(2, 50.0, 35.0, 25.0)],
    ]
    result = scoreboard.row(
        "milp", A, replays, line=105.0, share=1.0, average={1: 50.0}
    )
    first = Path(
        seed=0,
        total=60.0 + 40.0,
        average=60.0 - 50.0,
        line=60.0 + 40.0 - 105.0,
        base=50.0 + 30.0,
        flags=40.0 + 20.0,
    )
    second = Path(
        seed=1,
        total=70.0 + 50.0,
        average=70.0 - 50.0,
        line=70.0 + 50.0 - 105.0,
        base=55.0 + 35.0,
        flags=45.0 + 25.0,
    )
    assert result.paths == (first, second)
    assert (result.policy, result.season, result.gameweeks) == ("milp", A, 2)
    assert (result.share, result.line, result.above) == (1.0, 105.0, 0.5)
    assert result.total == pytest.approx(statistics.fmean([first.total, second.total]))
    assert result.edge == pytest.approx(statistics.fmean([first.line, second.line]))
    assert result.sd == pytest.approx(statistics.stdev([first.total, second.total]))


def test_row_of_one_path_has_no_spread() -> None:
    result = scoreboard.row(
        "tool", A, [[played(1, 60.0, 0.0, 0.0)]], line=30.0, share=0.5, average={}
    )
    assert (result.sd, result.above, result.paths[0].average) == (0.0, 1.0, 0.0)


def test_overall_counts_a_part_season_as_a_whole_one() -> None:
    rows = [summary(10.0, 4.0, 1.0), summary(30.0, 4.0, 1.0), summary(10.0, 2.0, 0.5)]
    edges = [10.0, 30.0, 10.0 / 0.5]
    half = stats.t.ppf(0.975, 2) * statistics.stdev(edges) / math.sqrt(3)
    within = statistics.fmean([4.0**2, 4.0**2, 2.0**2 / 0.5])
    result = scoreboard.overall("milp", rows)
    assert result.policy == "milp"
    assert result.edge == pytest.approx(statistics.fmean(edges))
    assert (result.low, result.high) == pytest.approx(
        (statistics.fmean(edges) - half, statistics.fmean(edges) + half)
    )
    assert result.needed == pytest.approx(
        stats.norm.ppf(0.95) * math.sqrt(statistics.variance(edges) + within)
    )


def test_run_scores_every_policy_in_every_season() -> None:
    weeks = [week(1, name=A), week(2, name=A), week(1), week(2)]
    result = scoreboard.run(
        weeks,
        lines={A: 40.0, B: 50.0},
        averages={A: {1: 20.0, 2: 20.0}, B: {1: 20.0}},
        paths=2,
    )
    # every player scores the same, so every path totals two full gameweeks
    assert [(r.policy, r.season, r.gameweeks, r.share) for r in result.rows] == [
        ("tool", A, 2, 1.0),
        ("tool", B, 2, 1.0),
        ("milp", A, 2, 1.0),
        ("milp", B, 2, 1.0),
        ("planner", A, 2, 1.0),
        ("planner", B, 2, 1.0),
    ]
    assert [(r.total, r.sd) for r in result.rows] == [(2 * FULL, 0.0)] * 6
    assert [r.above for r in result.rows] == [1.0, 0.0] * 3
    assert [r.edge for r in result.rows] == [2 * FULL - 40.0, 2 * FULL - 50.0] * 3
    assert [[p.seed for p in r.paths] for r in result.rows] == [[0, 1]] * 6
    assert [p.average for p in result.rows[1].paths] == [FULL - 20.0] * 2
    assert [o.policy for o in result.overall] == ["tool", "milp", "planner"]
    assert [o.edge for o in result.overall] == [2 * FULL - 45.0] * 3


def test_run_in_processes_gives_the_same_scoreboard() -> None:
    weeks = [week(1, name=A), week(2, name=A), week(1), week(2)]
    lines = {A: 40.0, B: 50.0}
    averages = {A: {1: 20.0}, B: {1: 20.0}}
    alone = scoreboard.run(weeks, lines=lines, averages=averages, paths=2)
    assert alone == scoreboard.run(
        weeks, lines=lines, averages=averages, paths=2, workers=2
    )
