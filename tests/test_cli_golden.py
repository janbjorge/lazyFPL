from __future__ import annotations

import dataclasses
import os
import pathlib
import shlex

import pytest
from typer.testing import CliRunner

from lazyfpl import cli, conf
from lazyfpl.adapters.console import Console
from lazyfpl.adapters.files import FileRepository
from lazyfpl.application.usecases import Scored
from lazyfpl.domain.ids import PlayerCode, PlayerId, Price
from lazyfpl.domain.models import CURRENT_SESSION, POSITIONS, CurrentTeam, Pick
from lazyfpl.domain.planner import Kind, Plan, Week
from tests.factories import game, player

GOLDEN = pathlib.Path(__file__).parent / "golden"
TEAMS = ["Arsenal", "Chelsea", "Liverpool", "Man City", "Spurs", "Newcastle"]
TEAMS += ["Aston Villa", "West Ham"]
SHORT = ["ARS", "CHE", "LIV", "MCI", "TOT", "NEW", "AVL", "WHU"]
# webname, position, team index, price, xP, selected, minutes, news
ROWS: list[tuple[str, POSITIONS, int, int, float, int, int, str]] = [
    ("Raya", "GKP", 0, 55, 7.1, 5200, 90, ""),
    ("Alisson", "GKP", 2, 56, 7.6, 18000, 90, ""),
    ("Vicario", "GKP", 4, 45, 6.6, 700, 90, ""),
    ("Gabriel", "DEF", 0, 62, 7.9, 30000, 88, ""),
    ("Colwill", "DEF", 1, 45, 6.4, 800, 80, ""),
    ("Gvardiol", "DEF", 3, 61, 8.2, 12000, 85, ""),
    ("Trent", "DEF", 2, 70, 9.3, 45000, 90, ""),
    ("VanDijk", "DEF", 2, 60, 8.1, 600, 90, ""),
    ("Porro", "DEF", 4, 55, 7.4, 2500, 82, "Knock, 75% chance"),
    ("Kilman", "DEF", 7, 48, 6.9, 1500, 90, ""),
    ("Botman", "DEF", 5, 48, 6.2, 900, 25, ""),
    ("Saka", "MID", 0, 90, 9.8, 55000, 86, ""),
    ("Palmer", "MID", 1, 95, 10.6, 60000, 84, ""),
    ("Salah", "MID", 2, 120, 11.4, 70000, 90, ""),
    ("Foden", "MID", 3, 70, 8.6, 9000, 78, ""),
    ("Maddison", "MID", 4, 60, 7.7, 1500, 75, "Doubtful, ankle"),
    ("Gordon", "MID", 5, 60, 7.0, 4000, 81, ""),
    ("Bowen", "MID", 7, 65, 8.9, 3000, 89, ""),
    ("Almiron", "MID", 7, 55, 5.4, 400, 79, ""),
    ("Haaland", "FWD", 3, 140, 12.9, 85000, 87, ""),
    ("Isak", "FWD", 5, 80, 9.1, 20000, 83, ""),
    ("Watkins", "FWD", 6, 76, 8.0, 7000, 92, ""),
    ("Jackson", "FWD", 1, 62, 7.3, 2000, 76, ""),
    ("Solanke", "FWD", 4, 72, 6.8, 800, 30, ""),
]
POOL = []
for i, (web, pos, t, price, xp, sel, mins, news) in enumerate(ROWS, 1):
    ids: dict[str, object] = {
        "player_id": i,
        "player_code": 1000 + i,
        "webname": web,
        "position": pos,
    }
    ids |= {"player": f"{web} Name", "team": TEAMS[t], "team_strength": 2 + t % 4}
    fixtures = []
    for n in range(7):
        o = (t + 1 + (i + n * 3) % 7) % 8 if n > 3 else (t + 3) % 8
        opp: dict[str, object] = {"opponent": TEAMS[o], "opponent_short": SHORT[o]}
        opp |= {"opponent_strength": 2 + o % 4, "selected": sel}
        opp["session"] = CURRENT_SESSION
        if n > 3:
            opp["upcoming"] = True
        else:
            opp |= {"minutes": mins - n, "points": (i + n) % 7}
        fixtures.append(game(n, **ids, **opp))
    base = player(4, 3)
    weekly = (round(0.5 * xp, 2), round(0.3 * xp, 2), round(0.2 * xp, 2))
    POOL.append(
        dataclasses.replace(
            base, id=PlayerId(i), code=PlayerCode(1000 + i), xP=xp, xP_gw=weekly
        )
    )
    POOL[-1].fixtures, POOL[-1].name, POOL[-1].news = fixtures, f"{web} Name", news
    POOL[-1].position, POOL[-1].price, POOL[-1].selected = pos, price, sel
    POOL[-1].team, POOL[-1].webname = TEAMS[t], web
SELL = {"Saka": 94, "Trent": 66, "Botman": 50}
PICKS = "Raya Alisson Gabriel Colwill Trent Porro Botman Saka Foden Maddison Gordon"
PICKS += " Almiron Isak Solanke Watkins"
by_web = {p.webname: p.id for p in POOL}
price = {p.webname: p.price for p in POOL}
TEAM = CurrentTeam(
    picks=tuple(Pick(by_web[w], Price(SELL.get(w, price[w]))) for w in PICKS.split()),
    bank=Price(15),
    free_transfers=1,
)
CASES = {
    "players": "players",
    "players_top_no_news": "players --top 2 --no-news",
    "players_differential": "players --differential",
    "squad": "squad",
    "squad_budget_include_exclude": (
        "squad --budget 995 --include Isak --exclude 'West Ham'"
    ),
    "team": "team",
    "team_include_exclude": "team --include Palmer --exclude Liverpool",
}


class FakeTeam:
    def __init__(self, login: pathlib.Path) -> None:
        assert login.exists()

    def current_team(self, entry: int) -> CurrentTeam:
        return TEAM


@pytest.mark.parametrize("name", CASES)
def test_cli_golden(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(cli, "_players", lambda: POOL)
    monkeypatch.setattr(cli, "out", Console("tsv", 3))
    monkeypatch.setattr(conf, "backtrace", 3)
    (tmp_path / "login.json").write_text("{}")
    monkeypatch.setattr(cli, "LOGIN", tmp_path / "login.json")
    monkeypatch.setattr(cli, "FplPrivateTeam", FakeTeam)
    args = shlex.split(CASES[name]) + (["--team-id", "1"] if name[0] == "t" else [])
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    golden = GOLDEN / f"{name}.txt"
    if os.environ.get("UPDATE_GOLDEN") == "1":
        golden.parent.mkdir(exist_ok=True)
        golden.write_text(result.stdout)
    assert result.stdout == golden.read_text()


def test_team_stops_without_login(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(cli, "_players", lambda: POOL)
    monkeypatch.setattr(cli, "LOGIN", tmp_path / "missing.json")
    result = CliRunner().invoke(cli.app, ["team", "--team-id", "1"])
    assert result.exit_code != 0
    assert "fpl login" in result.output
    assert len(result.output.strip().splitlines()) == 1


class FakeApi:
    def line(self) -> int:
        return 1800

    def averages(self) -> dict[int, int]:
        return {}

    def chips(self) -> list[tuple[Kind, int, int]]:
        return [("bboost", 1, 19), ("3xc", 1, 19)]  # a new squad plays neither


def test_shadow_logs_the_plan_of_a_new_squad(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(cli, "_players", lambda: POOL)
    monkeypatch.setattr(cli, "out", Console("tsv", 3))
    monkeypatch.setattr(conf, "data", tmp_path)
    monkeypatch.setattr(cli, "FplApi", FakeApi)
    for _ in range(2):  # the second run replaces the gameweek's line
        result = CliRunner().invoke(cli.app, ["shadow"])
        assert result.exit_code == 0, result.output
        assert result.stdout == (GOLDEN / "squad.txt").read_text()
    assert len((tmp_path / "decisions.jsonl").read_text().splitlines()) == 1
    FileRepository(tmp_path).replace([g for p in POOL for g in p.fixtures], {})
    result = CliRunner().invoke(cli.app, ["log"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "No finished gameweek in the log.\n"


def test_plan_names_the_chip_a_week_plays() -> None:
    squad = [pick.player for pick in TEAM.picks]
    week = Week(
        xi=tuple(squad[:11]),
        bench=tuple(squad[11:]),
        captain=squad[0],
        vice=squad[1],
        buys=(),
        sells=(),
        hits=0,
        expected=60.0,
        chip="bboost",
    )
    weeks = (week, dataclasses.replace(week, hits=1, chip="3xc"))
    plan = Plan(weeks=(*weeks, dataclasses.replace(week, chip=None)))
    lines = Console("tsv", 3).plan(plan, POOL).splitlines()
    assert lines[0] == "GW 5: 60.0 xP, no transfers, bench boost"
    assert lines[-2:] == [
        "GW 6: 60.0 xP, no transfers, hit -4, triple captain",
        "GW 7: 60.0 xP, no transfers",
    ]


def test_log_table_golden() -> None:
    rows = [
        Scored(gameweek=5, points=61, expected=55.04, average=50, line=58),
        Scored(gameweek=6, points=44, expected=52.5, average=49, line=None),
    ]
    text = Console("tsv", 3).log(rows) + "\n"
    golden = GOLDEN / "log.txt"
    if os.environ.get("UPDATE_GOLDEN") == "1":
        golden.write_text(text)
    assert text == golden.read_text()
    assert Console("tsv", 3).log([]) == "No finished gameweek in the log."
