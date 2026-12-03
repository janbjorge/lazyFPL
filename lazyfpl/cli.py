"""Command line: the composition root. Builds the adapters, runs the use cases,
prints the results."""

from __future__ import annotations

import datetime as dt
import logging
import math
import sys
from typing import TYPE_CHECKING, TypeVar

import typer
from tqdm.std import tqdm

from lazyfpl import conf
from lazyfpl.adapters.console import Console
from lazyfpl.adapters.files import FileRepository
from lazyfpl.adapters.fpl_api import FplApi
from lazyfpl.adapters.fpl_team import FplPrivateTeam, FplPublicTeam, save_login
from lazyfpl.adapters.ridge_regressor import RidgeRegressor
from lazyfpl.application import usecases
from lazyfpl.application.populate import populate
from lazyfpl.domain import optimizer
from lazyfpl.domain.ids import EntryId
from lazyfpl.domain.squad import best_lineup

if TYPE_CHECKING:
    from collections.abc import Iterable

    from lazyfpl.application.ports import TeamSource
    from lazyfpl.domain.models import Player

T = TypeVar("T")

app = typer.Typer(help="Fantasy Premier League team optimizer.", no_args_is_help=True)
out = Console(conf.tabulate_format, conf.lookahead)
LOGIN = conf.data / "fpl-login.json"  # FPL tokens, written by `fpl login`


@app.callback()
def _setup() -> None:
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("lazyfpl").setLevel(logging.DEBUG if conf.debug else logging.INFO)


def _bar[T](
    items: Iterable[T] | None = None,
    desc: str | None = None,
    total: int | None = None,
) -> tqdm:
    return tqdm(items, desc=desc, total=total, ascii=True, ncols=80, unit_scale=True)


def _players() -> list[Player]:
    """Every player, with xP from their trained model."""
    repo = FileRepository(conf.data)
    now = dt.datetime.now(dt.UTC)
    players, features = usecases.load_players(repo, now)
    return usecases.with_xp(players, features, repo, RidgeRegressor(), conf.lookahead)


@app.command()
def update() -> None:
    """Fetch the latest FPL data, retrain the xP model and report its accuracy.
    Run it once per gameweek."""
    repo = FileRepository(conf.data)
    populate(FplApi(), repo, track=_bar)
    print(out.backeval(usecases.train(repo, RidgeRegressor())))


@app.command()
def players(
    top: int = typer.Option(None, "--top", "-t", help="Top N players per position."),
    differential: bool = typer.Option(
        False, help="Favour players few managers own: rank by xP per owner."
    ),
    no_news: bool = typer.Option(False, help="Drop players with news attached."),
) -> None:
    """List players by expected points (xP)."""
    if differential:
        ranked = usecases.differentials(
            _players(),
            top,
            no_news=no_news,
            backtrace=conf.backtrace,
            lookahead=conf.lookahead,
        )
        print(out.table([out.row(p) for p in ranked]))
    else:
        ranked = usecases.show(_players(), top, no_news=no_news)
        print(out.players(ranked, best_lineup(ranked)))


@app.command()
def squad(
    budget: int = typer.Option(1000, help="Budget in tenths of a million."),
    include: list[str] = typer.Option([], help="Players every squad must include."),
    exclude: list[str] = typer.Option([], help="Players or teams to leave out."),
    top: int = typer.Option(3, help="Number of squads to show."),
) -> None:
    """Build the squads with the highest expected points (xP). Best squad last."""
    try:
        pool, included = usecases.lineup_pool(
            _players(), include, exclude, conf.backtrace, conf.lookahead
        )
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    combinations = optimizer.squad_combinations(pool, included)
    with _bar(total=math.prod(len(c) for c in combinations.values())) as bar:
        squads = optimizer.lineups_xp(
            gkp_combinations=combinations["GKP"],
            def_combinations=combinations["DEF"],
            mid_combinations=combinations["MID"],
            fwd_combinations=combinations["FWD"],
            budget=budget,
            n_squads=top,
            progress=bar,
        )
    print(
        "\n\n".join(out.squad(s) for s in squads)
        or "No squad of the candidates fits the budget. "
        "Raise --budget or drop an --include."
    )


@app.command()
def team(
    team_id: int | None = typer.Option(
        conf.teamid, help="Your FPL team id, from its URL. Defaults to FPL_TEAMID."
    ),
    transfers: int = typer.Option(
        0, min=0, max=3, help="Suggest swaps of up to N players, at most 3."
    ),
    add: list[str] = typer.Option([], help="Players every transfer must bring in."),
    exclude: list[str] = typer.Option([], help="Players or teams not to bring in."),
) -> None:
    """Show your current team and, with --transfers, the best transfers.
    Best transfer last. Without `fpl login`: your team at the last deadline."""
    if team_id is None:
        msg = "Give --team-id or set FPL_TEAMID."
        raise typer.BadParameter(msg)
    source: TeamSource = FplPrivateTeam(LOGIN) if LOGIN.exists() else FplPublicTeam()
    current = source.current_team(EntryId(team_id))
    everyone = _players()
    squad = usecases.my_team(current, everyone)
    print(out.current_team(current))
    print(out.squad(squad))
    if transfers:
        free = current.free_transfers
        try:
            pool = usecases.transfer_pool(
                everyone, add, exclude, conf.backtrace, conf.lookahead
            )
            found = usecases.best_transfers(
                squad, pool, add, transfers, current.bank, free
            )
        except ValueError as e:
            raise typer.BadParameter(str(e)) from e
        for trans in found:
            print(out.transfer(trans, usecases.transfer_hit(trans, free)))
        if not found:
            print("No transfers found.")


@app.command()
def login() -> None:
    """Save your FPL login from stdin, so `fpl team` sees transfers made since
    the deadline. The README says how to copy it from the browser. The saved token
    can act on your FPL account: it is kept in FPL_DATA, readable only by you."""
    save_login(LOGIN, sys.stdin.read())
    print(f"Saved to {LOGIN}.")


if __name__ == "__main__":
    app()
