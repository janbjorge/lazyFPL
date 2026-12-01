"""Command line: the composition root. Builds the adapters, runs the use cases,
prints the results."""

from __future__ import annotations

import logging
import math
from typing import Iterable, TypeVar

import typer
from tqdm.std import tqdm

from lazyfpl import conf
from lazyfpl.adapters.console import Console
from lazyfpl.adapters.files import FileRepository
from lazyfpl.adapters.fpl_api import FplApi
from lazyfpl.adapters.tinygrad_regressor import TinygradRegressor
from lazyfpl.application import usecases
from lazyfpl.application.populate import populate
from lazyfpl.domain import optimizer
from lazyfpl.domain.models import Player
from lazyfpl.domain.squad import Squad

T = TypeVar("T")

app = typer.Typer(help="Fantasy Premier League team optimizer.", no_args_is_help=True)
out = Console(conf.tabulate_format, conf.lookahead)


@app.callback()
def _setup() -> None:
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("lazyfpl").setLevel(logging.DEBUG if conf.debug else logging.INFO)


def _bar(
    items: Iterable[T] | None = None,
    desc: str | None = None,
    total: int | None = None,
) -> tqdm:
    return tqdm(items, desc=desc, total=total, ascii=True, ncols=80, unit_scale=True)


def _fpl() -> FplApi:
    return FplApi(conf.teamid, conf.profile, conf.sessionid)


def _players() -> list[Player]:
    """Every player, with xP from their trained model."""
    repo = FileRepository(conf.data)
    players, featurize = usecases.load_players(repo)
    return usecases.with_xp(
        players, repo, TinygradRegressor(), featurize, conf.lookahead, conf.backtrace
    )


@app.command()
def update() -> None:
    """Fetch the latest FPL data, retrain the models and report their accuracy.
    Run it once per gameweek."""
    repo, regressor = FileRepository(conf.data), TinygradRegressor()
    populate(_fpl(), repo, track=_bar)
    players, featurize = usecases.load_players(repo)
    usecases.train(
        players, repo, regressor, featurize, backtrace=conf.backtrace, track=_bar
    )
    print(
        out.backeval(
            usecases.backeval(players, repo, regressor, featurize, conf.backtrace)
        )
    )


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
        ranked = usecases.differentials(_players(), top, no_news, conf.backtrace)
        print(out.table([out.row(p) for p in ranked]))
    else:
        ranked = usecases.show(_players(), top, no_news)
        print(out.players(ranked, Squad(ranked).best_lineup()))


@app.command()
def squad(
    budget: int = typer.Option(1000, help="Budget in tenths of a million."),
    include: list[str] = typer.Option(
        [], help="Players or teams every squad must include."
    ),
    exclude: list[str] = typer.Option([], help="Players or teams to leave out."),
    top: int = typer.Option(3, help="Number of squads to show."),
) -> None:
    """Build the squads with the highest expected points (xP). Best squad last."""
    pool, included = usecases.lineup_pool(_players(), include, exclude, conf.backtrace)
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
    print("\n\n".join(out.squad(s) for s in squads) or "No squad fits the budget.")


@app.command()
def team(
    transfers: int = typer.Option(0, help="Suggest swaps of up to N players."),
    add: list[str] = typer.Option([], help="Players every transfer must bring in."),
    exclude: list[str] = typer.Option([], help="Players or teams not to bring in."),
) -> None:
    """Show your current team and, with --transfers, the best transfers.
    Best transfer last."""
    everyone = _players()
    current = usecases.my_team(_fpl(), everyone)
    print(out.squad(current))
    if transfers:
        pool = usecases.transfer_pool(everyone, add, exclude, conf.backtrace)
        for trans in usecases.best_transfers(current, pool, add, transfers):
            print(out.transfer(trans))


if __name__ == "__main__":
    app()
