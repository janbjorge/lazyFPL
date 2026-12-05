"""Command line: the composition root. Builds the adapters, runs the use cases,
prints the results."""

from __future__ import annotations

import datetime as dt
import logging
import sys
from typing import TYPE_CHECKING, TypeVar

import typer
from tqdm.std import tqdm

from lazyfpl import conf
from lazyfpl.adapters.console import Console
from lazyfpl.adapters.files import DecisionLog, FileRepository
from lazyfpl.adapters.fpl_api import FplApi
from lazyfpl.adapters.fpl_team import FplPrivateTeam, save_login
from lazyfpl.adapters.ridge_regressor import RidgeRegressor
from lazyfpl.application import usecases
from lazyfpl.application.populate import populate
from lazyfpl.domain.ids import EntryId, Price
from lazyfpl.domain.models import CurrentTeam

if TYPE_CHECKING:
    from collections.abc import Iterable

    from lazyfpl.domain.models import Player

T = TypeVar("T")

app = typer.Typer(help="Fantasy Premier League team planner.", no_args_is_help=True)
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
        print(out.players(ranked))


def _plan(team: CurrentTeam, include: list[str], exclude: list[str]) -> str:
    """The plan for `team`, as text."""
    everyone = _players()
    try:
        found = usecases.plan(everyone, team, include=include, exclude=exclude)
    except (ValueError, RuntimeError) as e:
        raise typer.BadParameter(str(e)) from e
    return out.plan(found, everyone)


@app.command()
def squad(
    budget: int = typer.Option(1000, help="Budget in tenths of a million."),
    include: list[str] = typer.Option([], help="Players the squad must include."),
    exclude: list[str] = typer.Option([], help="Players or teams to leave out."),
) -> None:
    """Plan a new squad within the budget for the next FPL_LOOKAHEAD gameweeks.
    Act on the first gameweek; the later ones show where the plan leads."""
    new = CurrentTeam(picks=(), bank=Price(budget), free_transfers=None)
    print(_plan(new, include, exclude))


@app.command()
def team(
    team_id: int | None = typer.Option(
        conf.teamid, help="Your FPL team id, from its URL. Defaults to FPL_TEAMID."
    ),
    include: list[str] = typer.Option(
        [], help="Players to own after this gameweek's transfers."
    ),
    exclude: list[str] = typer.Option([], help="Players or teams not to buy."),
) -> None:
    """Plan your transfers, lineup and captain for the next FPL_LOOKAHEAD
    gameweeks. Act on the first gameweek; the later ones show where the plan
    leads. Needs `fpl login`."""
    if team_id is None:
        msg = "Give --team-id or set FPL_TEAMID."
        raise typer.BadParameter(msg)
    if not LOGIN.exists():
        print(
            "`fpl team` needs your selling prices and free transfers: "
            "run `fpl login` first.",
            file=sys.stderr,
        )
        raise typer.Exit(1)
    current = FplPrivateTeam(LOGIN).current_team(EntryId(team_id))
    print(out.current_team(current))
    print(_plan(current, include, exclude))


@app.command()
def shadow() -> None:
    """Plan the shadow team's next gameweek and record it in the forward log.
    The shadow team is the tool's own team on paper: it needs no login. From its
    second gameweek on it also plays the season's chips."""
    store = DecisionLog(conf.data)
    everyone = _players()
    api = FplApi()
    try:
        decision, found = usecases.shadow(
            everyone,
            store.read(),
            now=dt.datetime.now(dt.UTC),
            line=api.line(),
            chips=api.chips(),
        )
    except (ValueError, RuntimeError) as e:
        raise typer.BadParameter(str(e)) from e
    store.save(decision)
    print(out.plan(found, everyone))


@app.command()
def log() -> None:
    """Score the shadow team's finished gameweeks against the average manager and
    the top-1% line."""
    print(
        out.log(
            usecases.scores(
                DecisionLog(conf.data).read(),
                FileRepository(conf.data).games(),
                FplApi().averages(),
            )
        )
    )


@app.command()
def login() -> None:
    """Save your FPL login from stdin: `fpl team` needs it for your selling
    prices, free transfers and transfers made since the deadline. The README says
    how to copy it from the browser. The saved token can act on your FPL account:
    it is kept in FPL_DATA, readable only by you."""
    save_login(LOGIN, sys.stdin.read())
    print(f"Saved to {LOGIN}.")


if __name__ == "__main__":
    app()
