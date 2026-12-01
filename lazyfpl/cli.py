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
from lazyfpl.application import populate as populate_usecase, usecases
from lazyfpl.domain import optimizer
from lazyfpl.domain.models import Player
from lazyfpl.domain.squad import Squad

T = TypeVar("T")

app = typer.Typer(
    help="Tool for managing LazyFPL.",
    no_args_is_help=True,
)
out = Console(conf.tabulate_format, conf.lookahead)


@app.callback()
def _setup() -> None:
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("lazyfpl").setLevel(logging.DEBUG if conf.debug else logging.INFO)


def _bar(
    iterable: Iterable[T] | None = None,
    desc: str | None = None,
    total: int | None = None,
) -> tqdm:
    return tqdm(iterable, desc=desc, total=total, ascii=True, ncols=80, unit_scale=True)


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
def populate() -> None:
    """Populate the database with team data."""
    populate_usecase.populate(
        _fpl(),
        FileRepository(conf.data),
        track=lambda items, desc, total: _bar(items, desc=desc, total=total),
    )


@app.command()
def train(
    epochs: int = typer.Option(
        5,
        help="Number of training epochs.",
    ),
    lr: float = typer.Option(
        0.01,
        help="Learning rate for the optimizer.",
    ),
    min_mtm: int = typer.Option(
        60,
        help="Minimum mean time metric for filtering players.",
    ),
    upsample: int = typer.Option(
        16,
        help="Factor for upsampling the training data.",
    ),
    batch_size: int = typer.Option(
        16,
        help="Batch size for training.",
    ),
    no_news: bool = typer.Option(
        False,
        help="Exclude players with news attached to them.",
    ),
) -> None:
    """Train the ML model on the populated data."""
    repo = FileRepository(conf.data)
    players, featurize = usecases.load_players(repo)
    players = [
        p
        for p in players
        if p.mtm(conf.backtrace) >= min_mtm and not (no_news and p.news)
    ]
    with _bar(total=len(players)) as bar:
        for player in usecases.train(
            players,
            repo,
            TinygradRegressor(),
            featurize,
            epochs=epochs,
            lr=lr,
            upsample=upsample,
            batch_size=batch_size,
            lookahead=conf.lookahead,
            backtrace=conf.backtrace,
        ):
            if player is not None:
                bar.write(
                    f"{player.xP or 0.0:<6.1f} "
                    + f"{player.webname} "
                    + f"({player.team_short}) - "
                    + f"{out.upcoming(player)}"
                )
            bar.update(1)


@app.command()
def show(
    top: int = typer.Option(
        None,
        help="Top N players per position.",
    ),
    no_news: bool = typer.Option(
        False,
        help="Drop players with news attached to them.",
    ),
) -> None:
    """Show player database"""
    players = usecases.show(_players(), top, no_news)
    print(out.players(players, Squad(players).best_lineup()))


@app.command()
def transfer(
    max_transfers: int = typer.Argument(
        ...,
        help="Maximum number of transfers allowed.",
    ),
    add: list[str] = typer.Option(
        [],
        help="Players to add.",
    ),
    exclude: list[str] = typer.Option(
        [],
        help="Players to exclude.",
    ),
    min_mtm: float = typer.Option(
        60.0,
        help="Minimum mean time metric.",
    ),
    min_xp: float = typer.Option(
        6.0,
        help="Minimum expected points.",
    ),
    no_news: bool = typer.Option(
        False,
        help="Exclude players with news attached to them.",
    ),
    remove: list[str] = typer.Option(
        [],
        help="Players to remove.",
    ),
) -> None:
    """Pick transfer options based on specified constraints."""
    players = _players()
    pool = usecases.transfer_pool(
        players, add, exclude, min_mtm, min_xp, no_news, conf.backtrace
    )
    print(">>> Pool")
    print(out.squad(Squad(pool)))

    print("\n>>>> Current team")
    team = usecases.my_team(_fpl(), players)
    print(out.squad(team))
    print()

    for trans in usecases.best_transfers(team, pool, add, remove, max_transfers, print):
        print(out.transfer(trans))


@app.command(name="lineup")
def lineup_optimizer(
    budget_lower: int = typer.Option(
        900,
        help="Lower budget limit.",
    ),
    budget_upper: int = typer.Option(
        1000,
        help="Upper budget limit.",
    ),
    gkp_def_not_same_team: bool = typer.Option(
        False,
        help="Goalkeeper and defenders should not be from the same team.",
    ),
    include: list[str] = typer.Option(
        [],
        help="Players to include in the lineup.",
    ),
    keep_squad: int = typer.Option(
        1000,
        help="Number of lineups to keep.",
    ),
    max_def_per_team: int = typer.Option(
        3,
        help="Maximum number of defenders per team.",
    ),
    max_players_per_team: int = typer.Option(
        3,
        help="Maximum number of players per team.",
    ),
    min_mtm: float = typer.Option(
        60.0,
        help="Minimum mean time metric.",
    ),
    min_xp: float = typer.Option(
        6.0,
        help="Minimum expected points.",
    ),
    no_news: bool = typer.Option(
        False,
        help="Exclude players with news attached to them.",
    ),
    remove: list[str] = typer.Option(
        [],
        help="Players to remove from consideration.",
    ),
    top_position_price: int = typer.Option(
        0,
        help="Top players per position by price.",
    ),
) -> None:
    """Optimize the best possible lineup within given constraints."""
    pool, included = usecases.lineup_pool(
        _players(),
        include,
        min_mtm,
        min_xp,
        no_news,
        remove,
        top_position_price,
        conf.backtrace,
    )
    print(out.squad(Squad(pool)))

    combinations = optimizer.squad_combinations(pool, included)
    total = math.prod(len(c) for c in combinations.values())
    print(f"Goalkeeper combinations: {len(combinations['GKP']):.1e}")
    print(f"Defender   combinations: {len(combinations['DEF']):.1e}")
    print(f"Midfielder combinations: {len(combinations['MID']):.1e}")
    print(f"Forwarder  combinations: {len(combinations['FWD']):.1e}")
    print(f"Total      combinations: {total:.1e}")

    with _bar(total=total) as bar:
        squads = optimizer.lineups_xp(
            gkp_combinations=combinations["GKP"],
            def_combinations=combinations["DEF"],
            mid_combinations=combinations["MID"],
            fwd_combinations=combinations["FWD"],
            budget_lower=budget_lower,
            budget_upper=budget_upper,
            max_players_per_team=max_players_per_team,
            n_squads=keep_squad,
            progress=bar,
        )
    squads = usecases.rank_squads(
        squads, gkp_def_not_same_team, max_def_per_team, conf.lookahead
    )
    if not squads:
        print("No squad fits the constraints.")
        return

    print("\n\n".join(out.squad(s) for s in squads))

    mincxp = min(s.CxP() for s in squads)
    maxxcp = max(s.CxP() for s in squads)
    minss = min(s.sscore(conf.lookahead) for s in squads)
    maxss = max(s.sscore(conf.lookahead) for s in squads)
    mints = min(s.tsscore(conf.lookahead) for s in squads)
    maxts = max(s.tsscore(conf.lookahead) for s in squads)

    print("")
    print(
        f"Min CxP: {mincxp:.1f}",
        f"Max CxP: {maxxcp:.1f}",
        f"Max-Min CxP: {(maxxcp - mincxp):.1f}",
    )
    print(
        f"Min ss: {minss:d}",
        f"Max ss: {maxss:d}",
        f"Max-Min ss: {(maxss - minss):d}",
    )
    print(
        f"Min ts: {mints:.2f}",
        f"Max ts: {maxts:.2f}",
        f"Max-Min ts: {(maxts - mints):.2f}",
    )


@app.command()
def differential(
    min_mtm: float = typer.Option(
        60.0,
        help="Minimum mean time metric.",
    ),
    min_selected: int = typer.Option(
        1000,
        "--min-selected",
        "-mc",
        help="Player must be selected by at least this amount of managers.",
    ),
    min_xp: float = typer.Option(
        6.0,
        help="Minimum expected points.",
    ),
    no_news: bool = typer.Option(
        False,
        help="Exclude players with news attached to them.",
    ),
    top: int = typer.Option(
        None,
        "--top",
        "-t",
        help="Top N players per position.",
    ),
) -> None:
    """Show differentials based on specified criteria."""
    print(
        out.table(
            [
                out.row(p)
                for p in usecases.differentials(
                    _players(),
                    min_mtm,
                    min_selected,
                    min_xp,
                    no_news,
                    top,
                    conf.backtrace,
                )
            ]
        )
    )


@app.command()
def backeval() -> None:
    """Validate the accuracy of the models predictions"""
    repo = FileRepository(conf.data)
    players, featurize = usecases.load_players(repo)
    print(
        out.backeval(
            usecases.backeval(
                players, repo, TinygradRegressor(), featurize, conf.backtrace
            )
        )
    )


@app.command()
def team() -> None:
    """Show the current team."""
    print(out.squad(usecases.my_team(_fpl(), _players())))


if __name__ == "__main__":
    app()
