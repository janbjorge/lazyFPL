"""Use cases. They reach storage, the FPL API and the ML backend only via ports."""

from __future__ import annotations

import dataclasses
import itertools
import logging
from typing import Iterable, Sequence

from lazyfpl.application.ports import Regressor, Repository, Track, untracked
from lazyfpl.domain import prediction
from lazyfpl.domain.ids import Price
from lazyfpl.domain.models import CurrentTeam, Player, position_order
from lazyfpl.domain.squad import Squad
from lazyfpl.domain.transfer import Transfer, transfer

log = logging.getLogger(__name__)

# Candidate filters shared by every command.
MIN_MTM = 60.0  # mean minutes over the last `backtrace` games
MIN_XP = 6.0
MIN_SELECTED = 1000  # differentials: owned by at least this many managers


def load_players(repo: Repository) -> tuple[list[Player], prediction.Featurizer]:
    """Players with at least one played and one upcoming game (xP unset), and
    the featurizer fitted on every stored game."""
    games = repo.games()
    prices = repo.prices()
    pool = list[Player]()
    for pid, group in itertools.groupby(
        sorted(games, key=lambda g: (g.player_id, g.kickoff)),
        key=lambda g: g.player_id,
    ):
        fixtures = list(group)
        upcoming = [g for g in fixtures if g.upcoming]
        played = [g for g in fixtures if not g.upcoming]
        if not upcoming or not played:
            log.debug("Skipping %s: no played or no upcoming game.", fixtures[0].player)
            continue
        pool.append(
            Player(
                id=pid,
                code=fixtures[-1].player_code,
                fixtures=fixtures,
                name=fixtures[-1].player,
                news=fixtures[-1].news,
                position=fixtures[-1].position,
                price=prices[pid],
                selected=played[-1].selected,
                team=upcoming[0].team,
                team_short=upcoming[0].team_short,
                webname=fixtures[-1].webname,
                xP=None,
            )
        )
    return pool, prediction.Featurizer.from_games(games)


def _predictor(
    repo: Repository, regressor: Regressor, player: Player
) -> prediction.Predict:
    if (model := repo.load_model(player.id)) is None:
        raise ValueError(
            f"No model for {player.name=} / {player.team=} / {player.id=}."
        )
    return regressor.predictor(model)


def with_xp(
    players: Sequence[Player],
    repo: Repository,
    regressor: Regressor,
    featurize: prediction.Featurizer,
    lookahead: int,
    backtrace: int,
) -> list[Player]:
    """Copies of `players` with xP from their stored model (None without one)."""
    out = list[Player]()
    for player in players:
        try:
            expected = prediction.expected_points(
                player,
                _predictor(repo, regressor, player),
                featurize,
                lookahead,
                backtrace,
            )
        except ValueError:
            log.debug("No xP for %s.", player.name, exc_info=True)
            out.append(player)
        else:
            out.append(dataclasses.replace(player, xP=round(sum(expected), 1)))
    return out


def train(
    players: Sequence[Player],
    repo: Repository,
    regressor: Regressor,
    featurize: prediction.Featurizer,
    *,
    backtrace: int,
    track: Track = untracked,
    epochs: int = 5,
    lr: float = 0.01,
    upsample: int = 16,
    batch_size: int = 16,
) -> None:
    """Fits and stores one model per player who plays at least MIN_MTM minutes."""
    regulars = [p for p in players if p.mtm(backtrace) >= MIN_MTM]
    for player in track(regulars, "Train", len(regulars)):
        try:
            x, y = zip(
                *prediction.samples(player.fixtures, featurize, upsample, backtrace)
            )
            model = regressor.fit(x, y, epochs=epochs, lr=lr, batch_size=batch_size)
        except (IndexError, ValueError):
            log.debug("Not training %s.", player.name, exc_info=True)
        except Exception:
            log.exception("Training %s failed.", player.name)
        else:
            repo.save_model(player.id, model)


def backeval(
    players: Sequence[Player],
    repo: Repository,
    regressor: Regressor,
    featurize: prediction.Featurizer,
    backtrace: int,
    top_n_total_points: int = 100,
) -> list[tuple[Player, list[prediction.PredictionOutcome]]]:
    """Back-tests the models of the `top_n_total_points` highest scorers."""
    chosen = sorted(
        sorted(players, key=lambda x: x.tp())[-top_n_total_points:],
        key=lambda x: (x.team, position_order(x.position), x.name),
    )
    results = []
    for player in chosen:
        try:
            predict = _predictor(repo, regressor, player)
            results.append(
                (player, prediction.backtest(player, predict, featurize, backtrace))
            )
        except ValueError:
            log.debug("No backeval for %s.", player.name, exc_info=True)
    return results


def my_team(team: CurrentTeam, players: Sequence[Player]) -> Squad:
    """The team's players, priced at what selling each raises when that is known."""
    selling = {pick.player: pick.selling_price for pick in team.picks}
    missing = selling.keys() - {p.id for p in players}
    if missing:
        log.warning(
            "Picks not in the data, left out of your squad: %s.", sorted(missing)
        )
    return Squad(
        [
            p if (sell := selling[p.id]) is None else dataclasses.replace(p, price=sell)
            for p in players
            if p.id in selling
        ]
    )


def _top_per_position(players: Sequence[Player], top: int | None) -> list[Player]:
    """Keeps the first `top` of each run of same-position players."""
    return [
        p
        for _, group in itertools.groupby(
            players, key=lambda x: position_order(x.position)
        )
        for p in list(group)[:top]
    ]


def show(players: Sequence[Player], top: int | None, no_news: bool) -> list[Player]:
    ranked = sorted(
        players,
        key=lambda x: (position_order(x.position), x.xP or 0),
        reverse=True,
    )
    return _top_per_position([p for p in ranked if not (no_news and p.news)], top)


def differentials(
    players: Sequence[Player],
    top: int | None,
    no_news: bool,
    backtrace: int,
) -> list[Player]:
    """Players few managers own, ranked by xP per owner within each position."""
    pool = sorted(
        [
            p
            for p in players
            if not (no_news and p.news)
            and p.selected > MIN_SELECTED
            and (p.xP or 0) > MIN_XP
            and p.mtm(backtrace) > MIN_MTM
        ],
        key=lambda x: (
            -position_order(x.position),
            -(x.xP or 0) / (x.selected or 1),
        ),
    )
    return sorted(
        _top_per_position(pool, top),
        key=lambda x: (-position_order(x.position), -(x.xP or 0)),
    )


def _matches(names: Iterable[str], *fields: str) -> bool:
    """True when any field equals one of the names, ignoring case."""
    folded = {n.casefold() for n in names}
    return any(f.casefold() in folded for f in fields)


def lineup_pool(
    players: Sequence[Player],
    include: list[str],
    exclude: list[str],
    backtrace: int,
) -> tuple[list[Player], list[Player]]:
    """The candidate pool and the players that every squad must include.
    `include` takes webnames or names; `exclude` takes webnames or teams."""
    pool = [
        p
        for p in players
        if p.xP is not None
        and p.xP >= MIN_XP
        and p.mtm(backtrace) >= MIN_MTM
        and not _matches(exclude, p.webname, p.team)
    ]
    included = list({p for p in players if _matches(include, p.webname, p.name)})
    return list(set(pool + included)), included


def transfer_pool(
    players: Sequence[Player],
    add: list[str],
    exclude: list[str],
    backtrace: int,
) -> list[Player]:
    """Transfer candidates; `exclude` takes webnames or team names."""
    pool = [
        p
        for p in players
        if p.xP is not None
        and p.xP >= MIN_XP
        and p.mtm(backtrace) >= MIN_MTM
        and not _matches(exclude, p.webname, p.team)
    ]
    return pool + [p for p in players if _matches(add, p.webname)]


def best_transfers(
    team: Squad,
    pool: Sequence[Player],
    add: list[str],
    max_transfers: int,
    bank: Price,
) -> list[Transfer]:
    """The 100 transfers with the highest xP gain, best last. Each costs at most
    the bank plus what the sold players raise."""
    return sorted(
        transfer(
            current=team.players,
            pool=list(set(pool)),
            add=[p for p in pool if _matches(add, p.webname)],
            max_transfers=max_transfers,
            bank=bank,
        ),
        key=lambda x: x.bought.xP - x.sold.xP,
    )[-100:]
