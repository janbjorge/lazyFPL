"""Use cases. They reach storage, the FPL API and the ML backend only via ports."""

from __future__ import annotations

import collections
import dataclasses
import itertools
import logging
from typing import Callable, Iterator, Sequence

from lazyfpl.application.ports import FplSource, Regressor, Repository
from lazyfpl.domain import optimizer, prediction
from lazyfpl.domain.models import Player, position_order
from lazyfpl.domain.squad import Squad, gkp_def_same_team
from lazyfpl.domain.transfer import Transfer, transfer

log = logging.getLogger(__name__)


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
    epochs: int,
    lr: float,
    upsample: int,
    batch_size: int,
    lookahead: int,
    backtrace: int,
) -> Iterator[Player | None]:
    """Fits and stores one model per player. Yields the player with fresh xP,
    or None when it was skipped."""
    for player in players:
        try:
            x, y = zip(
                *prediction.samples(player.fixtures, featurize, upsample, backtrace)
            )
            model = regressor.fit(x, y, epochs=epochs, lr=lr, batch_size=batch_size)
        except (IndexError, ValueError):
            log.debug("Not training %s.", player.name, exc_info=True)
            yield None
        except Exception:
            log.exception("Training %s failed.", player.name)
            yield None
        else:
            repo.save_model(player.id, model)
            yield with_xp([player], repo, regressor, featurize, lookahead, backtrace)[0]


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


def my_team(source: FplSource, players: Sequence[Player]) -> Squad:
    picks = set(source.picks())
    return Squad([p for p in players if p.id in picks])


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
    min_mtm: float,
    min_selected: int,
    min_xp: float,
    no_news: bool,
    top: int | None,
    backtrace: int,
) -> list[Player]:
    pool = sorted(
        [
            p
            for p in players
            if not (no_news and p.news)
            and p.selected > min_selected
            and (p.xP or 0) > min_xp
            and p.mtm(backtrace) > min_mtm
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


def lineup_pool(
    players: Sequence[Player],
    include: list[str],
    min_mtm: float,
    min_xp: float,
    no_news: bool,
    remove: list[str],
    top_position_price: int,
    backtrace: int,
) -> tuple[list[Player], list[Player]]:
    """The candidate pool and the players that every squad must include.
    `remove` takes webnames or team names."""
    pool = [
        p
        for p in players
        if p.xP is not None and p.mtm(backtrace) >= min_mtm and p.xP >= min_xp
    ]

    if no_news:
        pool = [p for p in pool if not p.news]

    player_names = {p.webname.lower() for p in pool}
    removed = {r.lower() for r in remove if r.lower() in player_names}
    pool = [p for p in pool if p.webname.lower() not in removed]

    team_names = {p.team.lower() for p in pool}
    removed_teams = {r.lower() for r in remove if r.lower() in team_names}
    pool = [p for p in pool if p.team.lower() not in removed_teams]

    if top_position_price:
        pool = list(set(optimizer.position_price_candidates(pool, top_position_price)))

    included = list(
        {
            p
            for p in players
            if p.webname in include or p.name in include or p.team in include
        }
    )
    return list(set(pool + included)), included


def rank_squads(
    squads: Sequence[Squad],
    gkp_def_not_same_team: bool,
    max_def_per_team: int,
    lookahead: int,
) -> list[Squad]:
    if gkp_def_not_same_team:
        squads = [s for s in squads if not gkp_def_same_team(s.players)]

    if max_def_per_team:
        squads = [
            s
            for s in squads
            if max(
                collections.Counter(p.team for p in s if p.position == "DEF").values()
            )
            <= max_def_per_team
        ]

    return sorted(squads, key=lambda x: -x.tsscore(lookahead))


def transfer_pool(
    players: Sequence[Player],
    add: list[str],
    exclude: list[str],
    min_mtm: float,
    min_xp: float,
    no_news: bool,
    backtrace: int,
) -> list[Player]:
    """Transfer candidates; `exclude` takes webnames or team names."""
    pool = [
        p
        for p in players
        if p.xP is not None
        and p.webname not in exclude
        and p.team not in exclude
        and (not min_xp or p.xP >= min_xp)
        and (not min_mtm or p.mtm(backtrace) >= min_mtm)
        and not (no_news and p.news)
    ]
    return pool + [p for p in players if p.webname in add]


def best_transfers(
    team: Squad,
    pool: Sequence[Player],
    add: list[str],
    remove: list[str],
    max_transfers: int,
    log: Callable[[str], object],
) -> list[Transfer]:
    """The 100 transfers with the highest xP gain, best last."""
    return sorted(
        transfer(
            current=team.players,
            pool=list(set(pool)),
            add=[p for p in pool if p.webname in add],
            remove=[p for p in team.players if p.webname in remove],
            max_transfers=max_transfers,
            log=log,
        ),
        key=lambda x: x.bought.xP - x.sold.xP,
    )[-100:]
