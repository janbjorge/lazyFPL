"""Use cases. They reach storage, the FPL API and the ML backend only via ports."""

from __future__ import annotations

import dataclasses
import heapq
import itertools
import logging
from typing import TYPE_CHECKING

from lazyfpl.domain import prediction
from lazyfpl.domain.features import Features
from lazyfpl.domain.history import History
from lazyfpl.domain.models import POSITIONS, CurrentTeam, Player, position_order
from lazyfpl.domain.transfer import Transfer, transfer

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Sequence

    from lazyfpl.application.ports import Regressor, Repository
    from lazyfpl.domain.ids import Price

log = logging.getLogger(__name__)

# Candidate filters shared by every command.
MIN_MTM = 60.0  # mean minutes over the last `backtrace` games
MIN_XP_PER_GW = 2.0  # times the gameweeks xP covers
# The squad search tries every combination: only the best by xP per position.
CANDIDATES: dict[POSITIONS, int] = {"GKP": 6, "DEF": 15, "MID": 15, "FWD": 8}
HIT = 4  # points per transfer beyond the free ones
MIN_SELECTED = 1000  # differentials: owned by at least this many managers


def load_players(repo: Repository, now: dt.datetime) -> tuple[list[Player], Features]:
    """Players with at least one played and one open upcoming game (xP unset), and
    the as-of features over every stored game, departed players' included. A game
    whose deadline passed by `now` is not upcoming for its player any more."""
    games = repo.games()
    prices = repo.prices()
    pool = list[Player]()
    # By code: a departed player's games keep an old id that a live player may have.
    for _, rows in itertools.groupby(
        sorted(games, key=lambda g: (g.player_code, g.kickoff)),
        key=lambda g: g.player_code,
    ):
        group = list(rows)
        fixtures = [
            g
            for g in group
            if not (g.upcoming and g.deadline is not None and g.deadline <= now)
        ]
        upcoming = [g for g in fixtures if g.upcoming]
        played = [g for g in fixtures if not g.upcoming]
        if not upcoming or not played:
            log.debug(
                "Skipping %s: no played or no open upcoming game.", group[0].player
            )
            continue
        live = upcoming[0]
        pool.append(
            Player(
                id=live.player_id,
                code=live.player_code,
                fixtures=fixtures,
                name=live.player,
                news=live.news,
                position=live.position,
                price=prices[live.player_id],
                selected=played[-1].selected,
                team=live.team,
                team_short=live.team_short,
                webname=live.webname,
                xP=None,
            )
        )
    return pool, Features(History(games))


def with_xp(
    players: Sequence[Player],
    features: Features,
    repo: Repository,
    regressor: Regressor,
    lookahead: int,
) -> list[Player]:
    """Copies of `players` (see load_players) with xP: predicted points over the next
    `lookahead` gameweeks still open (None without a model or a played game)."""
    if (model := repo.load_model()) is None:
        log.warning("%s", "No xP model; run `fpl update`.")
        return list(players)
    try:
        predict = regressor.predictor(model)
        expected = prediction.expected_points(features, players, predict, lookahead)
    except ValueError as e:  # also a model trained on another feature list
        log.warning("%s", e)
        return list(players)
    return [
        p if e is None else dataclasses.replace(p, xP=round(e[0], 1), estimated=e[1])
        for p, e in zip(players, expected, strict=False)
    ]


def train(
    repo: Repository, regressor: Regressor, gameweeks: int = 5
) -> prediction.BackEval:
    """Fits and stores the one xP model on every eligible played game, then checks
    the same recipe walk-forward over the last `gameweeks` finished gameweeks:
    refit on the games before each deadline, scored against the last-10 mean."""
    features = Features(History(repo.games()))
    x, y, t = prediction.training_set(features)
    repo.save_model(regressor.fit(x, y))

    def fit(before: float) -> prediction.Predict:
        keep = t < before
        return regressor.predictor(regressor.fit(x[keep], y[keep]))

    return prediction.backeval(features, fit, gameweeks)


def my_team(team: CurrentTeam, players: Sequence[Player]) -> list[Player]:
    """The team's players, priced at what selling each raises when that is known."""
    selling = {pick.player: pick.selling_price for pick in team.picks}
    missing = selling.keys() - {p.id for p in players}
    if missing:
        log.warning(
            "Picks not in the data, left out of your squad: %s.", sorted(missing)
        )
    return [
        p if (sell := selling[p.id]) is None else dataclasses.replace(p, price=sell)
        for p in players
        if p.id in selling
    ]


def _top_per_position(players: Sequence[Player], top: int | None) -> list[Player]:
    """Keeps the first `top` of each run of same-position players."""
    return [
        p
        for _, group in itertools.groupby(
            players, key=lambda x: position_order(x.position)
        )
        for p in list(group)[:top]
    ]


def show(players: Sequence[Player], top: int | None, *, no_news: bool) -> list[Player]:
    ranked = sorted(
        players,
        key=lambda x: (position_order(x.position), x.xP or 0),
        reverse=True,
    )
    return _top_per_position([p for p in ranked if not (no_news and p.news)], top)


def _open_gameweeks(players: Sequence[Player], lookahead: int) -> int:
    """The gameweeks xP covers: those of the upcoming fixtures that
    prediction.expected_points sums, its window of `lookahead` from the first."""
    gws = {g.gw for p in players for g in p.fixtures if g.upcoming}
    return sum(gw < min(gws) + lookahead for gw in gws)


def _candidate(p: Player, backtrace: int, gameweeks: int) -> bool:
    return (
        p.xP is not None
        and p.xP >= MIN_XP_PER_GW * gameweeks
        and p.mtm(backtrace) >= MIN_MTM
    )


def differentials(
    players: Sequence[Player],
    top: int | None,
    *,
    no_news: bool,
    backtrace: int,
    lookahead: int,
) -> list[Player]:
    """Players few managers own, ranked by xP per owner within each position."""
    gameweeks = _open_gameweeks(players, lookahead)
    pool = sorted(
        [
            p
            for p in players
            if not (no_news and p.news)
            and p.selected > MIN_SELECTED
            and _candidate(p, backtrace, gameweeks)
        ],
        key=lambda x: (
            -position_order(x.position),
            -(x.xP or 0) / x.selected,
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


def _named(
    players: Sequence[Player], names: Iterable[str], option: str, *, one: bool
) -> list[Player]:
    """The players `names` pick, each by webname and full name (`one`: exactly one
    player per name) or by webname and team (any number, at least one). Raises
    ValueError for a name that matches nothing or, with `one`, several players."""
    picked = list[Player]()
    for name in names:
        hits = [
            p for p in players if _matches([name], p.webname, p.name if one else p.team)
        ]
        if not hits:
            msg = f"--{option} {name!r} matches no player or team."
            raise ValueError(msg)
        if one and len(hits) > 1:
            who = "; ".join(f"{p.name}, {p.team}, {p.position}" for p in hits)
            msg = (
                f"--{option} {name!r} matches {len(hits)} players ({who}). "
                "Use the full name."
            )
            raise ValueError(msg)
        picked += hits
    return picked


def lineup_pool(
    players: Sequence[Player],
    include: list[str],
    exclude: list[str],
    backtrace: int,
    lookahead: int,
    candidates: dict[POSITIONS, int] = CANDIDATES,
) -> tuple[list[Player], list[Player]]:
    """The candidate pool, the best `candidates` per position by xP, and the
    players that every squad must include. `include` takes webnames or names, one
    player each; `exclude` takes webnames or teams. Raises ValueError for a name
    that matches no player or, in `include`, several."""
    included = list(dict.fromkeys(_named(players, include, "include", one=True)))
    _named(players, exclude, "exclude", one=False)
    gameweeks = _open_gameweeks(players, lookahead)
    eligible = sorted(
        (
            p
            for p in players
            if _candidate(p, backtrace, gameweeks)
            and not _matches(exclude, p.webname, p.team)
        ),
        key=lambda p: p.xP or 0,
        reverse=True,
    )
    pool = [
        p
        for position, k in candidates.items()
        for p in [p for p in eligible if p.position == position][:k]
    ]
    return list(set(pool + included)), included


def transfer_pool(
    players: Sequence[Player],
    add: list[str],
    exclude: list[str],
    backtrace: int,
    lookahead: int,
) -> list[Player]:
    """Transfer candidates plus the `add` players, who are webnames or names, one
    player each; `exclude` takes webnames or team names. Raises ValueError for a
    name that matches no player or, in `add`, several."""
    added = _named(players, add, "add", one=True)
    _named(players, exclude, "exclude", one=False)
    gameweeks = _open_gameweeks(players, lookahead)
    pool = [
        p
        for p in players
        if _candidate(p, backtrace, gameweeks)
        and not _matches(exclude, p.webname, p.team)
    ]
    return pool + added


def best_transfers(
    team: Sequence[Player],
    pool: Sequence[Player],
    add: list[str],
    max_transfers: int,
    bank: Price,
    free_transfers: int | None,
) -> list[Transfer]:
    """The 100 transfers with the highest xP gain after the hit, best last. Each
    costs at most the bank plus what the sold players raise. Unknown free
    transfers (None) rank by the raw gain. Raises ValueError for an `add` player
    already in the team."""
    pool = list(set(pool))
    added = _named(pool, add, "add", one=True)
    if owned := [p for p in added if p.id in {q.id for q in team}]:
        msg = f"--add: {owned[0].name} is already in your team."
        raise ValueError(msg)
    return heapq.nlargest(
        100,
        transfer(
            current=team,
            pool=pool,
            add=added,
            max_transfers=max_transfers,
            bank=bank,
        ),
        key=lambda x: x.bought.xP - x.sold.xP - transfer_hit(x, free_transfers),
    )[::-1]


def transfer_hit(trans: Transfer, free_transfers: int | None) -> int:
    """The points a transfer costs: HIT per sold player beyond the free ones."""
    if free_transfers is None:
        return 0
    return HIT * max(0, len(trans.sold.players) - free_transfers)
