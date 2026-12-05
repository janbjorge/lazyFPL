"""Use cases. They reach storage, the FPL API and the ML backend only via ports."""

from __future__ import annotations

import dataclasses
import itertools
import logging
from collections import Counter
from typing import TYPE_CHECKING

from lazyfpl.domain import planner, prediction, shadow as paper
from lazyfpl.domain.features import Features
from lazyfpl.domain.history import History
from lazyfpl.domain.ids import PlayerId, Price
from lazyfpl.domain.models import CURRENT_SESSION, CurrentTeam, Player, position_order

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Mapping, Sequence

    from lazyfpl.application.ports import Regressor, Repository
    from lazyfpl.domain.models import Game
    from lazyfpl.domain.shadow import Decision

log = logging.getLogger(__name__)

# Candidate filters of the differentials.
MIN_MTM = 60.0  # mean minutes over the last `backtrace` games
MIN_XP_PER_GW = 2.0  # times the gameweeks xP covers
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
                chance=live.chance,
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
    `lookahead` gameweeks still open (None without a model or a played game), and
    xP_gw: those points per gameweek. Both are after the availability rule
    (prediction.available): a player FPL flags loses part of his points."""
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
        p
        if e is None
        else dataclasses.replace(
            p,
            xP=round(sum(xp := prediction.available(e[0], p.chance)), 1),
            xP_gw=xp,
            estimated=e[1],
        )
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
    prediction.expected_points predicts, its window of `lookahead` from the first."""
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


def plan(
    players: Sequence[Player],
    team: CurrentTeam,
    *,
    include: Sequence[str],
    exclude: Sequence[str],
    chips: Sequence[planner.Chip] = (),
) -> planner.Plan:
    """The planner's plan for `team`. A team without picks, whose free transfers
    are None, is a new squad: its bank is the budget.

    The problem holds every player with xP (see with_xp), with his xP_gw, his
    price to buy and, for a pick of the team, the pick's selling price. A pick
    without xP stays in it, with 0 in every gameweek. The bank and the free
    transfers are the team's. A player that `exclude` matches (webnames or team
    names) is left out unless he is a pick: he is never bought. The first
    gameweek's squad holds the players that `include` matches (webnames or names,
    one player each). The chips in hand are `chips`.

    Raises ValueError for a name that matches no player or, in `include`, several
    (see _named, options "include" and "exclude"); for picks that are not in
    `players`, naming their ids; and when no player has xP, saying to run
    `fpl update`.
    planner.plan() raises RuntimeError when no squad fits.
    """
    included = {p.id for p in _named(players, include, "include", one=True)}
    _named(players, exclude, "exclude", one=False)
    selling = {pick.player: pick.selling_price for pick in team.picks}
    # shortcut: a pick missing from the data stops the plan; upgrade when
    # load_players keeps players without a played game
    if missing := selling.keys() - {p.id for p in players}:
        msg = f"Picks not in the data: {sorted(missing)}."
        raise ValueError(msg)
    rated = [p for p in players if p.xP is not None]
    if not rated:
        msg = "No player has xP; run `fpl update`."
        raise ValueError(msg)
    zero = (0.0,) * len(rated[0].xP_gw)
    keep = selling.keys() | included
    return planner.plan(
        planner.Problem(
            players=tuple(
                planner.Candidate(
                    id=p.id,
                    position=p.position,
                    team=p.team,
                    xp=zero if p.xP is None else p.xP_gw,
                    buy=Price(p.price),
                    sell=selling.get(p.id),
                )
                for p in players
                if p.id in keep
                or (p.xP is not None and not _matches(exclude, p.webname, p.team))
            ),
            bank=team.bank,
            free=team.free_transfers,
            include=tuple(included),
            chips=tuple(chips),
        )
    )


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Scored:
    """A finished gameweek of the forward log."""

    gameweek: int
    points: int  # shadow.score() of its decision
    expected: float  # Decision.expected
    average: int  # the average manager's score
    line: int | None  # what the top-1% line gained over the gameweek; None: not known


def shadow(
    players: Sequence[Player],
    decisions: Sequence[Decision],
    *,
    now: dt.datetime,
    line: int | None,
    chips: Sequence[tuple[planner.Kind, int, int]],
) -> tuple[Decision, planner.Plan]:
    """The shadow team's decision for the next open gameweek, and the plan whose
    first week it plays. `players` have xP (see with_xp).

    The gameweek is the earliest of the players' upcoming fixtures, with the
    session and deadline of that fixture. The team is shadow.team() of the last
    decision in `decisions` of that session with an earlier gameweek, at the players'
    prices: so a decision already logged for this gameweek is made again. The plan
    is plan() for that team, with no include or exclude. Its chips are
    shadow.chips() of `chips` (the season's: kind, first and last gameweek), the
    decisions of that session with an earlier gameweek, the gameweek, and the
    gameweeks of the players' xP_gw; a new squad, without such a decision, gets
    none. The decision is shadow.decide() with written = `now`, the given `line`,
    and each player's xP of the first gameweek as xp.

    Raises ValueError that says the deadline has passed when it is not after
    `now`, and whatever plan() and shadow.team() raise.
    """
    first = min(
        (g for p in players for g in p.fixtures if g.upcoming), key=lambda g: g.kickoff
    )
    if first.deadline is not None and first.deadline <= now:
        msg = f"The deadline of gameweek {first.gw} has passed ({first.deadline})."
        raise ValueError(msg)
    before = [
        d for d in decisions if d.session == first.session and d.gameweek < first.gw
    ]
    last = before[-1] if before else None
    weeks = max(len(p.xP_gw) for p in players)  # a player without xP has none
    hand = (
        ()
        if last is None
        else paper.chips(chips, before, gameweek=first.gw, weeks=weeks)
    )
    prices = {p.id: Price(p.price) for p in players}
    found = plan(players, paper.team(last, prices), include=(), exclude=(), chips=hand)
    decision = paper.decide(
        last,
        found.weeks[0],
        session=first.session,
        gameweek=first.gw,
        deadline=first.deadline,
        written=now,
        prices=prices,
        xp={p.id: p.xP_gw[0] if p.xP_gw else 0.0 for p in players},
        line=line,
    )
    return decision, found


def scores(
    decisions: Sequence[Decision], games: Sequence[Game], averages: Mapping[int, int]
) -> list[Scored]:
    """The finished gameweeks among the decisions of CURRENT_SESSION, in their order:
    those with an entry in `averages` (gameweek -> the average manager's score).

    points: shadow.score() of the decision, with each player's points and minutes
    summed over his played games of that session and gameweek in `games` (a
    double has two), and his position from his games of the session. line: the
    line of the session's decision for the next gameweek minus this decision's
    line; None when either is missing.
    """
    ours = [d for d in decisions if d.session == CURRENT_SESSION]
    lines = {d.gameweek: d.line for d in ours}
    session = [g for g in games if g.session == CURRENT_SESSION]
    # every game of the session: a starter without a game that gameweek needs one too
    position = {g.player_id: g.position for g in session}
    rows = list[Scored]()
    for d in (d for d in ours if d.gameweek in averages):
        played = [g for g in session if g.gw == d.gameweek and not g.upcoming]
        points = Counter[PlayerId]()
        minutes = Counter[PlayerId]()
        for g in played:
            points[g.player_id] += g.points or 0
            minutes[g.player_id] += g.minutes or 0
        after = lines.get(d.gameweek + 1)
        rows.append(
            Scored(
                gameweek=d.gameweek,
                points=paper.score(
                    d, points=points, minutes=minutes, position=position
                ),
                expected=d.expected,
                average=averages[d.gameweek],
                line=None if d.line is None or after is None else after - d.line,
            )
        )
    return rows
