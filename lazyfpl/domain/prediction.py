"""xP from one ridge pooled over every player (research/harness, rung R4's winner).

Training rows, per-gameweek predictions and the walk-forward check. The learner sits
behind `Predict` (see application.ports.Regressor).
"""

from __future__ import annotations

import dataclasses
import datetime
import math
from typing import Callable, Sequence

import numpy as np

from lazyfpl.domain.features import Features, Query
from lazyfpl.domain.history import POSITION_NAMES, SEASONS, History
from lazyfpl.domain.models import Game, Player

# research/results/r4.json "winner". Add a feature by name; Features.matrix knows it.
FEATURES = (
    "pts_ew12",
    "min_ew1",
    "home",
    "team_gf_10",
    "team_ga_10",
    "opp_gf_10",
    "opp_ga_10",
    "pos_GKP",
    "pos_DEF",
    "pos_MID",
    "pos_FWD",
    "min_ew3",
    "mn_app5",
    "mn_start5",
    "mn_long5",
    "mn_since",
    "mn_seas",
    "mn_value",
    "mn_logsel",
    "mn_ppa12",
    "ts_xp",
)
BASELINE = ("pts_last10",)  # the yardstick: mean points of the last 10 rows
APPEAR_WINDOW = 5  # team matches before the query time
MIN_GROUP = 10  # players per gameweek and position for a Spearman

# Feature rows (one per player-fixture, NaN where unknown) to predicted points.
Predict = Callable[[np.ndarray], np.ndarray]


def active(d: History, p: np.ndarray, n: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Appeared (minutes > 0) in at least 1 of the team's last 5 matches before t,
    the team being that of the player's last row before t. n >= 1: rows before t."""
    last = d.start[p] + n - 1
    team = d.r["team"][last]
    ti = np.searchsorted(d.teams, team)
    nm = d.team_count_before(ti, t)
    first = d.mstart[ti] + np.maximum(nm - APPEAR_WINDOW, 0)
    lo = np.where(
        nm > 0, d.m["kickoff"][np.minimum(first, len(d.m["kickoff"]) - 1)], np.inf
    )
    ok = np.zeros(len(p), bool)
    for j in range(int(n.max(initial=0))):
        idx = np.maximum(last - j, 0)
        valid = (j < n) & (d.r["kickoff"][idx] >= lo)
        if not valid.any():
            break
        ok |= valid & (d.r["team"][idx] == team) & (d.r["minutes"][idx] > 0)
    return ok


def training_set(f: Features) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features, points and kickoff of every training row: each player-fixture, as of
    its own kickoff, of a player with an earlier row who is active (see active)."""
    d, r = f.d, f.d.r
    n = np.arange(len(r["code"])) - d.start[d.pidx]
    ok = n >= 1
    ok[ok] = active(d, d.pidx[ok], n[ok], r["kickoff"][ok])
    i = np.flatnonzero(ok)
    q = {k: r[k][i] for k in ("team", "opp", "home", "season", "pos")}
    q |= {"p": d.pidx[i], "n": n[i], "t": r["kickoff"][i]}
    return f.matrix(FEATURES, q), r["total_points"][i], r["kickoff"][i]


def expected_points(
    f: Features,
    players: Sequence[Player],
    predict: Predict,
    lookahead: int,
    now: datetime.datetime,
) -> list[tuple[float, bool] | None]:
    """Each player's (xP, estimated): predicted points summed over the next
    `lookahead` gameweeks whose deadline is after `now` (a double counts both
    fixtures, a blank 0), with features as of the window's first kickoff. None for a
    player with no played game. estimated: he is outside the model's population (no
    appearance in his team's last 5 matches, see active), so his xP is the
    team-then-share estimate max(ts_xp, 0) per fixture."""
    d = f.d

    def open_(g: Game) -> bool:
        # A locked gameweek is past its deadline even before any match is finished.
        return g.upcoming and (g.deadline is None or g.deadline > now)

    ahead = [g for p in players for g in p.fixtures if open_(g)]
    if not ahead:
        return [None] * len(players)
    t = min(g.kickoff for g in ahead).timestamp()
    first = min(g.gw for g in ahead)
    owner, rows, known = [], [], set()
    for i, player in enumerate(players):
        if player.code not in d.pidx_of:
            continue
        p = d.pidx_of[player.code]
        known.add(i)
        for g in player.fixtures:
            if open_(g) and first <= g.gw < first + lookahead:
                owner.append(i)
                rows.append(
                    (
                        p,
                        g.team_code,
                        g.opponent_code,
                        int(g.is_home),
                        SEASONS.index(g.session),
                        POSITION_NAMES.index(g.position),
                    )
                )
    xp, estimated = np.zeros(len(players)), np.zeros(len(players), bool)
    if rows:
        q = dict(zip(("p", "team", "opp", "home", "season", "pos"), np.array(rows).T))
        q["t"] = np.full(len(rows), t)
        q["n"] = d.count_before(q["p"], q["t"])
        ok = q["n"] >= 1
        ok[ok] = active(d, q["p"][ok], q["n"][ok], q["t"][ok])
        # The ridge never saw such rows and extrapolates them below 0.
        structural = np.maximum(f.matrix(("ts_xp",), q)[:, 0], 0.0)
        pred = np.where(ok, predict(f.matrix(FEATURES, q)), structural)
        xp = np.bincount(owner, pred, minlength=len(players))
        estimated[np.array(owner)[~ok]] = True
    return [
        (float(xp[i]), bool(estimated[i])) if i in known else None
        for i in range(len(players))
    ]


def finished_gameweeks(d: History, last: int) -> list[tuple[int, int, float]]:
    """The last `last` (season, gw, deadline) with played matches and none to play."""
    played = {(int(s), int(g)) for s, g in zip(d.m["season"], d.m["gw"])}
    done = sorted((d.deadline[k], k) for k in played - d.unfinished if k in d.deadline)
    return [(si, g, t) for t, (si, g) in done[-last:]]


def gameweek_rows(f: Features, si: int, g: int, t: float) -> tuple[Query, np.ndarray]:
    """The population of gameweek g at its deadline t, as one query per fixture
    (q["row"] -> player) and each player's points (0 if he has no row). Population:
    active players whose team plays in g; a blank is left out (evaluate.eval_rows)."""
    d = f.d
    allp = np.arange(len(d.codes))
    n = d.count_before(allp, np.full(len(allp), t))
    p, n = allp[n >= 1], n[n >= 1]
    act = active(d, p, n, np.full(len(p), t))
    p, n = p[act], n[act]
    last = d.start[p] + n - 1
    team = d.r["team"][last]
    same = d.r["season"][last] == si
    rows: dict[str, list] = {k: [] for k in ("row", "p", "n", "team", "opp", "home")}
    rows |= {"pos": []}
    y: list[float] = []
    for k in range(len(p)):
        fixtures = d.team_gw.get((si, g, int(team[k])))
        if not fixtures:
            continue  # a blank, or a team out of this season
        pk, code = int(p[k]), int(d.codes[p[k]])
        last_pos = int(d.r["pos"][last[k]])
        pos = last_pos if same[k] else d.pos_of.get((si, code), last_pos)
        for opp, home, _ in fixtures:
            for key, v in (
                ("row", len(y)),
                ("p", pk),
                ("n", int(n[k])),
                ("team", int(team[k])),
                ("opp", opp),
                ("home", home),
                ("pos", pos),
            ):
                rows[key].append(v)
        y.append(d.target.get((pk, si, g), 0.0))
    q = {k: np.array(v, dtype=int) for k, v in rows.items()}
    q |= {"t": np.full(len(q["p"]), t), "season": np.full(len(q["p"]), si)}
    return q, np.array(y)


def rank(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    _, inv = np.unique(x, return_inverse=True)
    return (np.bincount(inv, r) / np.bincount(inv))[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return math.nan
    return float(np.corrcoef(ra, rb)[0, 1])


@dataclasses.dataclass(frozen=True)
class Scores:
    mse: float
    spearman: float  # within position and gameweek, averaged
    slope: float  # calibration: actual on predicted points; 1 is calibrated
    mean: float  # mean predicted points


@dataclasses.dataclass(frozen=True)
class BackEval:
    gameweeks: list[tuple[str, int]]
    rows: int
    mean_actual: float
    model: Scores
    baseline: Scores  # mean points of the last 10 rows


def scores(pred: np.ndarray, y: np.ndarray, groups: np.ndarray) -> Scores:
    sp = [
        spearman(pred[j], y[j])
        for gid in np.unique(groups)
        if len(j := np.flatnonzero(groups == gid)) >= MIN_GROUP
    ]
    sp = [s for s in sp if not math.isnan(s)]
    var = pred.var(ddof=1) if len(pred) > 1 else 0.0
    return Scores(
        mse=float(((pred - y) ** 2).mean()),
        spearman=float(np.mean(sp)) if sp else math.nan,
        slope=float(np.cov(pred, y)[0, 1] / var) if var > 0 else math.nan,
        mean=float(pred.mean()),
    )


def backeval(f: Features, fit: Callable[[float], Predict], gameweeks: int) -> BackEval:
    """Walk-forward over the last `gameweeks` finished gameweeks: `fit(t)` trains
    on the rows before each deadline t, then predicts that gameweek's points.
    No rows, and NaN scores, without a finished gameweek to score."""
    pred, base, y, groups, scored = [], [], [], [], []
    for ci, (si, g, t) in enumerate(finished_gameweeks(f.d, gameweeks)):
        q, yg = gameweek_rows(f, si, g, t)
        if not len(yg):
            continue
        scored.append((SEASONS[si], g))
        predict = fit(t)
        pred.append(np.bincount(q["row"], predict(f.matrix(FEATURES, q)), len(yg)))
        base.append(np.bincount(q["row"], f.matrix(BASELINE, q)[:, 0], len(yg)))
        y.append(yg)
        pos = np.zeros(len(yg), int)
        pos[q["row"]] = q["pos"]
        groups.append(ci * len(POSITION_NAMES) + pos)
    if not y:
        nothing = Scores(math.nan, math.nan, math.nan, math.nan)
        return BackEval([], 0, math.nan, nothing, nothing)
    ya, ga = np.concatenate(y), np.concatenate(groups)
    return BackEval(
        gameweeks=scored,
        rows=len(ya),
        mean_actual=float(ya.mean()),
        model=scores(np.concatenate(pred), ya, ga),
        baseline=scores(np.concatenate(base), ya, ga),
    )
