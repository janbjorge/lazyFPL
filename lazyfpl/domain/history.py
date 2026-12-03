"""Played games as columns sorted for as-of lookups (port of research/harness/data.py).

r: one row per player-fixture, sorted by (player code, kickoff).
m: one row per team and finished match (two per fixture), sorted by (team code,
kickoff).
"""

from __future__ import annotations

import collections
import math
from typing import TYPE_CHECKING, get_args

import numpy as np

from lazyfpl.domain.models import POSITIONS, SESSIONS, Game

if TYPE_CHECKING:
    from collections.abc import Iterable

NO_DECAY_HL = 1e8  # a half-life this long is no decay
SEASONS = tuple(str(s) for s in get_args(SESSIONS))
POSITION_NAMES = tuple(str(p) for p in get_args(POSITIONS))
STATS = (
    "minutes",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "bonus",
    "saves",
    "starts",
    "expected_goals",
    "expected_assists",
    "defensive_contribution",
    "value",
    "selected",
)
BIG = 1e10  # composite sort key: group index * BIG + unix time


def _num(x: float | None) -> float:
    return math.nan if x is None else float(x)


def ewma_after(
    values: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    offs: np.ndarray,
    hl: float,
) -> tuple[np.ndarray, np.ndarray]:
    """S and W of a per-group EWMA after j rows (j = 0..n), NaN values skipped."""
    S, W = np.zeros(len(values) + len(starts)), np.zeros(len(values) + len(starts))
    dec = 0.5 ** (1 / hl) if hl < NO_DECAY_HL else 1.0
    if len(starts) == 1:  # one long group (the league): a scalar loop is faster
        a = w = 0.0
        for j, x in enumerate(values[starts[0] : ends[0]].tolist(), offs[0] + 1):
            a, w = (a * dec, w * dec) if math.isnan(x) else (a * dec + x, w * dec + 1)
            S[j], W[j] = a, w
        return S, W
    acc, wt = np.zeros(len(starts)), np.zeros(len(starts))
    for j in range(int((ends - starts).max(initial=0))):  # row j of every group
        g = np.flatnonzero(ends - starts > j)
        v = values[starts[g] + j]
        ok = ~np.isnan(v)
        acc[g] = acc[g] * dec + np.where(ok, v, 0.0)
        wt[g] = wt[g] * dec + ok
        S[offs[g] + j + 1], W[offs[g] + j + 1] = acc[g], wt[g]
    return S, W


class History:
    def __init__(self, games: Iterable[Game]) -> None:
        cols: dict[str, list[float]] = collections.defaultdict(list)
        # (season, fixture) -> gw, kickoff, home team, away team, home goals, away goals
        fixtures: dict[tuple[int, int], tuple[int, float, int, int, int, int]] = {}
        self.deadline: dict[tuple[int, int], float] = {}  # first kickoff of a gameweek
        self.unfinished: set[tuple[int, int]] = set()  # (season, gw) still to play
        self.pos_of: dict[tuple[int, int], int] = {}  # (season, code) -> position
        for g in games:
            si, ko = SEASONS.index(g.session), g.kickoff.timestamp()
            pos = POSITION_NAMES.index(g.position)
            self.deadline[si, g.gw] = min(self.deadline.get((si, g.gw), ko), ko)
            self.pos_of.setdefault((si, g.player_code), pos)
            if g.upcoming:
                self.unfinished.add((si, g.gw))
                continue
            if g.fixture is None:
                continue  # cannot be joined to its team's match
            if g.team_h_score is not None and g.team_a_score is not None:
                home, away = (
                    (g.team_code, g.opponent_code)
                    if g.is_home
                    else (g.opponent_code, g.team_code)
                )
                fixtures.setdefault(
                    (si, g.fixture),
                    (g.gw, ko, home, away, g.team_h_score, g.team_a_score),
                )
            for k, v in (
                ("season", si),
                ("gw", g.gw),
                ("kickoff", ko),
                ("fixture", g.fixture),
                ("code", g.player_code),
                ("pos", pos),
                ("team", g.team_code),
                ("opp", g.opponent_code),
                ("home", int(g.is_home)),
                ("total_points", _num(g.points)),
            ):
                cols[k].append(v)
            for stat in STATS:
                cols[stat].append(_num(getattr(g, stat)))
        mcols: dict[str, list[float]] = collections.defaultdict(list)
        for (si, fid), (gw, ko, th, ta, hs, as_) in fixtures.items():
            for team, opp, home, gf, ga in ((th, ta, 1, hs, as_), (ta, th, 0, as_, hs)):
                for k, v in (
                    ("season", si),
                    ("gw", gw),
                    ("kickoff", ko),
                    ("fixture", fid),
                    ("team", team),
                    ("opp", opp),
                    ("home", home),
                    ("gf", gf),
                    ("ga", ga),
                ):
                    mcols[k].append(v)
        keys: tuple[str, ...] = ("season", "gw", "kickoff", "fixture", "code", "pos")
        keys = (*keys, "team", "opp")
        keys = (*keys, "home", "total_points", *STATS)
        order = np.lexsort((np.array(cols["kickoff"]), np.array(cols["code"])))
        self.r = {k: np.array(cols[k], dtype=float)[order] for k in keys}
        self.codes, self.start = np.unique(self.r["code"], return_index=True)
        self.end = np.r_[self.start[1:], len(self.r["code"])]
        self.pidx = np.repeat(np.arange(len(self.codes)), self.end - self.start)
        self.pidx_of = {int(c): i for i, c in enumerate(self.codes)}  # played only
        self.pkey = self.pidx * BIG + self.r["kickoff"]
        self.poff = self.start + np.arange(len(self.start))  # p's "after j rows" offset
        morder = np.lexsort((np.array(mcols["kickoff"]), np.array(mcols["team"])))
        mkeys = ("season", "gw", "kickoff", "fixture", "team", "opp", "home", "gf")
        self.m = {k: np.array(mcols[k], dtype=float)[morder] for k in (*mkeys, "ga")}
        self.teams, self.mstart = np.unique(self.m["team"], return_index=True)
        self.mend = np.r_[self.mstart[1:], len(self.m["team"])]
        self.midx = np.repeat(np.arange(len(self.teams)), self.mend - self.mstart)
        self.mkey = self.midx * BIG + self.m["kickoff"]
        self.rmatch = self.match_index(self.r["team"], self.r["kickoff"])
        # a team's xG: the sum over its players' rows; NaN where none has it
        ok = (self.rmatch >= 0) & ~np.isnan(self.r["expected_goals"])
        xgf = np.bincount(self.rmatch[ok], self.r["expected_goals"][ok], len(self.mkey))
        has = np.bincount(self.rmatch[ok], minlength=len(self.mkey)) > 0
        self.m["xgf"] = np.where(has, xgf, np.nan)
        self.m["xga"] = self.m["xgf"][
            self.match_index(self.m["opp"], self.m["kickoff"])
        ]

    def team_index(self, codes: np.ndarray) -> np.ndarray:
        """Index of each team code in teams; -1: no finished match."""
        i = np.searchsorted(self.teams, codes)
        return np.where(np.isin(codes, self.teams), i, -1)

    def match_index(self, team: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Index in m of the team's match that kicked off at t; -1: none."""
        key = self.team_index(team) * BIG + t
        return np.where(np.isin(key, self.mkey), np.searchsorted(self.mkey, key), -1)

    def count_before(self, p: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Rows of player index p with kickoff < t."""
        return np.searchsorted(self.pkey, p * BIG + t, side="left") - self.start[p]

    def team_count_before(self, ti: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.mkey, ti * BIG + t, side="left") - self.mstart[ti]
