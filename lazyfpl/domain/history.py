"""Played games as columns sorted for as-of lookups (port of research/harness/data.py).

r: one row per player-fixture, sorted by (player code, kickoff).
m: one row per team and finished match (two per fixture), sorted by (team code,
kickoff).
"""

from __future__ import annotations

import collections
import math
from typing import Iterable, get_args

import numpy as np

from lazyfpl.domain.models import POSITIONS, SESSIONS, Game

SEASONS: tuple[str, ...] = get_args(SESSIONS)
POSITION_NAMES: tuple[str, ...] = get_args(POSITIONS)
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
            self.deadline[si, g.gw] = min(self.deadline.get((si, g.gw), ko), ko)
            self.pos_of.setdefault(
                (si, g.player_code), POSITION_NAMES.index(g.position)
            )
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
                ("pos", POSITION_NAMES.index(g.position)),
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
        xg_for: dict[tuple[float, float, float], float] = collections.defaultdict(float)
        for s, f, t, xg in zip(
            cols["season"], cols["fixture"], cols["team"], cols["expected_goals"]
        ):
            if not math.isnan(xg):
                xg_for[s, f, t] += xg
        mcols["xgf"] = [
            xg_for.get((s, f, t), math.nan)
            for s, f, t in zip(mcols["season"], mcols["fixture"], mcols["team"])
        ]
        mcols["xga"] = [
            xg_for.get((s, f, o), math.nan)
            for s, f, o in zip(mcols["season"], mcols["fixture"], mcols["opp"])
        ]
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
        mkeys = (
            "season",
            "gw",
            "kickoff",
            "fixture",
            "team",
            "opp",
            "home",
            "gf",
            "ga",
        )
        morder = np.lexsort((np.array(mcols["kickoff"]), np.array(mcols["team"])))
        self.m = {
            k: np.array(mcols[k], dtype=float)[morder] for k in (*mkeys, "xgf", "xga")
        }
        self.teams, self.mstart = np.unique(self.m["team"], return_index=True)
        self.mend = np.r_[self.mstart[1:], len(self.m["team"])]
        self.tidx_of = {int(t): i for i, t in enumerate(self.teams)}
        self.midx = np.repeat(np.arange(len(self.teams)), self.mend - self.mstart)
        self.mkey = self.midx * BIG + self.m["kickoff"]
        # (season, gw, team) -> its finished matches (opp, home, fixture); none: a blank
        self.team_gw: dict[tuple[int, int, int], list[tuple[int, int, int]]] = (
            collections.defaultdict(list)
        )
        for s, g, t, o, h, f in zip(
            *(self.m[k].astype(int).tolist() for k in mkeys[:2]),
            *(
                self.m[k].astype(int).tolist()
                for k in ("team", "opp", "home", "fixture")
            ),
        ):
            self.team_gw[s, g, t].append((o, h, f))
        # (player index, season, gw) -> points, summed over the gameweek's fixtures
        self.target: dict[tuple[int, int, int], float] = collections.defaultdict(float)
        for p, s, g, pts in zip(
            self.pidx.tolist(),
            self.r["season"].astype(int).tolist(),
            self.r["gw"].astype(int).tolist(),
            self.r["total_points"].tolist(),
        ):
            self.target[p, s, g] += pts

    def count_before(self, p: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Rows of player index p with kickoff < t."""
        return np.searchsorted(self.pkey, p * BIG + t, side="left") - self.start[p]

    def team_count_before(self, ti: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.mkey, ti * BIG + t, side="left") - self.mstart[ti]
