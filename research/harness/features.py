"""As-of features: every value uses only rows that kicked off before the query time.

A query is (player index p, rows before n, time t, fixture team/opp/home, season, position).
Training rows and predictions use the same code, so there is no train/serve skew.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from data import POSITIONS, Data


class Features:
    # Later rungs add features without editing this file: Features.register(prefix, fn), where
    # fn(features, name, query) returns one column. The longest matching prefix wins, before the built-ins.
    extra: dict[str, Callable] = {}

    @classmethod
    def register(cls, prefix: str, fn: Callable) -> Callable:
        cls.extra[prefix] = fn
        return fn

    def __init__(self, data: Data) -> None:
        self.d = data
        self._pcache: dict = {}
        self._tcache: dict = {}
        self.poff = data.start + np.arange(len(data.start))  # offset of player p's "after j rows" array
        self.toff = data.mstart + np.arange(len(data.mstart))
        ko = data.m["kickoff"]
        o = np.argsort(ko, kind="stable")
        self._league_ko = ko[o]
        self._league_cum = np.r_[0, np.cumsum(np.nan_to_num(data.m["gf"][o]))]

    def _after(self, values, starts, ends, offs, hl):
        """S and W of a per-group EWMA after j rows (j = 0..n), NaN values skipped."""
        n = len(values) + len(starts)
        S, W = np.zeros(n), np.zeros(n)
        dec = 0.5 ** (1 / hl) if hl < 1e8 else 1.0
        for g in range(len(starts)):
            s, e, off = starts[g], ends[g], offs[g]
            acc = w = 0.0
            for j in range(e - s):
                x = values[s + j]
                acc *= dec
                w *= dec
                if not math.isnan(x):
                    acc += x
                    w += 1.0
                S[off + j + 1], W[off + j + 1] = acc, w
        return S, W

    def player_sw(self, stat: str, hl: float):
        key = (stat, hl)
        if key not in self._pcache:
            d = self.d
            self._pcache[key] = self._after(d.r[stat], d.start, d.end, self.poff, hl)
        return self._pcache[key]

    def team_sw(self, field: str, hl: float):
        key = (field, hl)
        if key not in self._tcache:
            d = self.d
            self._tcache[key] = self._after(d.m[field], d.mstart, d.mend, self.toff, hl)
        return self._tcache[key]

    def player_ewma(self, stat, hl, p, n):
        S, W = self.player_sw(stat, hl)
        i = self.poff[p] + n
        with np.errstate(invalid="ignore", divide="ignore"):
            return S[i] / W[i]

    def last_mean(self, stat, k, p, n):
        """Mean of the last k rows before the query (fewer if not available)."""
        key = ("cum", stat)
        if key not in self._pcache:
            d = self.d
            c = np.zeros(len(d.r[stat]) + len(d.start))
            for g in range(len(d.start)):
                s, e, off = d.start[g], d.end[g], self.poff[g]
                c[off + 1: off + 1 + e - s] = np.cumsum(np.nan_to_num(d.r[stat][s:e]))
            self._pcache[key] = c
        c = self._pcache[key]
        i = self.poff[p] + n
        kk = np.minimum(k, n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (c[i] - c[i - kk]) / kk

    def team_rating(self, field, hl, team, t, prior_weight=3.0):
        """EWMA of a team-match field before t, shrunk to the league mean goals before t."""
        d = self.d
        ti = np.array([d.tidx_of.get(int(x), -1) for x in team])
        out = np.full(len(team), np.nan)
        ok = ti >= 0
        S, W = self.team_sw(field, hl)
        n = d.team_count_before(ti[ok], t[ok])
        i = self.toff[ti[ok]] + n
        k = np.searchsorted(self._league_ko, t[ok], side="left")
        with np.errstate(invalid="ignore", divide="ignore"):
            league = np.where(k > 0, self._league_cum[k] / np.maximum(k, 1), 1.4)
        out[ok] = (S[i] + prior_weight * league) / (W[i] + prior_weight)
        out[~ok] = np.nan
        return out

    def matrix(self, names: list[str], q: dict) -> np.ndarray:
        cols = []
        p, n, t = q["p"], q["n"], q["t"]
        for name in names:
            hook = max((k for k in self.extra if name.startswith(k)), key=len, default=None)
            if hook is not None:
                cols.append(np.asarray(self.extra[hook](self, name, q), dtype=float))
            elif name.startswith("pts_ew"):
                cols.append(self.player_ewma("total_points", float(name[6:]), p, n))
            elif name.startswith("min_ew"):
                cols.append(self.player_ewma("minutes", float(name[6:]), p, n) / 90)
            elif name.startswith("pts_last"):
                cols.append(self.last_mean("total_points", int(name[8:]), p, n))
            elif name == "home":
                cols.append(q["home"].astype(float))
            elif name in ("str_team", "str_opp", "str_diff"):
                st = np.array([self.d.strength.get((int(s), int(x)), np.nan) for s, x in zip(q["season"], q["team"])])
                so = np.array([self.d.strength.get((int(s), int(x)), np.nan) for s, x in zip(q["season"], q["opp"])])
                cols.append({"str_team": st, "str_opp": so, "str_diff": st - so}[name])
            elif name.startswith("pos_"):
                cols.append((q["pos"] == POSITIONS.index(name[4:])).astype(float))
            elif name == "leak_target":  # harness self-check only: the answer itself
                cols.append(q["leak"])
            elif name.startswith(("team_", "opp_")):  # e.g. team_gf_10, opp_xga_10
                side, field, hl = name.split("_")
                cols.append(self.team_rating(field, float(hl), q["team"] if side == "team" else q["opp"], t))
            else:
                raise KeyError(name)
        return np.column_stack(cols)
