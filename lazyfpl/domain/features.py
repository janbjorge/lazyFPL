"""As-of features (port of research/harness/features.py and minutes.py).

Every value uses only rows that kicked off before the query time, so training rows
and predictions share one code path. A query holds one entry per player-fixture:
p (player index), n (his rows before t), t (unix time), team, opp, home, season, pos.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

from lazyfpl.domain.history import POSITION_NAMES, History
from lazyfpl.domain.team_share import TeamShare

Query = dict[str, np.ndarray]
SINCE_CAP = 10  # mn_since: rows since the last appearance, capped


class Features:
    def __init__(self, history: History) -> None:
        self.d = d = history
        self._pcache: dict[tuple, Any] = {}
        self._tcache: dict[tuple, Any] = {}
        self.poff = d.start + np.arange(
            len(d.start)
        )  # player p's "after j rows" offset
        self.toff = d.mstart + np.arange(len(d.mstart))
        ko = d.m["kickoff"]
        o = np.argsort(ko, kind="stable")
        self._league_ko = ko[o]
        self._league_cum = np.r_[0, np.cumsum(np.nan_to_num(d.m["gf"][o]))]

    @functools.cached_property
    def team_share(self) -> TeamShare:
        return TeamShare(self)

    @staticmethod
    def _after(
        values: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        offs: np.ndarray,
        hl: float,
    ) -> tuple[np.ndarray, np.ndarray]:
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

    def player_sw(self, stat: str, hl: float) -> tuple[np.ndarray, np.ndarray]:
        key = (stat, hl)
        if key not in self._pcache:
            d = self.d
            self._pcache[key] = self._after(d.r[stat], d.start, d.end, self.poff, hl)
        return self._pcache[key]

    def team_sw(self, field: str, hl: float) -> tuple[np.ndarray, np.ndarray]:
        key = (field, hl)
        if key not in self._tcache:
            d = self.d
            self._tcache[key] = self._after(d.m[field], d.mstart, d.mend, self.toff, hl)
        return self._tcache[key]

    def player_ewma(
        self, stat: str, hl: float, p: np.ndarray, n: np.ndarray
    ) -> np.ndarray:
        S, W = self.player_sw(stat, hl)
        i = self.poff[p] + n
        with np.errstate(invalid="ignore", divide="ignore"):
            return S[i] / W[i]

    def last_mean(self, stat: str, k: int, p: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Mean of the last k rows before the query (fewer if not available)."""
        key = ("cum", stat)
        if key not in self._pcache:
            d = self.d
            c = np.zeros(len(d.r[stat]) + len(d.start))
            for g in range(len(d.start)):
                s, e, off = d.start[g], d.end[g], self.poff[g]
                c[off + 1 : off + 1 + e - s] = np.cumsum(np.nan_to_num(d.r[stat][s:e]))
            self._pcache[key] = c
        c = self._pcache[key]
        i = self.poff[p] + n
        kk = np.minimum(k, n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (c[i] - c[i - kk]) / kk

    def team_rating(
        self,
        field: str,
        hl: float,
        team: np.ndarray,
        t: np.ndarray,
        prior_weight: float = 3.0,
    ) -> np.ndarray:
        """EWMA of a team-match field before t, shrunk to the league mean goals."""
        d = self.d
        ti = np.array([d.tidx_of.get(int(x), -1) for x in team], dtype=int)
        out = np.full(len(team), np.nan)
        ok = ti >= 0
        S, W = self.team_sw(field, hl)
        n = d.team_count_before(ti[ok], t[ok])
        i = self.toff[ti[ok]] + n
        k = np.searchsorted(self._league_ko, t[ok], side="left")
        with np.errstate(invalid="ignore", divide="ignore"):
            league = np.where(k > 0, self._league_cum[k] / np.maximum(k, 1), 1.4)
        out[ok] = (S[i] + prior_weight * league) / (W[i] + prior_weight)
        return out

    def _mn_rows(self) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Per-row minutes flags and their cumulative sums, cached."""
        if ("mn", "rows") not in self._pcache:
            r = self.d.r
            m = r["minutes"]
            flags = {
                "app": m > 0,
                "long": m >= 60,
                # starts exists from 2022-23; before it, 60+ minutes stands in
                "start": np.where(np.isnan(r["starts"]), m >= 60, r["starts"] > 0),
            }
            cum = {k: np.r_[0.0, np.cumsum(v)] for k, v in flags.items()}
            last_app = np.maximum.accumulate(
                np.where(flags["app"], np.arange(len(m)), -1)
            )
            skey = self.d.pidx * 16 + r["season"]  # sorted, as rows are
            self._pcache[("mn", "rows")] = cum, last_app, skey
        return self._pcache[("mn", "rows")]

    def minutes(self, name: str, q: Query) -> np.ndarray:
        """mn_app<k>, mn_start<k>, mn_long<k>: share of the last k rows that appeared,
        started, played 60+; mn_since: rows since the last appearance; mn_seas:
        appearances this season; mn_value: last price; mn_logsel: log(1 + selected)
        of the last row; mn_ppa<hl>: EWMA points per appearance. NaN with no rows."""
        d = self.d
        p, n = q["p"], q["n"]
        s = d.start[p]
        ok = n >= 1
        i = np.where(ok, s + n - 1, 0)  # the last row before the query
        cum, last_app, skey = self._mn_rows()
        kind = name[3:].rstrip("0123456789")
        arg = name[3 + len(kind) :]
        if kind in ("app", "start", "long"):
            k = np.minimum(int(arg), n)
            with np.errstate(invalid="ignore", divide="ignore"):
                out = (cum[kind][s + n] - cum[kind][s + n - k]) / k
        elif kind == "ppa":
            key = ("mn", "ppa", float(arg))
            if key not in self._pcache:
                pts = np.where(d.r["minutes"] > 0, d.r["total_points"], np.nan)
                self._pcache[key] = self._after(
                    pts, d.start, d.end, self.poff, float(arg)
                )
            S, W = self._pcache[key]
            with np.errstate(invalid="ignore", divide="ignore"):
                out = S[self.poff[p] + n] / W[self.poff[p] + n]
        elif name == "mn_since":
            la = last_app[i]
            out = np.minimum(np.where(la >= s, i - la, n), SINCE_CAP).astype(float)
        elif name == "mn_seas":
            first = np.searchsorted(skey, p * 16 + q["season"], side="left")
            out = cum["app"][s + n] - cum["app"][np.minimum(first, s + n)]
        elif name == "mn_value":
            out = d.r["value"][i] / 10
        elif name == "mn_logsel":
            out = np.log1p(d.r["selected"][i])
        else:
            raise KeyError(name)
        return np.where(ok, out, np.nan)

    def matrix(self, names: tuple[str, ...], q: Query) -> np.ndarray:
        """One column per feature name, one row per query."""
        p, n, t = q["p"], q["n"], q["t"]
        ts: dict[str, np.ndarray] = {}
        if any(name.startswith("ts_") for name in names):
            ts = self.team_share.compute(q)
        cols = []
        for name in names:
            if name.startswith("ts_"):
                cols.append(ts[name])
            elif name.startswith("mn_"):
                cols.append(self.minutes(name, q))
            elif name.startswith("pts_ew"):
                cols.append(self.player_ewma("total_points", float(name[6:]), p, n))
            elif name.startswith("min_ew"):
                cols.append(self.player_ewma("minutes", float(name[6:]), p, n) / 90)
            elif name.startswith("pts_last"):
                cols.append(self.last_mean("total_points", int(name[8:]), p, n))
            elif name == "home":
                cols.append(q["home"].astype(float))
            elif name.startswith("pos_"):
                cols.append((q["pos"] == POSITION_NAMES.index(name[4:])).astype(float))
            elif name.startswith(("team_", "opp_")):  # e.g. team_gf_10
                side, field, hl = name.split("_")
                team = q["team"] if side == "team" else q["opp"]
                cols.append(self.team_rating(field, float(hl), team, t))
            else:
                raise KeyError(name)
        return np.column_stack(cols)
