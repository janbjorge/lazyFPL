"""As-of features (port of research/harness/features.py and minutes.py).

Every value uses only rows that kicked off before the query time, so training rows
and predictions share one code path. A query holds one entry per player-fixture:
p (player index), n (his rows before t), t (unix time), team, opp, home, season, pos.
"""

from __future__ import annotations

import functools

import numpy as np

from lazyfpl.domain.history import POSITION_NAMES, History, ewma_after
from lazyfpl.domain.team_share import TeamShare

Query = dict[str, np.ndarray]
SINCE_CAP = 10  # mn_since: rows since the last appearance, capped
RATING_PRIOR = 3.0  # team_rating: prior matches at the league mean goals


def window_mean(cum: np.ndarray, s: np.ndarray, n: np.ndarray, k: int) -> np.ndarray:
    """Mean of the last k (fewer if not available) of the n rows from row s, with
    cum = np.r_[0, cumsum(values)]."""
    kk = np.minimum(k, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (cum[s + n] - cum[s + n - kk]) / kk


class Features:
    def __init__(self, history: History) -> None:
        self.d = d = history
        self._pcache: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]] = {}
        self._tcache: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]] = {}
        self._cum: dict[str, np.ndarray] = {}
        self._mn: tuple[dict[str, np.ndarray], np.ndarray, np.ndarray] | None = None
        self.toff = d.mstart + np.arange(len(d.mstart))
        ko = d.m["kickoff"]
        o = np.argsort(ko, kind="stable")
        self._league_ko = ko[o]
        self._league_cum = np.r_[0, np.cumsum(np.nan_to_num(d.m["gf"][o]))]

    @functools.cached_property
    def team_share(self) -> TeamShare:
        return TeamShare(self.d)

    def player_sw(self, stat: str, hl: float) -> tuple[np.ndarray, np.ndarray]:
        """stat: a row column, or ppa: points on the rows he appeared in."""
        key = (stat, hl)
        if key not in self._pcache:
            d, r = self.d, self.d.r
            v = (
                np.where(r["minutes"] > 0, r["total_points"], np.nan)
                if stat == "ppa"
                else r[stat]
            )
            self._pcache[key] = ewma_after(v, d.start, d.end, d.poff, hl)
        return self._pcache[key]

    def team_sw(self, field: str, hl: float) -> tuple[np.ndarray, np.ndarray]:
        key = (field, hl)
        if key not in self._tcache:
            d = self.d
            self._tcache[key] = ewma_after(d.m[field], d.mstart, d.mend, self.toff, hl)
        return self._tcache[key]

    def player_ewma(
        self, stat: str, hl: float, p: np.ndarray, n: np.ndarray
    ) -> np.ndarray:
        S, W = self.player_sw(stat, hl)
        i = self.d.poff[p] + n
        with np.errstate(invalid="ignore", divide="ignore"):
            return S[i] / W[i]

    def last_mean(self, stat: str, k: int, p: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Mean of the last k rows before the query (fewer if not available)."""
        if stat not in self._cum:
            self._cum[stat] = np.r_[0.0, np.cumsum(np.nan_to_num(self.d.r[stat]))]
        return window_mean(self._cum[stat], self.d.start[p], n, k)

    def team_rating(
        self, field: str, hl: float, team: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
        """EWMA of a team-match field before t, shrunk to the league mean goals."""
        d = self.d
        ti = d.team_index(team)
        out = np.full(len(team), np.nan)
        ok = ti >= 0
        S, W = self.team_sw(field, hl)
        n = d.team_count_before(ti[ok], t[ok])
        i = self.toff[ti[ok]] + n
        k = np.searchsorted(self._league_ko, t[ok], side="left")
        with np.errstate(invalid="ignore", divide="ignore"):
            league = np.where(k > 0, self._league_cum[k] / np.maximum(k, 1), 1.4)
        out[ok] = (S[i] + RATING_PRIOR * league) / (W[i] + RATING_PRIOR)
        return out

    def _mn_rows(self) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Per-row minutes flags and their cumulative sums, cached."""
        if self._mn is None:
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
            self._mn = cum, last_app, skey
        return self._mn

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
            out = window_mean(cum[kind], s, n, int(arg))
        elif kind == "ppa":
            out = self.player_ewma("ppa", float(arg), p, n)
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
