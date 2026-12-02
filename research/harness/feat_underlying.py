"""R3 underlying-stat features, registered through Features.register. All as-of: only rows before the query time.

Names (hl = EWMA half-life in rows, e.g. 5 or 20):
  u90_<stat>_<hl>   shrunk per-90 rate = (S + c * prior) / (M + c), c = K / 90, where S is the decayed sum of the stat
                    and M the decayed sum of minutes/90, both over the player's rows where the stat is known. So a
                    season without the stat (xG family and starts before 2022-23, defensive_contribution before
                    2025-26) neither adds to the rate nor dilutes it. prior: the pooled per-90 rate of the query's
                    position over every row (all players) that kicked off before the query time.
  urow_starts_<hl>  the same with exposure 1 per row instead of minutes/90: the shrunk share of rows started.
  u90m_<stat>_<hl>  u90 rate x EWMA(minutes/90, hl): the expected stat per match, a scale a linear model can add up.
Zero-filled gameweeks: vaastav has 0 for every played row of the xG family and starts in 2022-23 GW1-15. A gameweek
where every row with minutes > 0 has 0 is treated as unknown (_series), the same rule as data.py's zero-fill fix
(Data.zero_filled); with that fix in place this is a no-op, kept as a guard.
NaN only when the position has no known value of the stat before the query time (prior undefined): every row before
2022-23 GW16 for the xG family and starts, before 2025-26 for defensive_contribution. The ridge fills NaN with the
training-window mean (evaluate._ridge_fit), but returns NaN when a column is NaN for the whole window (dev cutoffs
2022-23 GW6-16 for those stats): use the learner "ridge_safe" registered here, identical to "ridge" otherwise.
"""

from __future__ import annotations

import numpy as np

from data import POSITIONS
from evaluate import _ridge_fit, _ridge_predict, register_learner
from features import Features

# Prior strength k in minutes (k/90 rows for urow). Chosen on 2021-22 training rows only (underlying_check.py [k grid]):
# 180-270 is best for the dense threat and creativity, 450-1800 for the count stats. Stats with no 2021-22 data take
# the value of their nearest tuned analogue: xG, xA, xGC, starts and defensive_contribution are dense, so 270.
K_DENSE, K_COUNT = 270.0, 900.0
K = {"goals_scored": K_COUNT, "assists": K_COUNT, "influence": K_COUNT, "bps": K_COUNT, "bonus": K_COUNT,
     "saves": K_COUNT, "clean_sheets": K_COUNT, "goals_conceded": K_COUNT}  # every other stat: K_DENSE
PER90 = ["expected_goals", "expected_assists", "expected_goals_conceded", "goals_scored", "assists", "threat",
         "creativity", "influence", "bps", "bonus", "saves", "clean_sheets", "goals_conceded",
         "defensive_contribution"]
PER_ROW = ["starts"]
ZERO_FILL = {"expected_goals", "expected_assists", "expected_goals_conceded", "starts", "defensive_contribution"}
HALF_LIVES = (5, 20)


def names(stats=None, hls=HALF_LIVES, per_match=False) -> list[str]:
    stats = PER90 + PER_ROW if stats is None else stats
    pre = "u90m_" if per_match else "u90_"
    return [f"{'urow_' if s in PER_ROW else pre}{s}_{hl}" for s in stats for hl in hls
            if not (per_match and s in PER_ROW)]


def zero_filled(f, stat):
    """Rows in a (season, gw) where every row with minutes > 0 has stat 0: zero-filled by vaastav, so unknown.
    shortcut: reads the whole gameweek, so a training row mid-gameweek sees whether later rows of its gameweek are
    all 0; a real gameweek always has a nonzero value in its first match, so nothing leaks in practice."""
    d = f.d
    key = d.r["season"] * 100 + d.r["gw"]
    x = d.r[stat]
    known = (d.r["minutes"] > 0) & ~np.isnan(x)
    n = np.bincount(key[known], minlength=key.max() + 1)
    nz = np.bincount(key[known], weights=(x[known] != 0).astype(float), minlength=key.max() + 1)
    return ((n > 0) & (nz == 0))[key]


def _series(f, stat):
    """(stat, exposure) per row, both NaN where either is unknown."""
    key = ("u_series", stat)
    if key not in f._pcache:
        d = f.d
        x = d.r[stat]
        e = np.ones(len(x)) if stat in PER_ROW else d.r["minutes"] / 90
        known = ~np.isnan(x) & ~np.isnan(e)
        if stat in ZERO_FILL:
            known &= ~zero_filled(f, stat)
        f._pcache[key] = (np.where(known, x, np.nan), np.where(known, e, np.nan), known)
    return f._pcache[key]


def _sums(f, stat, hl):
    key = ("u_sums", stat, hl)
    if key not in f._pcache:
        d = f.d
        x, e, known = _series(f, stat)
        ekey = ("u_expo", stat in PER_ROW, hash(known.tobytes()), hl)  # stats with the same mask share M
        if ekey not in f._pcache:
            f._pcache[ekey] = f._after(e, d.start, d.end, f.poff, hl)[0]
        f._pcache[key] = (f._after(x, d.start, d.end, f.poff, hl)[0], f._pcache[ekey])
    return f._pcache[key]


def position_prior(f, stat, pos, t):
    """Pooled rate of position pos over all rows that kicked off before t (NaN if none is known)."""
    key = ("u_prior", stat)
    if key not in f._pcache:
        d = f.d
        x, e, known = _series(f, stat)
        tab = []
        for pi in range(len(POSITIONS)):
            j = np.flatnonzero(known & (d.r["pos"] == pi))
            j = j[np.argsort(d.r["kickoff"][j], kind="stable")]
            tab.append((d.r["kickoff"][j], np.r_[0.0, np.cumsum(x[j])], np.r_[0.0, np.cumsum(e[j])]))
        f._pcache[key] = tab
    out = np.full(len(t), np.nan)
    for pi, (ko, cs, ce) in enumerate(f._pcache[key]):
        m = pos == pi
        k = np.searchsorted(ko, t[m], side="left")  # strictly before t
        with np.errstate(invalid="ignore", divide="ignore"):
            out[m] = np.where(ce[k] > 0, cs[k] / ce[k], np.nan)
    return out


def shrunk_rate(f, stat, hl, q, k=None):
    """Rate per 90 (per row for PER_ROW) of each query, shrunk to the position prior with k minutes."""
    S, M = _sums(f, stat, float(hl))
    i = f.poff[q["p"]] + q["n"]
    c = (K.get(stat, K_DENSE) if k is None else k) / 90
    prior = position_prior(f, stat, q["pos"], q["t"])
    return (S[i] + c * prior) / (M[i] + c)


def _feature(f, name, q):
    pre, rest = name.split("_", 1)
    stat, hl = rest.rsplit("_", 1)
    if stat not in (PER_ROW if pre == "urow" else PER90):
        raise KeyError(name)
    rate = shrunk_rate(f, stat, float(hl), q)
    if pre == "u90m":
        rate = rate * f.player_ewma("minutes", float(hl), q["p"], q["n"]) / 90
    return rate


for _prefix in ("u90_", "u90m_", "urow_"):
    Features.register(_prefix, _feature)


def _ridge_safe_fit(X, y, spec):
    """evaluate's ridge, after a column that is NaN in every training row becomes 0: constant, so it gets weight 0."""
    return _ridge_fit(np.where(np.isnan(X).all(0), 0.0, X), y, spec)


register_learner("ridge_safe", _ridge_safe_fit, _ridge_predict)
