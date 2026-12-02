"""R4 team-then-share features: team Poisson rates, player shares of team goals, FPL scoring table.

Built for rung R4 (PROTOCOL.md section 6; template AIrsenal, PRIOR-ART.md sections 2 and 8). Importing this module
registers the features below with Features.register; it edits no harness file. Every value is as-of the query
time t: it uses only rows and team matches that kicked off before t. team_share_check.py runs check_asof on all of them.

Features, one column per fixture query (the harness sums a double's fixtures):
  ts_xp                   expected FPL points: the sum of the point components below
  ts_app                  appearance: 1 (1-59 minutes) or 2 (60+)
  ts_goal, ts_assist      goals x the season's points by position; assists x 3. ts_att is their sum
  ts_cs                   clean sheet: needs 60+ minutes and no goal conceded while on the pitch
  ts_gc                   goals conceded: -1 per 2 while on the pitch, GKP and DEF
  ts_saves                1 per 3 saves, GKP
  ts_bonus                empirical-Bayes bonus per appearance bucket (60+, 1-59)
  ts_dc                   defensive contribution, 2025-26 on: 2 x P(DEF reaches 10, MID/FWD reach 12), EB per bucket
  ts_misc                 empirical-Bayes residual per bucket: total_points minus all the above as scored, i.e.
                          cards, own goals, penalty saves and misses
  ts_lam_for, ts_lam_against   the team's Poisson means for goals for and against in this fixture
  ts_papp, ts_p60         P(appear), P(60+ minutes)

Team model. Per team match, x = W_XG * xG + (1 - W_XG) * goals where xG exists, else goals (2022-23 GW1-15
zero-fill xG; data.py blanks it to NaN). Ratings are EWMAs over the team's own matches (half-life HL_TEAM
matches), shrunk with K_TEAM prior matches to the league mean x; a team that did not play the previous season
(promoted) restarts its history and gets the weak prior WEAK (attack, defence). attack = rating_for / league,
defence = rating_against / league, lambda_for = venue mean goals x attack(team) x defence(opp), with the league's
home and away means as-of t (EWMA, half-life HL_LEAGUE team matches). Goals are independent Poisson.
Player model. theta_goal, theta_assist = share of the team's goals while he is on the pitch (team goals x
minutes/90), from EWMA counts (half-life HL_SHARE rows; xG/xA blended in where it exists), gamma-Poisson shrunk
to the position's pooled share as-of t with strength K_GOAL / K_ASSIST team goals. E[goals] =
theta_goal x lambda_for x minutes/90.
Minutes. Scenarios are the minutes of the player's last 3 rows (AIrsenal minutes_models/recent.py), calibrated
by their pattern (each row 0, 1-59 or 60+ minutes): P(appear) and P(60+) are the pattern's as-of pooled rates over
earlier rows of the same position, of players who appeared in one of their last 5 rows. P(60+) is split evenly
over the 60+ rows, P(appear) - P(60+) over the 1-59 rows, 1 - P(appear) over the 0 rows; a missing kind gets the
pattern's pooled mean minutes of that kind.
"""

from __future__ import annotations

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from data import SEASONS  # noqa: E402
from features import Features  # noqa: E402

GKP, DEF, MID, FWD = range(4)
# Scoring tables (team_share_check.py reconstructs total_points from them, season by season).
# GKP goal: 6 to 2023-24, 10 from 2024-25 ("increased this season from six to 10", premierleague.com/en/news/4058895,
# 2024-08-13); the only GKP goal in the data (2020-21) reconstructs at 6. Other values are the same in every season.
GK_GOAL = {"2020-21": 6, "2021-22": 6, "2022-23": 6, "2023-24": 6, "2024-25": 10, "2025-26": 10, "2026-27": 10}
GOAL_PTS = np.array([[GK_GOAL[s], 6, 5, 4] for s in SEASONS], float)  # [season, position]
CS_PTS = np.array([4, 4, 1, 0], float)
ASSIST_PTS = 3.0
DC_FROM = SEASONS.index("2025-26")  # first season with defensive-contribution points
DC_THRESHOLD = np.array([math.inf, 10, 12, 12])  # CBIT for DEF, CBIRT for MID/FWD; GKP cannot score them
DC_PTS = 2.0
# Team model
W_XG = 0.5  # weight of xG against goals where xG exists (I: neither is tuned)
HL_TEAM = 20.0  # team matches
K_TEAM = 5.0  # prior matches (AIrsenal team_models/xg.py prior_matches = 5)
WEAK = (0.75, 1.30)  # promoted team prior, attack and defence relative to the league (I: typical promoted side)
HL_LEAGUE = 380.0  # league-wide team-match rows, about half a season
LEAGUE_PRIOR = (1.53, 1.21, 50.0)  # home goals, away goals, pseudo rows; only matters early in 2020-21 (I)
# Player shares: prior strength in team goals on the pitch, by position: gamma-Poisson MLE on 2020-21 season
# totals (team_share_check.py), rounded; 2000 where the MLE runs to the grid edge, i.e. no overdispersion found.
# AIrsenal uses {GK 700, DEF 15, MID 6, FWD 60}.
HL_SHARE = 38.0  # player rows
K_GOAL = np.array([2000, 150, 16, 110], float)
K_ASSIST = np.array([2000, 32, 32, 2000], float)
MU0 = (np.array([0.001, 0.03, 0.11, 0.27]), np.array([0.002, 0.045, 0.11, 0.15]), 20.0)  # pooled share before any row
# Empirical-Bayes per-appearance means (AIrsenal point_components: n_prior = 10)
HL_EB = 20.0  # player rows
N0 = 10.0
SAVES0 = (3.0, 10.0)  # GKP saves per 90 and pseudo appearances before any row (I)
DC0 = (np.array([0.0, 0.25, 0.15, 0.01]), 20.0)  # P(hit) and pseudo rows before any DC-era row (U: a guess)
APP0 = (20.0, 0.5, 0.3, 88.0, 30.0)  # pseudo rows; P(appear), P(60+), 60+ and 1-59 minutes with no rows before (I)


def e_floor(mu: np.ndarray, k: int, nmax: int = 60) -> np.ndarray:
    """E[floor(N / k)] for N ~ Poisson(mu)."""
    pk = np.exp(-mu)
    out = np.zeros_like(mu)
    for j in range(1, nmax + 1):
        pk = pk * mu / j
        out += (j // k) * pk
    return out


def explained_points(d) -> np.ndarray:
    """Points of each player-fixture row from the scored components: total_points minus this is cards, own goals and
    penalty saves and misses."""
    r = d.r
    s, pos = r["season"].astype(int), r["pos"].astype(int)
    mn = np.nan_to_num(r["minutes"])
    dc = (s >= DC_FROM) & (np.nan_to_num(r["defensive_contribution"]) >= DC_THRESHOLD[pos])
    return (np.where(mn >= 60, 2.0, np.where(mn > 0, 1.0, 0.0)) + r["goals_scored"] * GOAL_PTS[s, pos]
            + ASSIST_PTS * r["assists"] + r["clean_sheets"] * CS_PTS[pos] - (pos <= DEF) * (r["goals_conceded"] // 2)
            + (pos == GKP) * (r["saves"] // 3) + r["bonus"] + DC_PTS * dc)


class TeamModel:
    """As-of team attack and defence ratings and the Poisson means of a fixture."""

    def __init__(self, f: Features, hl: float = HL_TEAM) -> None:
        self.d = d = f.d
        m = d.m
        # data.py blanks zero-filled xG (2022-23 GW1-15) to NaN; the 0.0/0.0 guard is for data without that fix
        self.xg_ok = ~(np.isnan(m["xgf"]) | np.isnan(m["xga"]) | ((m["xgf"] == 0) & (m["xga"] == 0)))
        xf = np.where(self.xg_ok, W_XG * m["xgf"] + (1 - W_XG) * m["gf"], m["gf"])
        xa = np.where(self.xg_ok, W_XG * m["xga"] + (1 - W_XG) * m["ga"], m["ga"])
        # A spell is a team's run of consecutive seasons; a promoted team starts a new one.
        new = np.r_[True, (m["team"][1:] != m["team"][:-1]) | (m["season"][1:] - m["season"][:-1] > 1)]
        self.spell = np.cumsum(new) - 1
        self.sp_start = np.flatnonzero(new)
        self.sp_off = self.sp_start + np.arange(len(self.sp_start))
        ends = np.r_[self.sp_start[1:], len(new)]
        self.Sf, self.Wf = f._after(xf, self.sp_start, ends, self.sp_off, hl)
        self.Sa, self.Wa = f._after(xa, self.sp_start, ends, self.sp_off, hl)
        self.played = set(zip(m["season"].astype(int).tolist(), m["team"].astype(int).tolist()))
        o = np.argsort(m["kickoff"], kind="stable")
        self.lko = m["kickoff"][o]
        one, end = np.array([0]), np.array([len(o)])
        self.Lx = f._after(xf[o], one, end, one, HL_LEAGUE)
        self.Lh = f._after(np.where(m["home"][o] == 1, m["gf"][o], np.nan), one, end, one, HL_LEAGUE)
        self.La = f._after(np.where(m["home"][o] == 0, m["gf"][o], np.nan), one, end, one, HL_LEAGUE)

    def league(self, t):
        """League mean goals at home, away, and mean x per team match, before t."""
        k = np.searchsorted(self.lko, t, side="left")
        h0, a0, w0 = LEAGUE_PRIOR
        home = (self.Lh[0][k] + w0 * h0) / (self.Lh[1][k] + w0)
        away = (self.La[0][k] + w0 * a0) / (self.La[1][k] + w0)
        x = (self.Lx[0][k] + w0 * (h0 + a0) / 2) / (self.Lx[1][k] + w0)
        return home, away, x

    def rating(self, team, season, t, lg_x):
        """Attack and defence relative to the league, from the team's matches before t."""
        # shortcut: no adjustment for the opponents faced; fit ratings jointly if early-season ratings matter
        d = self.d
        ti = np.array([d.tidx_of.get(int(x), -1) for x in team])  # -1: no finished match yet, prior only
        n = np.zeros(len(ti), int)
        n[ti >= 0] = d.team_count_before(ti[ti >= 0], t[ti >= 0])
        last = np.maximum(d.mstart[np.maximum(ti, 0)] + n - 1, 0)
        ok = (n > 0) & (d.m["season"][last] >= season - 1)  # else: promoted, before its first match back
        g = self.spell[last]
        i = self.sp_off[g] + last - self.sp_start[g] + 1
        sf, sa, wf, wa = (np.where(ok, a[i], 0.0) for a in (self.Sf, self.Sa, self.Wf, self.Wa))
        weak = np.array([s > 0 and (s - 1, x) not in self.played
                         for s, x in zip(season.astype(int).tolist(), team.astype(int).tolist())])
        att = (sf + K_TEAM * np.where(weak, WEAK[0], 1.0) * lg_x) / (wf + K_TEAM) / lg_x
        dfn = (sa + K_TEAM * np.where(weak, WEAK[1], 1.0) * lg_x) / (wa + K_TEAM) / lg_x
        return att, dfn

    def rates(self, team, opp, home, season, t):
        """lambda_for, lambda_against and the opponent's attack, per query."""
        lh, la, lx = self.league(t)
        att_t, def_t = self.rating(team, season, t, lx)
        att_o, def_o = self.rating(opp, season, t, lx)
        return np.where(home == 1, lh, la) * att_t * def_o, np.where(home == 1, la, lh) * att_o * def_t, att_o


class TeamShare:
    def __init__(self, f: Features) -> None:
        self.f, self.d = f, f.d
        d, r, m = f.d, f.d.r, f.d.m
        self.team = TeamModel(f)
        self.cache: dict = {}
        key = {k: j for j, k in enumerate(zip(m["season"].astype(int).tolist(), m["fixture"].astype(int).tolist(),
                                               m["team"].astype(int).tolist()))}
        j = np.array([key.get(k, -1) for k in zip(r["season"].astype(int).tolist(), r["fixture"].astype(int).tolist(),
                                                   r["team"].astype(int).tolist())])
        jj = np.maximum(j, 0)
        tg = np.where(j >= 0, m["gf"][jj], np.nan)
        okx = (j >= 0) & self.team.xg_ok[jj] & ~np.isnan(r["expected_goals"])
        mn = np.nan_to_num(r["minutes"])
        den = np.where(okx, W_XG * m["xgf"][jj] + (1 - W_XG) * tg, tg) * mn / 90
        num_g = np.where(np.isnan(den), np.nan,
                         np.where(okx, W_XG * r["expected_goals"] + (1 - W_XG) * r["goals_scored"], r["goals_scored"]))
        num_a = np.where(np.isnan(den), np.nan,
                         np.where(okx, W_XG * r["expected_assists"] + (1 - W_XG) * r["assists"], r["assists"]))
        self.share_rows = (num_g, num_a, den)  # also read by team_share_check.py
        ew = lambda v, hl: f._after(v, d.start, d.end, f.poff, hl)[0]  # noqa: E731
        self.Sg, self.Sa, self.Sd = ew(num_g, HL_SHARE), ew(num_a, HL_SHARE), ew(den, HL_SHARE)
        self.pool_g, self.pool_a = self._pool(num_g, den), self._pool(num_a, den)
        # buckets: 60+ and 1-59 minutes
        b60, b1 = mn >= 60, (mn > 0) & (mn < 60)
        s, pos = r["season"].astype(int), r["pos"].astype(int)
        dcv = r["defensive_contribution"]
        hit = np.where((s >= DC_FROM) & (pos != GKP) & ~np.isnan(dcv), (dcv >= DC_THRESHOLD[pos]).astype(float), np.nan)
        self.eb = {}
        for name, v in (("bonus", r["bonus"]), ("misc", r["total_points"] - explained_points(d)), ("dc", hit)):
            for b, mask in (("60", b60), ("1", b1)):
                vb = np.where(mask, v, np.nan)
                self.eb[name + b] = (f._after(vb, d.start, d.end, f.poff, HL_EB), self._pool(vb))
        sv = np.where(mn > 0, r["saves"], np.nan)
        m90 = np.where(mn > 0, mn / 90, np.nan)
        self.saves = (ew(sv, HL_EB), ew(m90, HL_EB), self._pool(np.where(pos == GKP, sv, np.nan), m90))
        # minutes pattern of each row's last 3 rows, a row being 0, 1-59 or 60+: cell = 40 pos + (3^k - 1) / 2 + code
        nrow = np.arange(len(mn)) - d.start[d.pidx]
        code, act = np.zeros(len(mn), int), np.zeros(len(mn), bool)
        for i in range(5):
            prev = np.zeros(len(mn))
            ok = nrow > i
            prev[ok] = mn[np.flatnonzero(ok) - 1 - i]
            if i < 3:
                code += ((prev > 0).astype(int) + (prev >= 60)) * 3 ** i
            act |= prev > 0
        cell = 40 * pos + (3 ** np.minimum(nrow, 3) - 1) // 2 + code
        self.pool_min = [self._pool(np.where(act & m, v, np.nan), group=cell) for v, m in
                         ((mn > 0, True), (mn >= 60, True), (mn, mn >= 60), (mn, b1))]

    def _pool(self, vals, den=None, group=None):
        """Per position (or group): cumulative sums, in kickoff order, of vals and of den (or a row count)."""
        r = self.d.r
        group = r["pos"].astype(int) if group is None else group
        out = []
        for pi in range(int(group.max()) + 1):
            idx = np.flatnonzero((group == pi) & ~np.isnan(vals))
            idx = idx[np.argsort(r["kickoff"][idx], kind="stable")]
            dd = np.ones(len(idx)) if den is None else den[idx]
            out.append((r["kickoff"][idx], np.r_[0.0, np.cumsum(vals[idx])], np.r_[0.0, np.cumsum(dd)]))
        return out

    @staticmethod
    def _pooled(pool, t, pos):
        """Sums of the position's rows that kicked off before t."""
        num, den = np.zeros(len(t)), np.zeros(len(t))
        for pi, (ko, cn, cd) in enumerate(pool):
            j = pos == pi
            k = np.searchsorted(ko, t[j], side="left")
            num[j], den[j] = cn[k], cd[k]
        return num, den

    def _eb(self, name, idx, t, pos, mu0, w0):
        (S, W), pool = self.eb[name]
        pn, pd = self._pooled(pool, t, pos)
        mu = (pn + w0 * mu0) / (pd + w0)
        return (S[idx] + N0 * mu) / (W[idx] + N0)

    def compute(self, q: dict) -> dict:
        d, f = self.d, self.f
        p, n, t = q["p"].astype(int), q["n"].astype(int), q["t"].astype(float)
        pos, season = q["pos"].astype(int), q["season"].astype(int)
        lam_f, lam_a, att_o = self.team.rates(q["team"], q["opp"], q["home"], season, t)
        idx = f.poff[p] + n
        theta = []
        for S, pool, k, mu0 in ((self.Sg, self.pool_g, K_GOAL, MU0[0]), (self.Sa, self.pool_a, K_ASSIST, MU0[1])):
            pn, pd = self._pooled(pool, t, pos)
            mu = (pn + MU0[2] * mu0[pos]) / (pd + MU0[2])
            theta.append((S[idx] + k[pos] * mu) / (self.Sd[idx] + k[pos]))
        Ssv, Sm90, pool = self.saves
        pn, pd = self._pooled(pool, t, pos)
        rate90 = (Ssv[idx] + N0 * (pn + SAVES0[1] * SAVES0[0]) / (pd + SAVES0[1])) / (Sm90[idx] + N0)
        # minutes scenarios: the last 3 rows before t, then the pattern's pooled 60+ and 1-59 minutes
        M = np.zeros((len(p), 5))
        k = np.minimum(n, 3)
        for i in range(3):
            j = n > i
            M[j, i] = np.nan_to_num(d.r["minutes"][d.start[p[j]] + n[j] - 1 - i])
        st = (M[:, :3] > 0).astype(int) + (M[:, :3] >= 60)
        cl, cs = (st == 2).sum(1), (st == 1).sum(1)
        c0 = k - cl - cs
        cell = 40 * pos + (3 ** k - 1) // 2 + (st * 3 ** np.arange(3)).sum(1)
        kk = np.maximum(k, 1)
        priors = (np.where(k > 0, (cl + cs) / kk, APP0[1]), np.where(k > 0, cl / kk, APP0[2]), APP0[3], APP0[4])
        pa, pl, M[:, 3], M[:, 4] = ((a + APP0[0] * pr) / (b + APP0[0]) for (a, b), pr in
                                    zip((self._pooled(pool, t, cell) for pool in self.pool_min), priors))
        wts = np.zeros_like(M)  # weights sum to P(appear) (+ 1 - P(appear) on 0-minute rows, worth 0 everywhere)
        for i in range(3):
            wts[:, i] = np.select([st[:, i] == 2, st[:, i] == 1, i < k],
                                  [pl / np.maximum(cl, 1), (pa - pl) / np.maximum(cs, 1), (1 - pa) / np.maximum(c0, 1)])
        wts[:, 3], wts[:, 4] = np.where(cl == 0, pl, 0.0), np.where(cs == 0, pa - pl, 0.0)
        frac, long, played = M / 90, M >= 60, M > 0
        avg = lambda x: (np.broadcast_to(x, M.shape) * wts).sum(1)  # noqa: E731
        col = lambda x: np.asarray(x, float)[:, None]  # noqa: E731
        bucket = lambda b60, b1: np.where(long, col(b60), np.where(played, col(b1), 0.0))  # noqa: E731
        lf, la = col(lam_f), col(lam_a)
        dc_on = (season >= DC_FROM) & (pos != GKP)
        dc0 = DC0[0][pos]
        out = {
            "ts_app": avg(np.where(long, 2.0, np.where(played, 1.0, 0.0))),
            "ts_goal": avg(lf * frac * col(theta[0] * GOAL_PTS[season, pos])),
            "ts_assist": avg(lf * frac * col(theta[1] * ASSIST_PTS)),
            "ts_cs": avg(long * np.exp(-la * frac) * col(CS_PTS[pos])),
            "ts_gc": -avg(e_floor(la * frac, 2) * col(pos <= DEF)),
            # shortcut: saves scale with the opponent's attack only, not with shots faced
            "ts_saves": avg(e_floor(col(rate90 * att_o) * frac, 3) * col(pos == GKP)),
            "ts_bonus": avg(bucket(self._eb("bonus60", idx, t, pos, 0.0, 1.0),
                                   self._eb("bonus1", idx, t, pos, 0.0, 1.0))),
            "ts_dc": DC_PTS * dc_on * avg(bucket(self._eb("dc60", idx, t, pos, dc0, DC0[1]),
                                                 self._eb("dc1", idx, t, pos, dc0 / 4, DC0[1]))),
            "ts_misc": avg(bucket(self._eb("misc60", idx, t, pos, 0.0, 1.0), self._eb("misc1", idx, t, pos, 0.0, 1.0))),
        }
        out["ts_att"] = out["ts_goal"] + out["ts_assist"]
        out["ts_xp"] = sum(out[k] for k in ("ts_app", "ts_att", "ts_cs", "ts_gc", "ts_saves", "ts_bonus", "ts_dc",
                                            "ts_misc"))
        out.update(ts_lam_for=lam_f, ts_lam_against=lam_a, ts_papp=avg(played.astype(float)),
                   ts_p60=avg(long.astype(float)))
        return out


NAMES = ["ts_xp", "ts_app", "ts_goal", "ts_assist", "ts_att", "ts_cs", "ts_gc", "ts_saves", "ts_bonus", "ts_dc",
         "ts_misc", "ts_lam_for", "ts_lam_against", "ts_papp", "ts_p60"]


def _column(f: Features, name: str, q: dict) -> np.ndarray:
    ts = f.__dict__.get("_team_share")
    if ts is None:
        ts = f.__dict__["_team_share"] = TeamShare(f)
    hit = ts.cache.get(id(q))
    if hit is None or hit[0] is not q:  # keep q alive with its columns, so its id is never reused
        hit = ts.cache[id(q)] = (q, ts.compute(q))
    return hit[1][name]


Features.register("ts_", _column)


def _selftest() -> None:
    mu = np.array([0.0, 0.3, 1.4, 4.0])
    assert np.allclose(e_floor(mu, 2), (mu - (1 - np.exp(-2 * mu)) / 2) / 2)  # floor(N/2) = (N - N mod 2) / 2
    assert np.allclose(e_floor(np.array([30.0]), 1), 30.0)
    print("team_share selftest ok")


if __name__ == "__main__":
    _selftest()
