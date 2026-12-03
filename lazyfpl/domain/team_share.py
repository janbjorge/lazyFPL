"""Team-then-share expected points: team Poisson rates, each player's share of his
team's goals and assists, and the FPL scoring table (port of
research/harness/team_share.py, rung R4; template AIrsenal).

Every value is as of the query time t: only rows and team matches that kicked off
before t. The model's feature is ts_xp, the sum of the point components.

Team model. Per team match, x = W_XG * xG + (1 - W_XG) * goals where xG exists, else
goals. Ratings are EWMAs over the team's own matches (half-life HL_TEAM), shrunk with
K_TEAM prior matches to the league mean x; a promoted team restarts its history with
the weak prior WEAK. lambda_for = venue mean goals x attack(team) x defence(opp).
Player model. theta_goal, theta_assist = share of the team's goals while he is on
the pitch, from EWMA counts (half-life HL_SHARE rows), gamma-Poisson shrunk to the
position's pooled share. Minutes scenarios are the minutes of his last 3 rows,
weighted by their pattern's pooled P(appear) and P(60+).
"""

from __future__ import annotations

import functools
import math

import numpy as np

from lazyfpl.domain.history import BIG, SEASONS, History, ewma_after

GKP, DEF, MID, FWD = range(4)
# Scoring tables, [season, position]. GKP goal: 6 to 2023-24, 10 from 2024-25
# ("increased this season from six to 10", premierleague.com/en/news/4058895).
GOAL_PTS = np.array([[10 if s >= "2024-25" else 6, 6, 5, 4] for s in SEASONS], float)
CS_PTS = np.array([4, 4, 1, 0], float)
ASSIST_PTS = 3.0
DC_FROM = SEASONS.index("2025-26")  # first season with defensive-contribution points
# CBIT for DEF, CBIRT for MID/FWD; GKP cannot score them
DC_THRESHOLD = np.array([math.inf, 10, 12, 12])
DC_PTS = 2.0
# Team model
W_XG = 0.5  # weight of xG against goals where xG exists (neither is tuned)
HL_TEAM = 20.0  # team matches
K_TEAM = 5.0  # prior matches (AIrsenal team_models/xg.py prior_matches = 5)
# promoted team prior: attack and defence relative to the league
WEAK = (0.75, 1.30)
HL_LEAGUE = 380.0  # league-wide team-match rows, about half a season
# home goals, away goals, pseudo rows; only matters early in 2020-21
LEAGUE_PRIOR = (1.53, 1.21, 50.0)
# Player shares: prior strength in team goals on the pitch, by position: gamma-Poisson
# MLE on 2020-21 season totals, rounded; 2000 where no overdispersion was found.
HL_SHARE = 38.0  # player rows
K_GOAL = np.array([2000, 150, 16, 110], float)
K_ASSIST = np.array([2000, 32, 32, 2000], float)
# pooled share by position before any row, and its pseudo rows
MU0 = (np.array([0.001, 0.03, 0.11, 0.27]), np.array([0.002, 0.045, 0.11, 0.15]), 20.0)
# Empirical-Bayes per-appearance means (AIrsenal point_components: n_prior = 10)
HL_EB = 20.0  # player rows
N0 = 10.0
SAVES0 = (3.0, 10.0)  # GKP saves per 90 and pseudo appearances before any row
DC0 = (np.array([0.0, 0.25, 0.15, 0.01]), 20.0)  # P(hit) and pseudo rows, a guess
# pseudo rows; P(appear), P(60+), 60+ and 1-59 minutes with no rows before
APP0 = (20.0, 0.5, 0.3, 88.0, 30.0)
GROUPS = 160  # pool groups: a position, or a minutes-pattern cell (40 per position)
# group * BIG + kickoff of the rows, and per group a 0 then the cumulative vals, den
Pool = tuple[np.ndarray, np.ndarray, np.ndarray]


def e_floor(mu: np.ndarray, k: int) -> np.ndarray:
    """E[floor(N / k)] for N ~ Poisson(mu), N up to 60."""
    pk = np.exp(-mu)
    out = np.zeros_like(mu)
    for j in range(1, 61):
        pk = pk * mu / j
        out += (j // k) * pk
    return out


def blend(ok: np.ndarray, xg: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """W_XG * xG + (1 - W_XG) * goals where ok (xG is usable), else goals."""
    return np.where(ok, W_XG * xg + (1 - W_XG) * goals, goals)


def last_minutes(mn: np.ndarray, end: np.ndarray, n: np.ndarray, k: int) -> np.ndarray:
    """Minutes of the k rows before row index end, newest first; 0 past the n rows
    there are."""
    i = np.arange(k)
    return np.where(n[:, None] > i, mn[np.maximum(end[:, None] - 1 - i, 0)], 0.0)


def pattern(
    pos: np.ndarray, n: np.ndarray, last3: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Each of the last 3 rows as 0, 1-59 or 60+ minutes (0, 1, 2), and the minutes
    pattern: cell = 40 pos + (3^k - 1) / 2 + code, k = min(n, 3) rows."""
    st = (last3 > 0).astype(int) + (last3 >= 60)
    code = (st * 3 ** np.arange(3)).sum(1)
    return st, 40 * pos + (3 ** np.minimum(n, 3) - 1) // 2 + code


def explained_points(d: History) -> np.ndarray:
    """Points of each player-fixture row from the scored components: total points
    minus this is cards, own goals and penalty saves and misses."""
    r = d.r
    s, pos = r["season"].astype(int), r["pos"].astype(int)
    mn = np.nan_to_num(r["minutes"])
    dc = (s >= DC_FROM) & (
        np.nan_to_num(r["defensive_contribution"]) >= DC_THRESHOLD[pos]
    )
    return (
        np.where(mn >= 60, 2.0, np.where(mn > 0, 1.0, 0.0))
        + r["goals_scored"] * GOAL_PTS[s, pos]
        + ASSIST_PTS * r["assists"]
        + r["clean_sheets"] * CS_PTS[pos]
        - (pos <= DEF) * (r["goals_conceded"] // 2)
        + (pos == GKP) * (r["saves"] // 3)
        + r["bonus"]
        + DC_PTS * dc
    )


class TeamModel:
    """As-of team attack and defence ratings and the Poisson means of a fixture."""

    def __init__(self, d: History) -> None:
        self.d = d
        m = d.m
        self.xg_ok = ~(np.isnan(m["xgf"]) | np.isnan(m["xga"]))
        xf = blend(self.xg_ok, m["xgf"], m["gf"])
        xa = blend(self.xg_ok, m["xga"], m["ga"])
        # A spell is a team's run of consecutive seasons; a promoted team starts anew.
        new = np.r_[
            True,
            (m["team"][1:] != m["team"][:-1])
            | (m["season"][1:] - m["season"][:-1] > 1),
        ]
        self.spell = np.cumsum(new) - 1
        self.sp_start = np.flatnonzero(new)
        self.sp_off = self.sp_start + np.arange(len(self.sp_start))
        ends = np.r_[self.sp_start[1:], len(new)]
        self.Sf, self.Wf = ewma_after(xf, self.sp_start, ends, self.sp_off, HL_TEAM)
        self.Sa, self.Wa = ewma_after(xa, self.sp_start, ends, self.sp_off, HL_TEAM)
        self.played = m["season"] * BIG + m["team"]  # (season, team) of each match
        o = np.argsort(m["kickoff"], kind="stable")
        self.lko = m["kickoff"][o]
        one, end = np.array([0]), np.array([len(o)])
        self.Lx = ewma_after(xf[o], one, end, one, HL_LEAGUE)
        self.Lh = ewma_after(
            np.where(m["home"][o] == 1, m["gf"][o], np.nan), one, end, one, HL_LEAGUE
        )
        self.La = ewma_after(
            np.where(m["home"][o] == 0, m["gf"][o], np.nan), one, end, one, HL_LEAGUE
        )

    def league(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """League mean goals at home, away, and mean x per team match, before t."""
        k = np.searchsorted(self.lko, t, side="left")
        h0, a0, w0 = LEAGUE_PRIOR
        home = (self.Lh[0][k] + w0 * h0) / (self.Lh[1][k] + w0)
        away = (self.La[0][k] + w0 * a0) / (self.La[1][k] + w0)
        x = (self.Lx[0][k] + w0 * (h0 + a0) / 2) / (self.Lx[1][k] + w0)
        return home, away, x

    def rating(
        self, team: np.ndarray, season: np.ndarray, t: np.ndarray, lg_x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Attack and defence relative to the league, from matches before t."""
        # shortcut: no adjustment for the opponents faced; fit ratings jointly if
        # early-season ratings matter
        d = self.d
        # -1: no finished match yet, prior only
        ti = d.team_index(team)
        n = np.zeros(len(ti), int)
        n[ti >= 0] = d.team_count_before(ti[ti >= 0], t[ti >= 0])
        last = np.maximum(d.mstart[np.maximum(ti, 0)] + n - 1, 0)
        # else: promoted, before its first match back
        ok = (n > 0) & (d.m["season"][last] >= season - 1)
        g = self.spell[last]
        i = self.sp_off[g] + last - self.sp_start[g] + 1
        sf, sa, wf, wa = (
            np.where(ok, a[i], 0.0) for a in (self.Sf, self.Sa, self.Wf, self.Wa)
        )
        weak = (season > 0) & ~np.isin((season - 1) * BIG + team, self.played)
        att = (sf + K_TEAM * np.where(weak, WEAK[0], 1.0) * lg_x) / (wf + K_TEAM) / lg_x
        dfn = (sa + K_TEAM * np.where(weak, WEAK[1], 1.0) * lg_x) / (wa + K_TEAM) / lg_x
        return att, dfn

    def rates(
        self,
        team: np.ndarray,
        opp: np.ndarray,
        home: np.ndarray,
        season: np.ndarray,
        t: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """lambda_for, lambda_against and the opponent's attack, per query."""
        lh, la, lx = self.league(t)
        att_t, def_t = self.rating(team, season, t, lx)
        att_o, def_o = self.rating(opp, season, t, lx)
        return (
            np.where(home == 1, lh, la) * att_t * def_o,
            np.where(home == 1, la, lh) * att_o * def_t,
            att_o,
        )


class TeamShare:
    def __init__(self, d: History) -> None:
        self.d = d
        r, m = d.r, d.m
        self.team = TeamModel(d)
        j = d.rmatch
        jj = np.maximum(j, 0)
        tg = np.where(j >= 0, m["gf"][jj], np.nan)
        okx = (j >= 0) & self.team.xg_ok[jj] & ~np.isnan(r["expected_goals"])
        self.mn = mn = np.nan_to_num(r["minutes"])
        den = blend(okx, m["xgf"][jj], tg) * mn / 90
        num_g, num_a = (
            np.where(np.isnan(den), np.nan, blend(okx, r[xg], r[g]))
            for xg, g in (
                ("expected_goals", "goals_scored"),
                ("expected_assists", "assists"),
            )
        )

        def ew(v: np.ndarray, hl: float) -> np.ndarray:
            return ewma_after(v, d.start, d.end, d.poff, hl)[0]

        self.Sg, self.Sa, self.Sd = (
            ew(num_g, HL_SHARE),
            ew(num_a, HL_SHARE),
            ew(den, HL_SHARE),
        )
        s, pos = r["season"].astype(int), r["pos"].astype(int)
        ones = np.ones(len(pos))  # den of a pool that counts rows
        self.pool_g, self.pool_a = (
            self._pool(num_g, den, pos),
            self._pool(num_a, den, pos),
        )
        # buckets: 60+ and 1-59 minutes
        b60, b1 = mn >= 60, (mn > 0) & (mn < 60)
        dcv = r["defensive_contribution"]
        hit = np.where(
            (s >= DC_FROM) & (pos != GKP) & ~np.isnan(dcv),
            (dcv >= DC_THRESHOLD[pos]).astype(float),
            np.nan,
        )
        self.eb: dict[str, tuple[tuple[np.ndarray, np.ndarray], Pool]] = {}
        for name, v in (
            ("bonus", r["bonus"]),
            ("misc", r["total_points"] - explained_points(d)),
            ("dc", hit),
        ):
            for b, mask in (("60", b60), ("1", b1)):
                vb = np.where(mask, v, np.nan)
                self.eb[name + b] = (
                    ewma_after(vb, d.start, d.end, d.poff, HL_EB),
                    self._pool(vb, ones, pos),
                )
        sv = np.where(mn > 0, r["saves"], np.nan)
        m90 = np.where(mn > 0, mn / 90, np.nan)
        self.saves = (
            ew(sv, HL_EB),
            ew(m90, HL_EB),
            self._pool(np.where(pos == GKP, sv, np.nan), m90, pos),
        )
        # minutes pattern of each row's last 3 rows; act: appeared in one of the last 5
        nrow = np.arange(len(mn)) - d.start[d.pidx]
        last5 = last_minutes(mn, np.arange(len(mn)), nrow, 5)
        _, cell = pattern(pos, nrow, last5[:, :3])
        act = (last5 > 0).any(1)
        self.pool_min = [
            self._pool(np.where(act & m, v, np.nan), ones, cell)
            for v, m in ((mn > 0, True), (mn >= 60, True), (mn, mn >= 60), (mn, b1))
        ]

    def _pool(self, vals: np.ndarray, den: np.ndarray, group: np.ndarray) -> Pool:
        """Per group (a position or a minutes pattern): cumulative sums, in kickoff
        order, of vals and of den, over the rows where vals is known."""
        ko = self.d.r["kickoff"]
        o = np.lexsort((ko, group))
        o = o[~np.isnan(vals[o])]
        blocks = np.split(o, np.searchsorted(group[o], np.arange(1, GROUPS)))
        cn, cd = (
            np.concatenate([np.r_[0.0, np.cumsum(x[i])] for i in blocks])
            for x in (vals, den)
        )
        return group[o] * BIG + ko[o], cn, cd

    @staticmethod
    def _pooled(
        pool: Pool, t: np.ndarray, group: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sums of the group's rows that kicked off before t."""
        key, cn, cd = pool
        i = np.searchsorted(key, group * BIG + t) + group  # + the 0 before each group
        return cn[i], cd[i]

    def _eb(
        self,
        name: str,
        idx: np.ndarray,
        t: np.ndarray,
        pos: np.ndarray,
        mu0: np.ndarray | float,
        w0: float,
    ) -> np.ndarray:
        (S, W), pool = self.eb[name]
        pn, pd = self._pooled(pool, t, pos)
        mu = (pn + w0 * mu0) / (pd + w0)
        return (S[idx] + N0 * mu) / (W[idx] + N0)

    def compute(self, q: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        d = self.d
        p, n, t = q["p"].astype(int), q["n"].astype(int), q["t"].astype(float)
        pos, season = q["pos"].astype(int), q["season"].astype(int)
        lam_f, lam_a, att_o = self.team.rates(q["team"], q["opp"], q["home"], season, t)
        idx = d.poff[p] + n
        theta = []
        for S, pool, k, mu0 in (
            (self.Sg, self.pool_g, K_GOAL, MU0[0]),
            (self.Sa, self.pool_a, K_ASSIST, MU0[1]),
        ):
            pn, pd = self._pooled(pool, t, pos)
            mu = (pn + MU0[2] * mu0[pos]) / (pd + MU0[2])
            theta.append((S[idx] + k[pos] * mu) / (self.Sd[idx] + k[pos]))
        Ssv, Sm90, pool = self.saves
        pn, pd = self._pooled(pool, t, pos)
        rate90 = (Ssv[idx] + N0 * (pn + SAVES0[1] * SAVES0[0]) / (pd + SAVES0[1])) / (
            Sm90[idx] + N0
        )
        # minutes scenarios: the last 3 rows before t, then the pattern's pooled 60+
        # and 1-59 minutes
        M = np.zeros((len(p), 5))
        k = np.minimum(n, 3)
        M[:, :3] = last_minutes(self.mn, d.start[p] + n, n, 3)
        st, cell = pattern(pos, n, M[:, :3])
        cl, cs = (st == 2).sum(1), (st == 1).sum(1)
        c0 = k - cl - cs
        kk = np.maximum(k, 1)
        priors: tuple[np.ndarray | float, ...] = (
            np.where(k > 0, (cl + cs) / kk, APP0[1]),
            np.where(k > 0, cl / kk, APP0[2]),
            APP0[3],
            APP0[4],
        )
        pa, pl, M[:, 3], M[:, 4] = (
            (a + APP0[0] * pr) / (b + APP0[0])
            for (a, b), pr in zip(
                (self._pooled(pool, t, cell) for pool in self.pool_min),
                priors,
                strict=False,
            )
        )
        # weights sum to P(appear) (+ 1 - P(appear) on 0-minute rows, worth 0)
        wts = np.zeros_like(M)
        for i in range(3):
            wts[:, i] = np.select(
                [st[:, i] == 2, st[:, i] == 1, i < k],
                [
                    pl / np.maximum(cl, 1),
                    (pa - pl) / np.maximum(cs, 1),
                    (1 - pa) / np.maximum(c0, 1),
                ],
            )
        wts[:, 3], wts[:, 4] = (
            np.where(cl == 0, pl, 0.0),
            np.where(cs == 0, pa - pl, 0.0),
        )
        frac, long, played = M / 90, M >= 60, M > 0

        def avg(x: np.ndarray) -> np.ndarray:
            return (np.broadcast_to(x, M.shape) * wts).sum(1)

        def col(x: np.ndarray | float) -> np.ndarray:
            return np.asarray(x, float)[:, None]

        def eb(
            name: str, mu60: np.ndarray | float, mu1: np.ndarray | float, w0: float
        ) -> np.ndarray:
            """EB means of the 60+ and the 1-59 minutes bucket, averaged."""
            b60 = self._eb(name + "60", idx, t, pos, mu60, w0)
            b1 = self._eb(name + "1", idx, t, pos, mu1, w0)
            return avg(np.where(long, col(b60), np.where(played, col(b1), 0.0)))

        lf, la = col(lam_f), col(lam_a)
        dc_on = (season >= DC_FROM) & (pos != GKP)
        dc0 = DC0[0][pos]
        out = {
            "ts_app": avg(np.where(long, 2.0, np.where(played, 1.0, 0.0))),
            "ts_goal": avg(lf * frac * col(theta[0] * GOAL_PTS[season, pos])),
            "ts_assist": avg(lf * frac * col(theta[1] * ASSIST_PTS)),
            "ts_cs": avg(long * np.exp(-la * frac) * col(CS_PTS[pos])),
            "ts_gc": -avg(e_floor(la * frac, 2) * col(pos <= DEF)),
            # shortcut: saves scale with the opponent's attack only, not shots faced
            "ts_saves": avg(e_floor(col(rate90 * att_o) * frac, 3) * col(pos == GKP)),
            "ts_bonus": eb("bonus", 0.0, 0.0, 1.0),
            "ts_dc": DC_PTS * dc_on * eb("dc", dc0, dc0 / 4, DC0[1]),
            "ts_misc": eb("misc", 0.0, 0.0, 1.0),
        }
        out["ts_xp"] = functools.reduce(np.add, out.values())  # every component above
        return out
