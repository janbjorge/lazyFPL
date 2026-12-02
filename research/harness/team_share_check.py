"""R4 team-then-share: non-dev sanity check on 2021-22, a training-only season (PROTOCOL.md section 1).

Not a rung: no dev, rule-change or holdout cutoff is scored, and nothing is written to results/. It prints:
  1. scoring tables: total_points rebuilt from the components (team_share.explained_points), per season and
     position, on non-holdout rows only (2020-21 to 2025-26 GW19); goal rows under the chosen goal value and
     under +-1 (GKP: 6 vs 10); DC-hit rows with and without DC;
  2. share-prior strengths: gamma-Poisson MLE on 2020-21 season totals, next to team_share.K_GOAL / K_ASSIST;
  3. team model on 2021-22 matches, as-of kickoff: mean Poisson log-likelihood of goals for HL_TEAM 10/20/40,
     against a constant league rate and a venue-only rate; clean-sheet calibration by quintile;
  4. ts_xp per fixture on population-eligible 2021-22 rows (as-of kickoff) against the last-10 mean: MSE, bias,
     calibration slope, calibration by decile of ts_xp, mean predicted vs realised points per component;
  5. check_asof on every ts_ feature at the 2021-22 GW20 deadline, then again with synthetic defensive
     contributions in 2021-22 (DC_FROM moved there) so the DC path runs on data.
Run from the repo root: uv run --no-project --with numpy python -I research/harness/team_share_check.py
"""

from __future__ import annotations

import copy
import math
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import team_share as T  # noqa: E402
from data import POSITIONS, SEASONS  # noqa: E402
from evaluate import Harness, check_asof  # noqa: E402

S20, S21 = SEASONS.index("2020-21"), SEASONS.index("2021-22")


def scoring(d) -> None:
    r = d.r
    s25 = SEASONS.index("2025-26")
    # Holdout rows (2025-26 GW20 on, 2026-27) stay untouched (PROTOCOL.md section 1): minutes 0 keeps them out.
    mn = np.where((r["season"] > s25) | ((r["season"] == s25) & (r["gw"] >= 20)), 0.0, np.nan_to_num(r["minutes"]))
    res = r["total_points"] - T.explained_points(d)
    pct = lambda m: 100 * float(np.mean(res[m] == 0)) if m.any() else math.nan  # noqa: E731
    print("1. scoring: % of appearances whose total_points the table rebuilds exactly (rest: cards, OG, pens)")
    print("   goal rows: % exact with the chosen goal value | with -1 | with +1 point per goal")
    for si, s in enumerate(SEASONS[:s25 + 1]):
        cells = []
        for pi, pn in enumerate(POSITIONS):
            a = (r["season"] == si) & (r["pos"] == pi) & (mn > 0)
            g = a & (r["goals_scored"] > 0)
            alt = [100 * float(np.mean(res[g] - dv * r["goals_scored"][g] == 0)) if g.any() else math.nan
                   for dv in (-1, 1)]
            if pi == 0:
                alt = [100 * float(np.mean(res[g] - (16 - 2 * T.GOAL_PTS[si, 0]) * r["goals_scored"][g] == 0))
                       if g.any() else math.nan]  # GKP: the other of 6 and 10
            cells.append(f"{pn} {int(a.sum())} {pct(a):.1f}% | goals {int(g.sum())}: {pct(g):.0f}/"
                         + "/".join(f"{x:.0f}" for x in alt))
        print(f"   {s} GKP goal={int(T.GOAL_PTS[si, 0])}: " + "; ".join(cells))
    dc = (r["season"] >= T.DC_FROM) & (mn > 0) & (np.nan_to_num(r["defensive_contribution"])
                                                   >= T.DC_THRESHOLD[r["pos"].astype(int)])
    print(f"   DC-hit appearances 2025-26 GW1-19: {int(dc.sum())}, exact {pct(dc):.1f}% with DC=2, "
          f"{100 * float(np.mean(res[dc] + T.DC_PTS == 0)):.1f}% with DC=0")
    for thr in ((9, 11), (11, 13)):  # thresholds one below and above
        alt_hit = (r["season"] >= T.DC_FROM) & (mn > 0) & (r["pos"] > 0) & (
            np.nan_to_num(r["defensive_contribution"]) >= np.where(r["pos"] == 1, thr[0], thr[1]))
        diff = T.DC_PTS * (alt_hit.astype(float) - dc)
        era = (r["season"] >= T.DC_FROM) & (mn > 0) & (r["pos"] > 0)
        alt_pct = 100 * float(np.mean(res[era] - diff[era] == 0))
        print(f"   DC thresholds DEF {thr[0]} / MID-FWD {thr[1]}: exact {alt_pct:.1f}% vs {pct(era):.1f}% with 10/12")


def prior_mle(ts, d) -> None:
    num_g, num_a, den = ts.share_rows
    r = d.r
    grid = np.unique(np.round(np.exp(np.linspace(0, np.log(5000), 50)), 1))
    print("2. share prior strength K (team goals on the pitch): gamma-Poisson MLE on 2020-21 season totals "
          "(grid 1-5000) | used")
    for pi, pn in enumerate(POSITIONS):
        j = (r["season"] == S20) & (r["pos"] == pi) & ~np.isnan(den)
        _, inv = np.unique(r["code"][j], return_inverse=True)
        D = np.bincount(inv, den[j])
        out = []
        for stat, num, used in (("goal", num_g, T.K_GOAL[pi]), ("assist", num_a, T.K_ASSIST[pi])):
            k = np.bincount(inv, num[j])
            mu = k.sum() / D.sum()
            use = D > 0
            lgk = np.array([math.lgamma(x + 1) for x in k[use]])

            def ll(k0):
                a, b = k0 * mu, k0
                return sum(math.lgamma(x + a) for x in k[use]) - use.sum() * math.lgamma(a) - lgk.sum() + float(
                    (a * np.log(b / (b + D[use])) + k[use] * np.log(D[use] / (b + D[use]))).sum())

            lls = [ll(k0) for k0 in grid]
            best = int(np.argmax(lls))
            out.append(f"{stat} mu {mu:.4f} K_mle {grid[best]:g} (ll {lls[best]:.1f}; K=10: {ll(10.0):.1f}) "
                       f"used {used:g}")
        print(f"   {pn} players {len(D)}: " + "; ".join(out))


def team_ll(h) -> None:
    d, f = h.d, h.f
    m = d.m
    j = m["season"] == S21
    team, opp, home, t, gf, ga = m["team"][j], m["opp"][j], m["home"][j], m["kickoff"][j], m["gf"][j], m["ga"][j]
    season = m["season"][j]
    lgf = np.array([math.lgamma(x + 1) for x in gf])
    ll = lambda lam: float((gf * np.log(lam) - lam - lgf).mean())  # noqa: E731
    k = np.searchsorted(f._league_ko, t, side="left")
    const = f._league_cum[k] / np.maximum(k, 1)
    tm = T.TeamModel(f, T.HL_TEAM)
    lh, la, _ = tm.league(t)
    print(f"3. team model, 2021-22: {int(j.sum())} team matches, mean goals {gf.mean():.3f}; "
          f"mean Poisson log-lik per team match (as-of kickoff)")
    print(f"   constant league rate {ll(const):.4f}; venue only {ll(np.where(home == 1, lh, la)):.4f}")
    for hl in (10.0, 20.0, 40.0):
        lf, _, _ = T.TeamModel(f, hl).rates(team, opp, home, season, t)
        print(f"   team model HL_TEAM {hl:g}: {ll(lf):.4f} (gain vs constant {ll(lf) - ll(const):+.4f} per match, "
              f"total {len(gf) * (ll(lf) - ll(const)):+.1f}); mean lambda {lf.mean():.3f}")
    lf, lag, _ = tm.rates(team, opp, home, season, t)
    pcs = np.exp(-lag)
    q = np.quantile(pcs, [0, .2, .4, .6, .8, 1])
    b = np.clip(np.searchsorted(q, pcs, side="right") - 1, 0, 4)
    print("   clean sheet by quintile of P(CS): " + "; ".join(
        f"pred {pcs[b == i].mean():.3f} actual {(ga[b == i] == 0).mean():.3f}" for i in range(5)))


def players(h) -> None:
    d = h.d
    r = d.r
    rows = h.train_ok & (r["season"] == S21)
    names = [*T.NAMES, "pts_last10"]
    X = h.X(names)[rows]
    col = dict(zip(names, X.T))
    y, pred, b0 = r["total_points"][rows], col["ts_xp"], col["pts_last10"]
    pos = r["pos"][rows].astype(int)
    mse = lambda p, m=slice(None): float(((p[m] - y[m]) ** 2).mean())  # noqa: E731
    slope = lambda p, m=slice(None): float(np.cov(p[m], y[m])[0, 1] / p[m].var(ddof=1))  # noqa: E731
    print(f"4. players, 2021-22 eligible rows {int(rows.sum())} (as-of kickoff), NaN ts_xp {int(np.isnan(pred).sum())}")
    print(f"   MSE ts_xp {mse(pred):.4f} vs last-10 mean {mse(b0):.4f} ({100 * (mse(pred) / mse(b0) - 1):+.2f}%); "
          f"mean pred {pred.mean():.3f} / last-10 {b0.mean():.3f} / actual {y.mean():.3f}; "
          f"pearson {np.corrcoef(pred, y)[0, 1]:.3f} vs {np.corrcoef(b0, y)[0, 1]:.3f}; "
          f"slope {slope(pred):.3f} vs {slope(b0):.3f}")
    for pi, pn in enumerate(POSITIONS):
        m = pos == pi
        print(f"   {pn} n {int(m.sum())}: MSE {mse(pred, m):.3f} vs {mse(b0, m):.3f}; mean pred {pred[m].mean():.3f} "
              f"actual {y[m].mean():.3f}; slope {slope(pred, m):.3f} vs {slope(b0, m):.3f}")
    q = np.quantile(pred, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(q, pred, side="right") - 1, 0, 9)
    print("   decile of ts_xp: n, mean ts_xp, mean actual, mean last-10")
    for i in range(10):
        m = dec == i
        print(f"     {i + 1:2d} {int(m.sum()):5d} {pred[m].mean():6.3f} {y[m].mean():6.3f} {b0[m].mean():6.3f}")
    # realised components with the same table
    s, mn = r["season"][rows].astype(int), np.nan_to_num(r["minutes"][rows])
    real = {"ts_app": np.where(mn >= 60, 2.0, np.where(mn > 0, 1.0, 0.0)),
            "ts_goal": r["goals_scored"][rows] * T.GOAL_PTS[s, pos], "ts_assist": T.ASSIST_PTS * r["assists"][rows],
            "ts_cs": r["clean_sheets"][rows] * T.CS_PTS[pos], "ts_gc": -((pos <= 1) * (r["goals_conceded"][rows] // 2)),
            "ts_saves": (pos == 0) * (r["saves"][rows] // 3), "ts_bonus": r["bonus"][rows]}
    real["ts_misc"] = y - sum(real.values())  # DC is 0 before 2025-26
    print("   component mean, predicted / realised: " + "; ".join(
        f"{k[3:]} {col[k].mean():.3f}/{v.mean():.3f}" for k, v in real.items()))
    print(f"   P(appear) {col['ts_papp'].mean():.3f} / {(mn > 0).mean():.3f}; P(60+) {col['ts_p60'].mean():.3f} / "
          f"{(mn >= 60).mean():.3f}; lambda_for mean {col['ts_lam_for'].mean():.3f}, range "
          f"{col['ts_lam_for'].min():.2f}-{col['ts_lam_for'].max():.2f}")


def asof(h) -> None:
    d = h.d
    cut = (S21, 20, d.deadline[(S21, 20)], 38)
    a = check_asof(h, T.NAMES, cut)
    E = h.eval_rows([cut])
    Xe = h.X(T.NAMES, E)
    print(f"5. check_asof {a['cutoff']} on {len(a['features'])} ts_ features: pass={a['pass']} {a}")
    print(f"   eval queries at that deadline: {len(Xe)}, NaN {int(np.isnan(Xe).sum())}; training rows NaN "
          f"{int(np.isnan(h.X(T.NAMES)[h.train_ok]).sum())}")
    d2 = copy.copy(d)
    d2.r = dict(d.r)
    in21 = d.r["season"] == S21
    dcv = d.r["defensive_contribution"].copy()
    dcv[in21] = np.random.default_rng(1).integers(0, 20, int(in21.sum()))
    d2.r["defensive_contribution"] = dcv
    old = T.DC_FROM
    T.DC_FROM = S21
    try:
        h2 = Harness(d2)
        a2 = check_asof(h2, T.NAMES, cut)
        dc = h2.X(["ts_dc"])[h2.train_ok & in21, 0]
    finally:
        T.DC_FROM = old
    print(f"   synthetic DC in 2021-22: pass={a2['pass']}; ts_dc > 0 on {100 * float(np.mean(dc > 0)):.1f}% of "
          f"eligible 2021-22 rows, mean {dc.mean():.3f}; {a2}")


def main() -> None:
    t0 = time.time()
    h = Harness()
    T._selftest()
    scoring(h.d)
    h.X(["ts_xp"])  # builds TeamShare on h.f
    prior_mle(h.f._team_share, h.d)
    team_ll(h)
    players(h)
    asof(h)
    print(f"runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
