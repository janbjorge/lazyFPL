
"""Throwaway: does a true multi-period MILP (transfers planned per week) solve fast enough with scipy/HiGHS?"""
import sys, time, pathlib
sys.path.insert(0, "research/scratch")
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
import season_sim as SS
import reeval as R

QUOTA, XMIN, XMAX = SS.QUOTA, SS.XI_MIN, SS.XI_MAX

def plan(xp, pos, team, price, owned, bank, ft, max_ft=5, decay=0.84, bench_w=0.1, ft_value=1.5, limit=120):
    n, T = xp.shape
    # variable blocks per week: s, x, c, b(uy), o(ut); then per week: hits, f (free transfers), v (bank)
    S, X, C, B, O = (lambda k: (lambda p, t: k * n * T + t * n + p) for k in range(5))  # placeholders
    idx = lambda k, t: k * n * T + t * n + np.arange(n)
    base = 5 * n * T
    H = lambda t: base + t; F = lambda t: base + T + t; V = lambda t: base + 2 * T + t
    nv = base + 3 * T
    c = np.zeros(nv)
    for t in range(T):
        d = decay ** t
        c[idx(0, t)] = d * bench_w * xp[:, t]
        c[idx(1, t)] = d * (1 - bench_w) * xp[:, t]
        c[idx(2, t)] = d * xp[:, t]
        c[H(t)] = -4.0
    rows, cols, vals, lo, hi = [], [], [], [], []
    def add(i, a, l, h):
        r = len(lo); rows.extend([r] * len(i)); cols.extend(i); vals.extend(a); lo.append(l); hi.append(h)
    ar = np.arange(n)
    for t in range(T):
        s, x, cp, b, o = (idx(k, t) for k in range(5))
        for p in range(n):  # squad flow
            if t == 0:
                add([s[p], b[p], o[p]], [1, -1, 1], float(owned[p]), float(owned[p]))
            else:
                add([s[p], idx(0, t - 1)[p], b[p], o[p]], [1, -1, -1, 1], 0, 0)
            add([x[p], s[p]], [1, -1], -1, 0)
            add([cp[p], x[p]], [1, -1], -1, 0)
        for q in range(4):
            m = ar[pos == q]
            add(list(s[m]), [1.0] * len(m), QUOTA[q], QUOTA[q])
            add(list(x[m]), [1.0] * len(m), XMIN[q], XMAX[q])
        for tm in np.unique(team):
            m = ar[team == tm]
            add(list(s[m]), [1.0] * len(m), 0, 3)
        add(list(x), [1.0] * n, 11, 11)
        add(list(cp), [1.0] * n, 1, 1)
        # bank: v_t = v_{t-1} + sum(price*o) - sum(price*b)
        if t == 0:
            add([V(t), *o, *b], [1.0, *(-price), *price], bank, bank)
        else:
            add([V(t), V(t - 1), *o, *b], [1.0, -1.0, *(-price), *price], 0, 0)
        add([*b, F(t), H(t)], [*([1.0] * n), -1.0, -1.0], -100, 0)          # buys <= free + hits
        if t == 0:
            add([F(t)], [1.0], ft, ft)
        else:
            add([F(t), F(t - 1), *idx(3, t - 1), H(t - 1)], [1.0, -1.0, *([1.0] * n), -1.0], -100, 1)  # f_t <= f_{t-1} - buys + hits + 1
    c[F(T - 1)] += ft_value * 0  # rolled value left out of this timing test
    A = coo_matrix((vals, (rows, cols)), shape=(len(lo), nv)).tocsr()
    lb = np.zeros(nv); ub = np.ones(nv)
    for t in range(T):
        ub[H(t)] = 15; lb[F(t)] = 0; ub[F(t)] = max_ft; ub[V(t)] = 5000
    integ = np.ones(nv); integ[[V(t) for t in range(T)]] = 0
    t0 = time.time()
    res = milp(-c, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(lb, ub),
               options={"time_limit": limit, "mip_rel_gap": 1e-3})
    dt = time.time() - t0
    if res.x is None:
        return dt, None, res.message, nv, len(lo)
    buys = [int(round(res.x[idx(3, t)].sum())) for t in range(T)]
    hits = [int(round(res.x[H(t)])) for t in range(T)]
    return dt, -res.fun, {"buys": buys, "hits": hits, "status": res.status, "gap": getattr(res, "mip_gap", None)}, nv, len(lo)

S = SS.Sim(6)
L, E, d = S.L, S.L.E, S.L.h.d
pred = L.run(R.BASE, L.matched(R.BASE, horizons=tuple(range(1, 7))))
for ci in (5, 40, 75):
    si, g, _, _ = L.cuts[ci]
    j = S.by_cut[ci]
    U, inv = np.unique(E["p"][j], return_inverse=True)
    n = len(U)
    xp = np.zeros((n, 6)); xp[inv, E["h"][j] - 1] = pred[j]
    pos = np.zeros(n, int); team = np.zeros(n, int); price = np.zeros(n)
    pos[inv], team[inv], price[inv] = E["pos"][j], E["team"][j], S.price[j]
    s0, _, _ = SS.solve(xp[:, :3], np.ones(3), pos, team, price, 1000.0, np.zeros(n, bool), 15, 0.1)
    bank = 1000.0 - price[s0].sum()
    xp2 = np.roll(xp, -1, axis=1); xp2[:, -1] = xp[:, -1]  # pretend a week passed, so the squad is not already optimal
    for T in (3, 6):
        for keep in (None, 150):
            m = np.ones(n, bool)
            if keep:  # prefilter: owned + top players by total xP + cheapest two per position
                order = np.argsort(-xp2[:, :T].sum(1)); m[:] = False; m[order[:keep]] = True; m |= s0
                for q in range(4):
                    cand = np.flatnonzero(pos == q); m[cand[np.argsort(price[cand])[:3]]] = True
            dt, obj, info, nv, nc = plan(xp2[m][:, :T], pos[m], team[m], price[m], s0[m], bank, 1)
            print(f"cut {SS.SEASONS[si]} GW{g} players {int(m.sum())} T={T} vars {nv} cons {nc} time {dt:.1f}s obj {obj if obj is None else round(obj, 2)} {info}", flush=True)
