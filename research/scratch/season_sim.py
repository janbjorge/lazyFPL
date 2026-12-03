"""Season simulator: judge a prediction by the season points its decisions earn, not by MSE.
Exploratory, NOT a rung. Dev cutoffs only (2022-23 to 2024-25, GW6-38); the holdout is never scored or read.

Each gameweek a MILP (scipy/HiGHS) picks the 15-man squad, the XI per horizon and the captain from the policy's xP:
budget, 2/5/5/3, at most 3 per team, legal formations. Then the real rules score it: auto-subs in bench order,
vice-captain if the captain does not play.
Modes: "season" = one free transfer a week from a GW6 squad; "freehit" = a fresh squad every week (less path noise).
shortcut: no chips, hits and banked transfers only where a run says so, sell price = buy price, price = the player's last row before the
cutoff; every policy plays under the same rules, so compare policies, not the absolute total with real managers.
Run: uv run --no-project --with numpy --with scipy [--with lightgbm] python -I research/scratch/season_sim.py EXP
EXP: policies | rules | noise | captain (needs lightgbm) | yard | chips | bench | horizon
"""

from __future__ import annotations

import json
import lzma
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402

import reeval as R  # noqa: E402  (puts research/harness on sys.path)

import evaluate  # noqa: E402
from data import SEASONS  # noqa: E402

QUOTA = (2, 5, 5, 3)
XI_MIN, XI_MAX = (1, 3, 2, 1), (1, 5, 5, 3)
AV = [*R.BASE, "av_cop", "av_x_ts_xp", "av_x_pts_ew12", "av_x_min_ew1"]


def solve(xp, w, pos, team, price, budget, owned, k, bench_w, hits=False, ft_value=0.0):
    """xp: N x H. k: free transfers (15 = free build). hits: extra transfers at -4 each. ft_value: points a
    transfer must gain to be made. Returns squad mask, XI mask for the first horizon, captain index."""
    n, hz = xp.shape
    nv = n * (2 + hz) + 1  # last variable: number of hits
    c = np.zeros(nv)
    c[-1] = -4.0
    if k < 15:
        c[:n][owned] += ft_value
    val = xp * w
    c[:n] += bench_w * val.sum(1)
    for h in range(hz):
        c[n * (1 + h):n * (2 + h)] = (1 - bench_w) * val[:, h]
    c[n * (1 + hz):-1] = val[:, 0]
    rows, cols, vals, lo, hi = [], [], [], [], []

    def add(idx, coef, a, b):
        r = len(lo)
        rows.extend([r] * len(idx)); cols.extend(idx); vals.extend(coef); lo.append(a); hi.append(b)

    ar = np.arange(n)
    for p in range(4):
        add(ar[pos == p], [1.0] * int((pos == p).sum()), QUOTA[p], QUOTA[p])
    for t in np.unique(team):
        add(ar[team == t], [1.0] * int((team == t).sum()), 0, 3)
    add(ar, price, 0, budget)
    if k < 15:
        add([*ar[owned], nv - 1], [1.0] * (int(owned.sum()) + 1), 15 - k, 30)
    for h in range(hz):
        o = n * (1 + h)
        add(o + ar, [1.0] * n, 11, 11)
        for p in range(4):
            add(o + ar[pos == p], [1.0] * int((pos == p).sum()), XI_MIN[p], XI_MAX[p])
        for i in range(n):
            add([o + i, i], [1.0, -1.0], -1, 0)
    o = n * (1 + hz)
    add(o + ar, [1.0] * n, 1, 1)
    for i in range(n):
        add([o + i, n + i], [1.0, -1.0], -1, 0)
    A = coo_matrix((vals, (rows, cols)), shape=(len(lo), nv)).tocsr()
    res = milp(-c, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(nv),
               bounds=Bounds(0, np.r_[np.ones(nv - 1), 15.0 if hits and k < 15 else 0.0]),
               options={"time_limit": 60, "mip_rel_gap": 1e-4})
    assert res.x is not None, res.message
    x = res.x > 0.5
    return x[:n], x[n:2 * n], int(np.argmax(res.x[o:-1]))


def score(xi, bench, cap, vice, y, mins, pos):
    """Real scoring of one gameweek. bench: outfield in order, then the keeper. Returns (total, raw XI, autosub
    gain, captain bonus)."""
    team = list(xi)
    cnt = np.bincount(pos[team], minlength=4)
    for b in bench:
        if mins[b] <= 0:
            continue
        for j, o in enumerate(team):
            if mins[o] > 0 or o in bench:
                continue
            new = cnt.copy(); new[pos[o]] -= 1; new[pos[b]] += 1
            if all(XI_MIN[p] <= new[p] <= XI_MAX[p] for p in range(4)):
                team[j], cnt = b, new
                break
    raw, tot = float(y[list(xi)].sum()), float(y[team].sum())
    bonus = float(y[cap]) if mins[cap] > 0 else (float(y[vice]) if mins[vice] > 0 else 0.0)
    return tot + bonus, raw, tot - raw, bonus


def _score_selftest():
    pos = np.array([0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 0, 1, 2, 3])
    y = np.arange(15.0); mins = np.full(15, 90.0)
    mins[1] = 0; mins[10] = 0  # a DEF and a FWD out: bench order 12 (DEF), 13 (MID)
    _, raw, sub, bonus = score(list(range(11)), [12, 13, 14, 11], 10, 9, y, mins, pos)
    assert (raw, sub, bonus) == (55.0, 25.0 - 11.0, 9.0), (raw, sub, bonus)  # 12 for 1 (DEF floor), 13 for 10


class Sim:
    def __init__(self, horizons: int = 3) -> None:
        evaluate.HORIZONS = horizons  # only the simulator reads rows past horizon 3; protocol metrics are not used
        self.hz = horizons
        R.SNAPS.update(R.load_snaps())
        self.L = L = R.Lab()
        for hz in range(4, horizons + 1):
            L.hq[hz] = R.train_queries(L.h, hz)
        E, d = L.E, L.h.d
        self.price = d.r["value"][d.start[E["p"]] + E["n"] - 1]
        self.by_cut = [np.flatnonzero(E["cut"] == ci) for ci in range(len(L.cuts))]

    def rowmean(self, v):
        q = self.L.E["q"]
        n = len(self.L.E["cut"])
        return np.bincount(q["row"], np.nan_to_num(v), minlength=n) / np.maximum(np.bincount(q["row"], minlength=n), 1)

    def play(self, pred, mode="season", w=None, bench_w=0.1, hits=False, bank=False, ft_value=0.0, start=0,
             caps=None, yards=None):
        """bank: unused free transfers roll over (cap 2; 5 in 2024-25). start: skip the first gameweeks of each
        season (another path through the same weeks). caps: other captain scores, scored on the same XI. yards: other
        forecasts; each values the XI and captain this policy picked (a noise-free yardstick)."""
        L, E, d = self.L, self.L.E, self.L.h.d
        w = np.ones(self.hz) if w is None else np.asarray(w, float)
        out, state, season = [], None, None
        for ci, (si, g, _, _) in enumerate(L.cuts):
            j = self.by_cut[ci]
            if si != season:
                season, state = si, None
            if g < 6 + start:
                continue
            U, inv = np.unique(E["p"][j], return_inverse=True)
            info = {int(p): (int(E["pos"][r]), int(E["team"][r]), float(self.price[r])) for p, r in zip(E["p"][j], j)}
            if state:
                for p, v in state["meta"].items():
                    info.setdefault(p, v)
                U = np.array(sorted(info))
                inv = np.searchsorted(U, E["p"][j])
            n = len(U)
            xp = np.zeros((n, self.hz)); y = np.zeros(n); mins = np.zeros(n)
            xp[inv, E["h"][j] - 1] = pred[j]
            for i, p in enumerate(U.tolist()):
                y[i], mins[i] = d.target.get((p, si, g), (0.0, 0.0))
            pos, team, price = (np.array([info[p][k] for p in U.tolist()]) for k in range(3))
            pos, team = pos.astype(int), team.astype(int)
            owned = np.isin(U, list(state["squad"])) if state else np.zeros(n, bool)
            budget = state["bank"] + price[owned].sum() if state else 1000.0
            k = 15 if (state is None or mode == "freehit") else state["ft"]
            if mode == "freehit":
                budget = 1000.0
            s, x, cap = solve(xp, w, pos, team, price, budget, owned, k, bench_w, hits, ft_value)
            assert s.sum() == 15 and x.sum() == 11 and price[s].sum() <= budget + 1e-6 and x[cap]
            xi = np.flatnonzero(x)
            vice = xi[np.argsort(-xp[xi, 0], kind="stable")][1] if xi[np.argmax(xp[xi, 0])] == cap else xi[np.argmax(xp[xi, 0])]
            b = np.flatnonzero(s & ~x)
            bench = [*b[pos[b] != 0][np.argsort(-xp[b[pos[b] != 0], 0], kind="stable")], *b[pos[b] == 0]]
            tot, raw, sub, bonus = score(xi, [int(z) for z in bench], cap, int(vice), y, mins, pos)
            moved = int((s & ~owned).sum()) if (state and mode == "season") else 0
            paid = max(0, moved - k) if k < 15 else 0
            ft = min((5 if SEASONS[si] >= "2024-25" else 2) if bank else 1, max(k - moved, 0) + 1) if k < 15 else 1
            extra = []
            for cs in (caps or {}).values():  # the same XI, another captain: best score, vice the second best
                v = np.full(n, -np.inf); v[inv[E["h"][j] == 1]] = cs[j][E["h"][j] == 1]
                o2 = xi[np.argsort(-v[xi], kind="stable")]
                extra.append(float(y[o2[0]]) if mins[o2[0]] > 0 else (float(y[o2[1]]) if mins[o2[1]] > 0 else 0.0))
            for yd in (yards or {}).values():
                v = np.zeros(n); v[inv[E["h"][j] == 1]] = yd[j][E["h"][j] == 1]
                extra.append(float(v[xi].sum() + v[cap]))
            state = {"squad": set(U[s].tolist()), "bank": budget - price[s].sum(), "ft": ft,
                     "meta": {int(p): info[int(p)] for p in U[s].tolist()}}
            out.append((si, g, tot - 4 * paid, raw, sub, bonus, float(xp[xi, 0].sum() + xp[cap, 0]), moved,
                        float(y[b].sum()), float((mins[xi] <= 0).sum()), paid, float(xp[b, 0].sum()),
                        float(xp[cap, 0]), *extra))
        return np.array(out)


def humans() -> dict:
    """Average manager score per gameweek (chips and hits included), from the season-end fplcache snapshot."""
    out = {}
    for s in ("2022-23", "2023-24", "2024-25"):
        path = R.SNAP_DIR / s / "season_end.json.xz"
        try:
            ev = json.loads(lzma.open(path).read())["events"]
            out[s] = {int(e["id"]): (e["average_entry_score"], e["highest_score"]) for e in ev}
        except (OSError, KeyError):
            out[s] = {}
    return out


def summary(name, o, base=None):
    r = {"per_gw": float(o[:, 2].mean()), "raw_xi": float(o[:, 3].mean()), "autosub": float(o[:, 4].mean()),
         "captain": float(o[:, 5].mean()), "predicted": float(o[:, 6].mean()), "transfers": float(o[:, 7].mean()),
         "bench_pts": float(o[:, 8].mean()), "xi_no_shows": float(o[:, 9].mean()), "hits": float(o[:, 10].mean()),
         "season_totals": {SEASONS[int(s)]: float(o[o[:, 0] == s, 2].sum()) for s in np.unique(o[:, 0])}}
    line = (f"  {name:26s} {r['per_gw']:6.2f}/GW  XI {r['raw_xi']:5.2f} sub {r['autosub']:4.2f} cap {r['captain']:4.2f}"
            f"  pred {r['predicted']:5.1f}  no-shows {r['xi_no_shows']:.2f} moves {r['transfers']:.2f} hits {r['hits']:.2f}  seasons "
            + " ".join(f"{v:.0f}" for v in r["season_totals"].values()))
    if base is not None:
        dlt = o[:, 2] - base[:, 2]
        r["vs_base"], r["vs_base_se"] = float(dlt.mean()), float(dlt.std(ddof=1) / len(dlt) ** 0.5)
        line += f"  vs base {r['vs_base']:+.2f} (SE {r['vs_base_se']:.2f})"
        r["predicted_vs_base"] = float((o[:, 6] - 4 * o[:, 10] - base[:, 6] + 4 * base[:, 10]).mean())
        line += f"  model-expected net of hits {r['predicted_vs_base']:+.2f}"
    print(line, flush=True)
    return r


def main() -> None:
    exp = sys.argv[1] if len(sys.argv) > 1 else "policies"
    _score_selftest()
    t0 = time.time()
    S = Sim(6 if exp == "horizon" else 3)
    L, E = S.L, S.L.E
    y = E["y"]
    base = L.run(R.BASE, L.std(R.BASE))
    res: dict = {"experiment": exp, "note": "exploratory; dev cutoffs; holdout not scored or read"}
    hum = humans()
    ref = {s: (sum(v[g][0] for g in range(6, 39) if g in v), sum(v[g][1] for g in range(6, 39) if g in v))
           for s, v in hum.items()}
    res["humans_gw6_38"] = {s: {"average_manager": a, "sum_of_weekly_highest": b} for s, (a, b) in ref.items()}
    print("average manager GW6-38 (chips, hits in):", {s: a for s, (a, _) in ref.items()},
          "per GW", {s: round(a / 33, 2) for s, (a, _) in ref.items()}, flush=True)
    if exp == "policies":
        _, ep, _ = R.snap_cols(L.h.f, E["q"])
        P = {"base": base,
             "flags": L.run(AV, L.matched(AV)),
             "form_only": L.run(["pts_ew12"], L.std(["pts_ew12"])),
             "fpl_ep_next": S.rowmean(ep),
             "crowd_ownership": S.rowmean(L.h.X(["mn_logsel"], E)[:, 0]),
             "oracle_who_plays": base * (E["ymin"] > 0),
             "hindsight": y.astype(float)}
        for mode in ("freehit", "season"):
            print(mode, flush=True)
            runs = {k: S.play(v, mode) for k, v in P.items()}
            res[mode] = {k: summary(k, o, runs["base"]) for k, o in runs.items()}
    elif exp == "rules":
        RS = {"1 FT, no bank, no hits": {}, "bank": {"bank": True}, "bank + hits": {"bank": True, "hits": True},
              "bank + hits, ft_value 1": {"bank": True, "hits": True, "ft_value": 1.0},
              "bank + hits, ft_value 2": {"bank": True, "hits": True, "ft_value": 2.0},
              "bank, ft_value 1": {"bank": True, "ft_value": 1.0}, "bank, ft_value 2": {"bank": True, "ft_value": 2.0}}
        runs = {k: S.play(base, "season", **kw) for k, kw in RS.items()}
        res["base"] = {k: summary(k, o, runs["1 FT, no bank, no hits"]) for k, o in runs.items()}
    elif exp == "noise":
        # Path noise: the same policy from 8 start weeks; compared on the gameweeks every path plays (GW13-38).
        P = {"base": base, "flags": L.run(AV, L.matched(AV)), "form_only": L.run(["pts_ew12"], L.std(["pts_ew12"]))}
        per = {}
        for k, v in P.items():
            runs = [S.play(v, "season", bank=True, start=st) for st in range(8)]
            per[k] = np.array([o[o[:, 1] >= 13, 2].mean() for o in runs])
            print(f"  {k:12s} per GW by start week: " + " ".join(f"{x:.2f}" for x in per[k])
                  + f"  mean {per[k].mean():.2f} sd across paths {per[k].std(ddof=1):.2f}", flush=True)
        res["per_gw_gw13_38_by_start"] = {k: v.tolist() for k, v in per.items()}
        res["mean"] = {k: float(v.mean()) for k, v in per.items()}
        res["sd_across_paths"] = {k: float(v.std(ddof=1)) for k, v in per.items()}
    elif exp == "captain":
        _, ep, _ = R.snap_cols(L.h.f, E["q"])
        C = {"flags": L.run(AV, L.matched(AV)), "lgbm": L.run(R.BASE, L.std(R.BASE), lgbm=True),
             "form_pts_ew12": S.rowmean(L.h.X(["pts_ew12"], E)[:, 0]), "ts_xp": S.rowmean(L.h.X(["ts_xp"], E)[:, 0]),
             "crowd_ownership": S.rowmean(L.h.X(["mn_logsel"], E)[:, 0]), "price": S.price.astype(float),
             "fpl_ep_next": S.rowmean(ep), "hindsight": y.astype(float)}
        C["ridge+lgbm"] = (base + C["lgbm"]) / 2
        for mode in ("freehit", "season"):
            o = S.play(base, mode, bank=True, caps=C)
            print(mode, f"captain bonus per GW: model xP {o[:, 5].mean():.2f}", flush=True)
            res[mode] = {"model_xp": float(o[:, 5].mean())}
            for i, k in enumerate(C):
                dlt = o[:, 13 + i] - o[:, 5]
                res[mode][k] = {"bonus": float(o[:, 13 + i].mean()), "vs_model": float(dlt.mean()),
                                "se": float(dlt.std(ddof=1) / len(dlt) ** 0.5)}
                print(f"  {k:16s} {res[mode][k]['bonus']:5.2f}  vs model xP {dlt.mean():+.2f} (SE {res[mode][k]['se']:.2f})", flush=True)
    elif exp == "yard":
        # Each policy's picks valued by one common forecast (not by its own): no outcome noise, but it favours
        # policies close to the yardstick. Two yardsticks to show how much that matters.
        _, ep, _ = R.snap_cols(L.h.f, E["q"])
        Y = {"flags": L.run(AV, L.matched(AV)), "base": base}
        P = {"base": base, "per_horizon": L.run(R.BASE, L.matched(R.BASE)), "flags": Y["flags"],
             "form_only": L.run(["pts_ew12"], L.std(["pts_ew12"])), "fpl_ep_next": S.rowmean(ep),
             "crowd_ownership": S.rowmean(L.h.X(["mn_logsel"], E)[:, 0])}
        for k, v in P.items():
            o = S.play(v, "season", bank=True, yards=Y)
            res[k] = {"realised": float(o[:, 2].mean()), "valued_by_flags": float(o[:, 13].mean()),
                      "valued_by_base": float(o[:, 14].mean())}
            print(f"  {k:16s} realised {res[k]['realised']:.2f}/GW  valued by flags model {res[k]['valued_by_flags']:.2f}"
                  f"  by base model {res[k]['valued_by_base']:.2f}", flush=True)
    elif exp == "chips":
        # Napkin: each chip once a season, played in the week the model expects most from it. Chips do not interact
        # here. Free Hit = that week's fresh squad instead of the season squad; the season path is unchanged.
        s_, f_ = S.play(base, "season", bank=True), S.play(base, "freehit")
        gain = {"triple_captain": (s_[:, 12], s_[:, 5]), "bench_boost": (s_[:, 11], s_[:, 8]),
                "free_hit": (f_[:, 6] - s_[:, 6], f_[:, 2] - s_[:, 2])}
        for k, (ev, real) in gain.items():
            rows = {}
            for si in np.unique(s_[:, 0]):
                m = np.flatnonzero(s_[:, 0] == si)
                i = m[np.argmax(ev[m])]
                rows[SEASONS[int(si)]] = {"gw": int(s_[i, 1]), "expected": float(ev[i]), "realised": float(real[i]),
                                          "average_week_realised": float(real[m].mean()),
                                          "best_week_realised": float(real[m].max())}
            res[k] = rows
            print(f"  {k:15s} " + "  ".join(f"{s} GW{r['gw']} exp {r['expected']:.1f} got {r['realised']:.0f} "
                  f"(avg week {r['average_week_realised']:.1f}, best {r['best_week_realised']:.0f})" for s, r in rows.items()), flush=True)
    elif exp == "bench":
        flags = L.run(AV, L.matched(AV))
        for nm, pred in (("base", base), ("flags", flags)):
            runs = {bw: S.play(pred, "season", bank=True, bench_w=bw) for bw in (0.0, 0.1, 0.25, 0.4)}
            print(nm, flush=True)
            res[nm] = {str(bw): summary(f"bench weight {bw}", o, runs[0.1]) for bw, o in runs.items()}
    elif exp == "horizon":
        W = {"h1": [1, 0, 0, 0, 0, 0], "h2": [1, 1, 0, 0, 0, 0], "h3": [1, 1, 1, 0, 0, 0], "h6": [1] * 6,
             "h6_decay_0.84": [0.84 ** i for i in range(6)], "h3_decay_0.84": [1, 0.84, 0.84 ** 2, 0, 0, 0]}
        per_h = L.run(R.BASE, L.matched(R.BASE, horizons=tuple(range(1, 7))))
        for nm, pred in (("base", base), ("per_horizon", per_h), ("hindsight", y.astype(float))):
            runs = {k: S.play(pred, "season", bank=True, w=w) for k, w in W.items()}
            print(nm, flush=True)
            res[nm] = {k: summary(k, o, runs["h3"]) for k, o in runs.items()}
    res["runtime_s"] = time.time() - t0
    pathlib.Path(__file__).with_name(f"season_sim_{exp}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"runtime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
