"""Non-dev sanity check of the R3 underlying-stat features (feat_underlying.py). Touches no dev cutoff.

1. Self-test: shrunk_rate against a brute-force loop on random training rows.
2. Prior strength k: on 2021-22 training rows with minutes > 0, MSE of the row's stat against rate x minutes/90,
   with the rate as of the row's kickoff, for k in a grid (stats known in 2021-22 only).
3. Coverage (share of non-NaN): 2021-22 training rows; for stats that start in 2022-23 or later, the training rows
   before the first dev cutoff (2022-23 GW6), and nothing else.
4. Pearson of each feature (as of the row's kickoff) with the row's points, 2021-22 training rows, by position; and the
   partial correlation given the base [pts_ew12, min_ew1, home] (OLS residuals within the position).
5. check_asof on every feature at 2021-22 GW20 and 2022-23 GW4 (targets capped at GW5, before any dev GW). The late
   stats have no real data before the first dev cutoff, so they are also checked on a copy where they are replaced by
   all-season stats (xG := threat, xA := creativity, xGC := goals_conceded, starts := minutes >= 60, DC := bps).
6. Pseudo walk-forward on 2021-22 GW6-38 (training data, not dev): the harness's ridge, base B1 without the banned
   str_* features, plus candidate sets of stats known in 2021-22. MSE change and one-sided DM p, informative only.
Run from the repo root: uv run --no-project --with numpy python -I research/harness/underlying_check.py
"""

from __future__ import annotations

import copy
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import feat_underlying as fu  # noqa: E402
import evaluate  # noqa: E402
from data import POSITIONS, SEASONS  # noqa: E402
from evaluate import Harness, check_asof, cutoffs, dm, metrics  # noqa: E402

LATE = {"expected_goals", "expected_assists", "expected_goals_conceded", "starts", "defensive_contribution"}
EARLY = [s for s in fu.PER90 + fu.PER_ROW if s not in LATE]
K_GRID = [30, 90, 180, 270, 450, 900, 1800]
BASE = ["pts_ew12", "min_ew1", "home"]
RIDGE_BASE = ["pts_ew12", "min_ew1", "home", "pos_GKP", "pos_DEF", "pos_MID", "pos_FWD"]
ATTACK = ["goals_scored", "assists", "threat", "creativity"]
DEFENCE = ["clean_sheets", "goals_conceded", "saves", "bps", "bonus"]
CANDIDATES = {
    "attack20": fu.names(ATTACK, (20,)),
    "attack5_20": fu.names(ATTACK),
    "attack20_pm": fu.names(ATTACK, (20,), per_match=True),
    "defence20": fu.names(DEFENCE, (20,)),
    "early20": fu.names(EARLY, (20,)),
    "early5_20": fu.names(EARLY),
    "ict20": fu.names(["threat", "creativity", "influence", "bps"], (20,)),
}


def selftest(h, rng):
    d, f = h.d, h.f
    rows = rng.choice(np.flatnonzero(h.train_ok & (d.r["season"] >= 2)), 40, replace=False)
    for stat, hl in (("expected_goals", 5), ("bps", 20), ("starts", 5)):
        q = {k: h.tq[k][rows] for k in ("p", "n", "t", "pos")}
        got = fu.shrunk_rate(f, stat, hl, q)
        for r, g in zip(rows, got):
            p, n, t, pos = d.pidx[r], h.tq["n"][r], d.r["kickoff"][r], d.r["pos"][r]
            x, e, known = fu._series(f, stat)
            s = m = 0.0
            for j in range(n):
                w = 0.5 ** ((n - 1 - j) / hl)
                if known[d.start[p] + j]:
                    s += w * x[d.start[p] + j]
                    m += w * e[d.start[p] + j]
            pm = known & (d.r["pos"] == pos) & (d.r["kickoff"] < t)
            prior = x[pm].sum() / e[pm].sum() if pm.any() else np.nan
            c = fu.K.get(stat, fu.K_DENSE) / 90
            want = (s + c * prior) / (m + c)
            assert (np.isnan(g) and np.isnan(want)) or abs(g - want) < 1e-6 * max(1.0, abs(want)), (stat, r, g, want)
        assert np.isfinite(got).sum() >= 20, (stat, np.isfinite(got).sum())
    print("selftest ok: shrunk_rate matches brute force on 120 rows")
    X = rng.normal(size=(200, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(size=200)
    fit, pred = fu.LEARNERS["ridge"], fu.LEARNERS["ridge_safe"]
    assert np.allclose(fit[1](fit[0](X, y, {}), X), pred[1](pred[0](X, y, {}), X))
    Xn = np.c_[X, np.full(200, np.nan)]
    assert np.allclose(pred[1](pred[0](Xn, y, {}), Xn), fit[1](fit[0](X, y, {}), X))
    print("selftest ok: ridge_safe equals ridge, and ignores an all-NaN column")


def pcorr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def resid(X, y):
    Z = np.c_[np.ones(len(X)), X]
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def main() -> None:
    t0 = time.time()
    h = Harness()
    d, f = h.d, h.f
    s21, s22 = SEASONS.index("2021-22"), SEASONS.index("2022-23")
    sel = h.train_ok & (d.r["season"] == s21)
    T0 = cutoffs(d, "dev")[0][2]  # first dev deadline: only its time is used
    pre = h.train_ok & (d.r["kickoff"] < T0)
    fu.LEARNERS = evaluate.LEARNERS
    selftest(h, np.random.default_rng(0))
    zf = {}
    for stat in sorted(fu.ZERO_FILL):
        z = fu.zero_filled(f, stat)
        for s, g in sorted(set(zip(d.r["season"][z].tolist(), d.r["gw"][z].tolist()))):
            zf.setdefault((SEASONS[s], stat), []).append(g)
    print("zero-filled gameweeks treated as unknown: " + "; ".join(f"{s} {c} GW{v}" for (s, c), v in zf.items()))

    # 2. k grid
    print(f"\n[k grid] 2021-22 training rows with minutes > 0: MSE(stat, rate x min/90) / MSE at k=270")
    q = {k: h.tq[k][sel] for k in ("p", "n", "t", "pos")}
    mins = d.r["minutes"][sel]
    play = mins > 0
    best = {}
    print(f"{'stat':16s} hl " + " ".join(f"{k:>6d}" for k in K_GRID) + "  best")
    for stat in [s for s in EARLY if s not in fu.PER_ROW]:
        y = d.r[stat][sel]
        for hl in fu.HALF_LIVES:
            mse = []
            for k in K_GRID:
                r = fu.shrunk_rate(f, stat, hl, q, k)
                ok = play & ~np.isnan(r)
                mse.append(float(((y[ok] - r[ok] * mins[ok] / 90) ** 2).mean()))
            ref = mse[K_GRID.index(270)]
            best[(stat, hl)] = K_GRID[int(np.argmin(mse))]
            print(f"{stat:16s} {hl:2d} " + " ".join(f"{m / ref:6.4f}" for m in mse) + f"  {best[(stat, hl)]}")

    # 3. coverage
    feats = fu.names() + fu.names(per_match=True)
    X = h.X(feats)
    print(f"\n[coverage] share of non-NaN rows. 2021-22 training rows: {int(sel.sum())}; training rows before the "
          f"first dev cutoff: {int(pre.sum())}, of which 2022-23: {int((pre & (d.r['season'] == s22)).sum())}")
    for j, nm in enumerate(feats):
        stat = nm.split("_", 1)[1].rsplit("_", 1)[0]
        ok = ~np.isnan(X[:, j])
        if stat in LATE:
            first = np.flatnonzero(ok & h.train_ok)
            k = first[np.argmin(d.r["kickoff"][first])] if len(first) else None
            when = f"{SEASONS[d.r['season'][k]]} GW{d.r['gw'][k]}" if k is not None else "never"
            print(f"  {nm:34s} pre-dev {ok[pre].mean():.3f}  first non-NaN training row: {when}")
        else:
            print(f"  {nm:34s} 2021-22 {ok[sel].mean():.4f}")

    # 4. correlations with the row's points, 2021-22, by position
    y = d.r["total_points"][sel]
    pos = d.r["pos"][sel]
    B = h.X(BASE)[sel]
    print("\n[pearson] feature vs the row's points (as of its kickoff), 2021-22 training rows; "
          "raw r and partial r given " + str(BASE))
    print(f"{'feature':34s} " + " ".join(f"{p:>13s}" for p in POSITIONS))
    early = [nm for nm in feats if nm.split("_", 1)[1].rsplit("_", 1)[0] not in LATE]
    ref = ["pts_ew12", "pts_ew5", "min_ew1", "min_ew5"]
    R = h.X(ref)[sel]
    for j, nm in enumerate(ref + early):
        x = R[:, j] if j < len(ref) else X[sel][:, feats.index(nm)]
        cells = []
        for pi in range(len(POSITIONS)):
            m = (pos == pi) & ~np.isnan(x) & ~np.isnan(B).any(1)
            r = pcorr(x[m], y[m])
            rp = pcorr(resid(B[m], x[m]), resid(B[m], y[m])) if nm not in BASE else float("nan")
            cells.append(f"{r:+.3f}/{rp:+.3f}")
        print(f"{nm:34s} " + " ".join(f"{c:>13s}" for c in cells))
    print("rows per position: " + ", ".join(f"{p} {int((pos == pi).sum())}" for pi, p in enumerate(POSITIONS)))

    # 5. as-of checks
    print("\n[check_asof]")
    for si, gw in ((s21, 20), (s22, 4)):
        cut = (si, gw, d.deadline[(si, gw)], 5 if si == s22 else 38)
        r = check_asof(h, feats, cut)
        print(f"  {r['cutoff']}: pass={r['pass']} rows_checked={r['rows_checked']} "
              f"train_same={r['train_features_same']} eval_same={r['eval_features_same']} "
              f"pop_same={r['eval_population_same']} ({len(r['features'])} features)")
    d2 = copy.copy(d)
    d2.r = dict(d.r)
    for late, src in (("expected_goals", "threat"), ("expected_assists", "creativity"),
                      ("expected_goals_conceded", "goals_conceded"), ("defensive_contribution", "bps")):
        d2.r[late] = d.r[src].copy()
    d2.r["starts"] = (d.r["minutes"] >= 60).astype(float)
    h2 = Harness(d2)
    lf = [nm for nm in feats if nm.split("_", 1)[1].rsplit("_", 1)[0] in LATE]
    X2 = h2.X(lf)
    r = check_asof(h2, lf, (s21, 20, d.deadline[(s21, 20)], 38))
    print(f"  late stats := all-season stats copy, {r['cutoff']}: pass={r['pass']} ({len(lf)} features, "
          f"non-NaN share of 2021-22 training rows {float((~np.isnan(X2[sel])).mean()):.3f})")

    # 6. pseudo walk-forward on 2021-22
    cuts = [(s21, g, d.deadline[(s21, g)], 38) for g in range(6, 39) if (s21, g) in d.deadline]
    E = h.eval_rows(cuts)
    base = h.run({"features": RIDGE_BASE, "learner": "ridge", "lam": 1.0}, E)["pred"]
    mb = metrics(E, base)
    print(f"\n[walk-forward 2021-22, {len(cuts)} cutoffs, {len(E['y'])} rows] base {RIDGE_BASE}: MSE {mb['mse']:.4f} "
          f"Spearman3 {mb['spearman3']:.4f} capture {mb['capture_pct']:.1f}")
    for name, extra in CANDIDATES.items():
        pred = h.run({"features": RIDGE_BASE + extra, "learner": "ridge", "lam": 1.0}, E)["pred"]
        m, t = metrics(E, pred), dm(E, base, pred)
        sl = "/".join(f"{v:.2f}" for v in m["calibration_slope_h1"].values())
        print(f"  +{name:12s} ({len(extra):2d}) dMSE {100 * (m['mse'] / mb['mse'] - 1):+.2f}% p {t['p_one_sided']:.2g} "
              f"dSpear3 {m['spearman3'] - mb['spearman3']:+.4f} dcapture {m['capture_pct'] - mb['capture_pct']:+.1f} "
              f"slope {sl} bias10 {m['top_decile_bias_h1']:+.2f}")
    print(f"\nruntime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
