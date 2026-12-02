"""R5 build check, not a rung and not dev: the R5 learners on a pseudo walk-forward over 2021-22 GW6-38.

2021-22 is a training-only season (PROTOCOL.md section 1): each cutoff trains on every row before its deadline
(2020-21 and the earlier 2021-22 rows) and scores the protocol's eval rows. No dev or holdout cutoff is touched.
Reports:
  1. synthetic self-tests: per-position routing, NaN columns (all-NaN, all-NaN in one position, scattered), and a
     non-linear signal LightGBM must find;
  2. determinism: the same seed gives identical predictions (synthetic, and a full walk-forward run repeated);
  3. the walk-forward table: ridge, ridge_pos, three LightGBM settings and lgbm_pos on the R2 winner's features
     (V1: base + minutes features M), with MSE, Spearman3, capture, slope per position, top-decile bias, runtime,
     and an informative DM against ridge (33 cutoffs, no Holm: this is not a rung);
  4. fit time at the dev window sizes (30801 and 75042 training rows, results/r2.json), on rows resampled from
     2020-21 and 2021-22, to estimate one full dev run (98 cutoffs) without touching dev.
Run: uv run --no-project --with numpy --with lightgbm python -I research/harness/learners_check.py
"""

from __future__ import annotations

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import learners  # noqa: E402  registers lgbm, lgbm_pos, ridge_pos
import minutes  # noqa: E402, F401  registers mn_*
from data import POSITIONS, SEASONS  # noqa: E402
from evaluate import LEARNERS, Harness, dm, print_table, report_metrics  # noqa: E402
from r1 import calib_by_pos  # noqa: E402

POS = ["pos_GKP", "pos_DEF", "pos_MID", "pos_FWD"]
BASEF = ["pts_ew12", "min_ew1", "home", "team_gf_10", "team_ga_10", "opp_gf_10", "opp_ga_10", *POS]
M = ["min_ew3", "mn_app5", "mn_start5", "mn_long5", "mn_since", "mn_seas", "mn_value", "mn_logsel", "mn_ppa12"]
FEATS = [*BASEF, *M]
# The first run had num_leaves 31, learning_rate 0.05, 400 trees, min_child_samples 100: MSE +3.378% against ridge,
# and lgbm_pos with MID +1.824%. Lower capacity was better, so TINY replaced it; SMALL won and became learners.LGBM.
# Tuning on 2021-22 is inside every dev training window.
TINY = {"num_leaves": 4, "learning_rate": 0.03, "n_estimators": 300, "min_child_samples": 1000}
MID = {"num_leaves": 15, "learning_rate": 0.03, "n_estimators": 300, "min_child_samples": 200}
SPECS = {
    "ridge": {"learner": "ridge", "features": FEATS, "lam": 1.0},  # R2's V1, the current best
    "ridge_pos": {"learner": "ridge_pos", "features": FEATS, "lam": 1.0},
    "lgbm_tiny": {"learner": "lgbm", "features": FEATS, **TINY},
    "lgbm": {"learner": "lgbm", "features": FEATS},  # learners.LGBM defaults: num_leaves 7, min_child_samples 300
    "lgbm_mid": {"learner": "lgbm", "features": FEATS, **MID},
    "lgbm_pos": {"learner": "lgbm_pos", "features": FEATS},
}
DEV_CUTOFFS, DEV_TRAIN = 98, (30801, 75042)  # results/r2.json: dev_cutoffs, fit.n_train_min / n_train_max


def fp(name, X, y, spec):
    fit, predict = LEARNERS[name]
    return predict(fit(X, y, spec), X)


def selftest() -> None:
    rng = np.random.default_rng(0)
    n = 20_000
    names = ["x", "z", "nan_all", "nan_gkp", *POS]
    g = rng.integers(0, 4, n)
    x, z = rng.normal(size=n), rng.uniform(-3, 3, n)
    slope = np.array([0.0, 1.0, 2.0, 3.0])[g]
    y = 1.0 + slope * x + np.sin(2 * z) + rng.normal(scale=0.3, size=n)
    X = np.column_stack([x, z, np.full(n, np.nan), np.where(g == 0, np.nan, z), np.eye(4)[g]])
    X[rng.random(n) < 0.05, 0] = np.nan  # scattered NaN
    ok = ~np.isnan(X[:, 0])
    spec = {"features": names, "lam": 1.0}
    mse = {k: float(((fp(k, X, y, spec) - y)[ok] ** 2).mean()) for k in ("ridge_pos", "lgbm", "lgbm_pos")}
    pooled = learners._ridge_nan_fit(X, y, spec)  # evaluate's ridge returns NaN with an all-NaN column
    mse["ridge"] = float(((learners._ridge_predict(pooled, X) - y)[ok] ** 2).mean())
    assert all(np.isfinite(fp(k, X, y, spec)).all() for k in ("ridge_pos", "lgbm", "lgbm_pos"))
    m = LEARNERS["ridge_pos"][0](X, y, spec)
    b = np.array([m["models"][k]["w"][1] / m["models"][k]["sd"][0] for k in range(4)])  # slope on x, raw scale
    assert np.allclose(b, [0, 1, 2, 3], atol=0.05), b
    assert mse["ridge_pos"] < 0.7 * mse["ridge"], mse  # per-position slopes matter
    assert mse["lgbm_pos"] < mse["ridge_pos"], mse  # sin(2z) is non-linear
    with np.errstate(all="ignore"):
        bad = np.column_stack([x, np.zeros((n, 4))])
        for k in ("ridge_pos", "lgbm_pos"):
            try:
                LEARNERS[k][0](bad, y, {"features": ["x", *POS]})
                raise AssertionError(f"{k} accepted rows without a position")
            except ValueError:
                pass
    a = fp("lgbm", X, y, spec)
    same = np.array_equal(a, fp("lgbm", X, y, spec)) and np.array_equal(fp("lgbm_pos", X, y, spec),
                                                                        fp("lgbm_pos", X, y, spec))
    other = not np.array_equal(a, fp("lgbm", X, y, dict(spec, seed=1)))
    assert same and other
    print(f"selftest ok: in-sample MSE {({k: round(v, 3) for k, v in mse.items()})}, ridge_pos slopes "
          f"{b.round(3).tolist()}, same seed identical {same}, seed 1 differs {other}")


def fit_timing(h: Harness) -> dict:
    """Seconds per fit at the dev window sizes, on 2020-21 and 2021-22 rows resampled with replacement."""
    rng = np.random.default_rng(0)
    pool = np.flatnonzero(h.train_ok & (h.d.r["season"] <= SEASONS.index("2021-22")))
    X, y = h.X(FEATS), h.d.r["total_points"]
    out = {}
    for name, spec in SPECS.items():
        fit = LEARNERS[spec["learner"]][0]
        ts = []
        for size in DEV_TRAIN:
            idx = rng.choice(pool, size)
            t0 = time.perf_counter()
            fit(X[idx], y[idx], spec)
            ts.append(time.perf_counter() - t0)
        out[name] = (ts, DEV_CUTOFFS * sum(ts) / 2)  # shortcut: linear in window size between the two ends
    return out


def main() -> None:
    t0 = time.time()
    selftest()
    h = Harness()
    d = h.d
    si = SEASONS.index("2021-22")
    cuts = sorted([(si, g, d.deadline[(si, g)], 38) for g in range(6, 39) if (si, g) in d.deadline],
                  key=lambda c: c[2])
    E = h.eval_rows(cuts)
    print(f"2021-22 pseudo walk-forward: cutoffs {len(cuts)}, eval rows {len(E['y'])}, features {len(FEATS)}")
    h.X(FEATS), h.X(FEATS, E)  # build the feature cache once, so runtimes are the learners'
    runs, secs = {}, {}
    for name, spec in SPECS.items():
        t = time.perf_counter()
        runs[name] = h.run(spec, E)
        secs[name] = time.perf_counter() - t
    t = time.perf_counter()
    again = h.run(SPECS["lgbm"], E)["pred"]
    print(f"determinism: lgbm walk-forward re-run identical {np.array_equal(again, runs['lgbm']['pred'])} "
          f"({time.perf_counter() - t:.1f}s)")
    P = {k: r["pred"] for k, r in runs.items()}
    Mx = {k: report_metrics(E, p) for k, p in P.items()}
    r0 = runs["ridge"]
    print(f"train rows per cutoff {r0['n_train_min']}-{r0['n_train_max']}, NaN filled train {r0['nan_filled_train']} "
          f"eval {r0['nan_filled_eval']}")
    print_table(Mx)
    base = Mx["ridge"]
    for k, m in Mx.items():
        r = dm(E, P["ridge"], P[k]) if k != "ridge" else None
        cal = calib_by_pos(E, P[k])
        print(f"{k:11s} runtime {secs[k]:5.1f}s  dMSE vs ridge {100 * (m['mse'] - base['mse']) / base['mse']:+.3f}%"
              + (f" p {r['p_one_sided']:.3g}" if r else "")
              + f"  pearson_h1 {m['pearson_h1']:.4f}  mean pred/actual {m['mean_pred']:.3f}/{m['mean_actual']:.3f}"
              + "  h1 pred/actual " + " ".join(f"{p} {cal[p]['mean_pred']:.2f}/{cal[p]['mean_actual']:.2f}"
                                               for p in POSITIONS))
    print("fit time per call at 30801 / 75042 rows, and an estimated full dev run of 98 cutoffs (fits only):")
    for k, (ts, est) in fit_timing(h).items():
        print(f"   {k:11s} {ts[0]:.2f}s / {ts[1]:.2f}s  ~{est:.0f}s")
    print(f"runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
