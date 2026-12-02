"""
R5 - learner. Spec frozen 2026-12-01 by the orchestrator, before the first run.
Base: the R4 winner, results/r4.json "winner" (ridge lambda=1 on the R2 base features + ts_xp). Dev cutoffs.
Variants, with exactly the base's features:
  V1 ridge_pos lambda=1 (one ridge per position).
  V2 lgbm with the learners.py defaults (num_leaves 7, learning_rate 0.03, n_estimators 300, min_child_samples 300,
     subsample 0.8, colsample 0.8, reg_lambda 1, seed 0, num_threads 4).
  V3 lgbm_pos with the same defaults.
Decision: each variant against the base under the full adoption rule with A1 criteria, Holm over the 3. The LightGBM
  variants (V2, V3) also need an MSE drop of at least 1% against the base, to justify the dependency (PROTOCOL section 6).
  The order by parts is V1 < V2 < V3. A variant with more parts wins only if it beats every passing variant with fewer
  parts under the full rule. None passes: R5 fails (the first failure after R4 passed), and the base stays.
Also report: runtime per variant, and determinism (a second V2 fit at one cutoff gives identical predictions).
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import learners  # noqa: E402  registers lgbm, lgbm_pos, ridge_pos
import minutes  # noqa: E402, F401  registers mn_*
import team_share  # noqa: E402, F401  registers ts_*
from evaluate import (RESULTS, YARDSTICKS, Harness, cutoffs, dm, holm, print_table, report_metrics,  # noqa: E402
                      write_results)
from r1 import calib_by_pos, criteria  # noqa: E402  criteria: PROTOCOL section 5 with A1's relative 4-5

FROZEN_LGBM = {"num_leaves": 7, "learning_rate": 0.03, "n_estimators": 300, "min_child_samples": 300, "subsample": 0.8,
               "colsample": 0.8, "reg_lambda": 1.0, "seed": 0, "num_threads": 4}
assert learners.LGBM == FROZEN_LGBM, "learners.py defaults differ from the frozen R5 spec"
R4 = json.loads((RESULTS / "r4.json").read_text())
BASE = R4["winner"]["spec"]
SPECS = {
    "B0": {"features": ["pts_last10"], "learner": "last10"},  # yardstick only (PROTOCOL section 4)
    "base": BASE,
    "V1": {"features": BASE["features"], "learner": "ridge_pos", "lam": 1.0},
    "V2": {"features": BASE["features"], "learner": "lgbm"},  # learners.LGBM defaults
    "V3": {"features": BASE["features"], "learner": "lgbm_pos"},
}
VARIANTS = ["V1", "V2", "V3"]
LGBM_VARIANTS = {"V2", "V3"}  # need an MSE drop >= 1% against the base (PROTOCOL section 6)
PAIRS = [("V2", "V1"), ("V3", "V1"), ("V3", "V2")]  # (more parts, fewer parts)


def main() -> None:
    t0 = time.time()
    h = Harness()
    cuts = cutoffs(h.d, "dev")
    E = h.eval_rows(cuts)
    t = time.perf_counter()
    h.X(BASE["features"]), h.X(BASE["features"], E)  # feature cache first, so runtimes are the learners'
    feature_s = time.perf_counter() - t
    runs, secs = {}, {}
    for name, spec in SPECS.items():
        t = time.perf_counter()
        runs[name] = h.run(spec, E)
        secs[name] = time.perf_counter() - t
    P = {name: r["pred"] for name, r in runs.items()}
    Mx = {name: report_metrics(E, p) for name, p in P.items()}
    calib = {name: calib_by_pos(E, p) for name, p in P.items()}
    r4_mse = R4["metrics_dev"][R4["winner"]["name"]]["mse"]
    repro = {"r4_winner": R4["winner"]["name"], "r4_mse": r4_mse, "r5_base_mse": Mx["base"]["mse"],
             "abs_diff": abs(Mx["base"]["mse"] - r4_mse)}

    k = len(cuts) // 2  # determinism: V2 fitted twice more at one cutoff
    E1 = h.eval_rows([cuts[k]])
    a, b = h.run(SPECS["V2"], E1)["pred"], h.run(SPECS["V2"], E1)["pred"]
    determinism = {"cutoff": [int(cuts[k][0]), int(cuts[k][1])], "rows": int(len(a)),
                   "second_fit_identical": bool(np.array_equal(a, b)),
                   "same_as_main_run": bool(np.array_equal(a, P["V2"][E["cut"] == k]))}

    dms = {v: dm(E, P["base"], P[v]) for v in VARIANTS}
    padj = holm([dms[v]["p_one_sided"] for v in VARIANTS])
    vs_base = {}
    for v, pa in zip(VARIANTS, padj):
        c = criteria(Mx["base"], Mx[v], pa)
        if v in LGBM_VARIANTS:
            c["lgbm_mse_drop_ge_1pct"] = c["mse_change_pct"] <= -1.0
        vs_base[v] = {"dm": dms[v], "p_holm": pa, "criteria": c,
                      "pass": bool(c["adopt_A1"] and c.get("lgbm_mse_drop_ge_1pct", True))}
    passing = [v for v in VARIANTS if vs_base[v]["pass"]]
    nested = {}
    for a_, b_ in PAIRS:  # single comparisons: raw one-sided p
        r = dm(E, P[b_], P[a_])
        nested[f"{a_}_vs_{b_}"] = {"dm": r, "criteria": criteria(Mx[b_], Mx[a_], r["p_one_sided"])}
    winner, steps = (passing[0] if passing else "base"), []
    for v in passing[1:]:
        beats = {u: bool(nested[f"{v}_vs_{u}"]["criteria"]["adopt_A1"]) for u in passing[:passing.index(v)]}
        if all(beats.values()):
            winner = v
        steps.append({"variant": v, "beats_every_smaller_passing": beats, "winner_after": winner})
    outcome = (f"{winner} replaces the base" if winner != "base" else
               "R5 fails: base stays (the first failure after R4 passed)")
    decision = {"passing_vs_base": passing, "steps": steps, "winner": winner, "outcome": outcome}

    runtime = time.time() - t0
    fitinfo = {name: {**{k_: v for k_, v in r.items() if k_ != "pred"}, "runtime_s": secs[name]}
               for name, r in runs.items()}
    path = write_results("r5", {
        "rung": "R5", "runtime_s": runtime, "feature_build_s": feature_s, "specs": SPECS, "lgbm_params": learners.LGBM,
        "dev_cutoffs": len(cuts), "eval_rows": int(len(E["y"])), "base_reproduces_r4": repro,
        "determinism_V2": determinism, "fit": fitinfo, "metrics_dev": Mx, "calibration_h1_by_position": calib,
        "vs_base": vs_base, "nested": nested, "decision": decision,
        "winner": {"name": winner, "spec": SPECS[winner]}, "yardsticks": YARDSTICKS})

    print(f"dev cutoffs {len(cuts)}, eval rows {len(E['y'])}")
    print(f"base reproduces R4 {repro}")
    print(f"determinism V2 {determinism}")
    print(f"feature build {feature_s:.1f}s; runtime per model " + ", ".join(f"{k_} {s:.1f}s" for k_, s in secs.items()))
    print(f"fit {fitinfo}")
    print_table(Mx)
    for name, m in Mx.items():
        print(f"{name}: pearson_h1 {m['pearson_h1']:.4f} mean_pred {m['mean_pred']:.3f} mean_actual "
              f"{m['mean_actual']:.3f} captain {m['captain_mean_pts']:.3f} rmse_cat {m['rmse_category_h1']} "
              f"n_cat {m['n_category_h1']}")
    for name, c in calib.items():
        print(f"calib h1 {name}: " + "  ".join(f"{k_} slope {v['slope']:.3f} pred {v['mean_pred']:.3f} "
                                                f"act {v['mean_actual']:.3f}" for k_, v in c.items()))
    for v, r in vs_base.items():
        c = r["criteria"]
        print(f"{v} vs base: dMSE {-r['dm']['mean_diff']:+.4f} ({c['mse_change_pct']:+.3f}%) SE {r['dm']['se']:.4f} "
              f"p {r['dm']['p_one_sided']:.3g} p_holm {r['p_holm']:.3g}; criteria "
              + str({k_: c[k_] for k_ in c if k_[0].isdigit() or k_.startswith("lgbm")})
              + f" adopt_A1={c['adopt_A1']} pass={r['pass']}")
        print(f"   slope_dev_growth {c['slope_dev_growth']} abs_bias_growth {c['abs_bias_growth']:+.4f} "
              f"spearman3_change {c['spearman3_change']:+.4f} capture_change_pt {c['capture_change_pt']:+.2f}")
    for key, r in nested.items():
        c = r["criteria"]
        print(f"nested {key}: dMSE {-r['dm']['mean_diff']:+.4f} ({c['mse_change_pct']:+.3f}%) SE {r['dm']['se']:.4f} "
              f"p {r['dm']['p_one_sided']:.3g}; criteria " + str({k_: c[k_] for k_ in c if k_[0].isdigit()})
              + f" adopt_A1={c['adopt_A1']}")
    print(f"decision {decision}")
    print(f"runtime {runtime:.1f}s -> {path}")


if __name__ == "__main__":
    main()
