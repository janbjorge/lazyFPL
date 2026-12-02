"""
R3 - underlying stats. Spec frozen 2026-12-01 by the orchestrator, before the first run.
Base: the R2 winner as written in results/r2.json "winner" (R1's V1 if R2 failed). Dev cutoffs, data.py with the zero-fill fix.
New features from feat_underlying.py (shrunk per-90 rates, half-life 20 games):
  A = [u90_goals_scored_20, u90_assists_20, u90_threat_20, u90_creativity_20]
  B = [u90_influence_20, u90_bps_20, u90_bonus_20, u90_saves_20, u90_clean_sheets_20, u90_goals_conceded_20]
  X = [u90_expected_goals_20, u90_expected_assists_20, u90_expected_goals_conceded_20]
Variants (the new features are added to the points part: "features" for a ridge base, and both "features" and
  "pts_features" for a minutes_hurdle base; the minutes part stays as in the base):
  V1 = base + A;  V2 = base + A + B;  V3 = base + A + B + X.
Any learner drops columns that are all-NaN in a training window (ridge_safe behaviour); other NaNs are filled with the
  training-window mean, as before.
Decision: each variant against the base under the full adoption rule with A1 criteria, Holm over the 3. Among passing
  variants V1 by default; V2 replaces V1, then V3 replaces V2, only if it beats the smaller one under the full rule
  (single comparisons). None passes: R3 fails.
Also report: as-of check of A, B and X; per-position calibration; the OpenFPL category RMSEs; and the mean of V3's
  predictions on dev rows where X is NaN vs where it is not.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import feat_underlying  # noqa: E402, F401  registers u90_* and the ridge_safe learner
import minutes  # noqa: E402, F401  registers mn_* (the R2 winner's minutes features)
from evaluate import (RESULTS, YARDSTICKS, Harness, check_asof, cutoffs, dm, holm, print_table,  # noqa: E402
                      report_metrics, write_results)
from r1 import calib_by_pos, criteria  # noqa: E402  criteria: PROTOCOL section 5 with A1's relative 4-5

A = ["u90_goals_scored_20", "u90_assists_20", "u90_threat_20", "u90_creativity_20"]
B = ["u90_influence_20", "u90_bps_20", "u90_bonus_20", "u90_saves_20", "u90_clean_sheets_20", "u90_goals_conceded_20"]
X = ["u90_expected_goals_20", "u90_expected_assists_20", "u90_expected_goals_conceded_20"]
R2 = json.loads((RESULTS / "r2.json").read_text())
BASE = R2["winner"]["spec"]
# shortcut: only a ridge base is built (R2's winner is ridge); a minutes_hurdle base would need pts_features and a
# hurdle learner that drops all-NaN columns.
assert BASE["learner"] == "ridge", BASE


def variant(extra: list[str]) -> dict:
    return {**BASE, "features": [*BASE["features"], *extra], "learner": "ridge_safe"}


SPECS = {
    "B0": {"features": ["pts_last10"], "learner": "last10"},  # yardstick only (PROTOCOL section 4)
    "base": variant([]),  # the R2 winner, re-run with ridge_safe so that only the features differ
    "V1": variant(A),
    "V2": variant(A + B),
    "V3": variant(A + B + X),
}
VARIANTS = ["V1", "V2", "V3"]
NESTED = [("V2", "V1"), ("V3", "V2")]


def main() -> None:
    t0 = time.time()
    h = Harness()
    cuts = cutoffs(h.d, "dev")
    E = h.eval_rows(cuts)
    runs = {name: h.run(spec, E) for name, spec in SPECS.items()}
    P = {name: r["pred"] for name, r in runs.items()}
    Mx = {name: report_metrics(E, p) for name, p in P.items()}
    calib = {name: calib_by_pos(E, p) for name, p in P.items()}
    asof = [check_asof(h, A + B + X, cuts[i]) for i in (0, len(cuts) // 2, len(cuts) - 1)]
    r2_mse = R2["metrics_dev"][R2["winner"]["name"]]["mse"]
    repro = {"r2_winner": R2["winner"]["name"], "r2_mse": r2_mse, "r3_base_mse": Mx["base"]["mse"],
             "abs_diff": abs(Mx["base"]["mse"] - r2_mse)}

    # X is NaN until a position has a known xG before the query time (2022-23 GW16, zero-fill fix)
    xq = np.isnan(h.X(X, E)).any(1)
    xnan = np.bincount(E["q"]["row"], xq, minlength=len(E["y"])) > 0
    xtr = np.isnan(h.X(X)[h.train_ok])
    ttr = h.tq["t"][h.train_ok]
    dropped = [ci for ci, c in enumerate(cuts) if xtr[ttr < c[2]].all(0).any()]
    x_split = {"cutoffs_with_X_all_nan_in_training": len(dropped),
               "those_cutoffs": [[c[0], c[1]] for c in (cuts[i] for i in dropped)]}
    for key, sel in (("X_nan", xnan), ("X_known", ~xnan)):
        x_split[key] = {"rows": int(sel.sum()), "cutoffs": int(len(np.unique(E["cut"][sel]))),
                        "mean_actual": float(E["y"][sel].mean()),
                        **{f"mean_pred_{n}": float(P[n][sel].mean()) for n in ("base", "V2", "V3")},
                        **{f"mse_{n}": float(((P[n][sel] - E["y"][sel]) ** 2).mean()) for n in ("base", "V2", "V3")}}

    dms = {v: dm(E, P["base"], P[v]) for v in VARIANTS}
    padj = holm([dms[v]["p_one_sided"] for v in VARIANTS])
    vs_base = {v: {"dm": dms[v], "p_holm": pa, "criteria": criteria(Mx["base"], Mx[v], pa)}
               for v, pa in zip(VARIANTS, padj)}
    passing = [v for v in VARIANTS if vs_base[v]["criteria"]["adopt_A1"]]
    nested = {}
    for a, b in NESTED:  # single comparisons: raw one-sided p
        r = dm(E, P[b], P[a])
        nested[f"{a}_vs_{b}"] = {"dm": r, "criteria": criteria(Mx[b], Mx[a], r["p_one_sided"])}
    winner, steps = (passing[0] if passing else "base"), []
    for a, b in NESTED:
        beats = bool(nested[f"{a}_vs_{b}"]["criteria"]["adopt_A1"])
        if winner == b and a in passing and beats:
            winner = a
        steps.append({"change": a, "smaller": b, "change_passes_vs_base": a in passing, "beats_smaller_A1": beats,
                      "winner_after": winner})
    decision = {"passing_vs_base": passing, "steps": steps, "winner": winner,
                "outcome": "R3 fails: base stays" if winner == "base" else f"{winner} replaces the base"}

    runtime = time.time() - t0
    fitinfo = {name: {k: v for k, v in r.items() if k != "pred"} for name, r in runs.items()}
    path = write_results("r3", {
        "rung": "R3", "runtime_s": runtime, "specs": SPECS, "dev_cutoffs": len(cuts), "eval_rows": int(len(E["y"])),
        "zero_filled": {f"{s} GW{g} {c}": n for (s, g, c), n in sorted(h.d.zero_filled.items())},
        "base_reproduces_r2": repro, "asof_checks": asof, "fit": fitinfo, "metrics_dev": Mx,
        "calibration_h1_by_position": calib, "vs_base": vs_base, "nested": nested, "decision": decision,
        "v3_pred_by_x_nan": x_split, "winner": {"name": winner, "spec": SPECS[winner]}, "yardsticks": YARDSTICKS})

    print(f"dev cutoffs {len(cuts)}, eval rows {len(E['y'])}")
    print(f"base reproduces R2 {repro}")
    for a in asof:
        print(f"as-of {a['cutoff']} ({len(a['features'])} features): train_mask {a['train_mask_same']} "
              f"train_feat {a['train_features_same']} pop {a['eval_population_same']} "
              f"eval_feat {a['eval_features_same']} pass={a['pass']}")
    print(f"fit {fitinfo}")
    print_table(Mx)
    for name, m in Mx.items():
        print(f"{name}: pearson_h1 {m['pearson_h1']:.4f} mean_pred {m['mean_pred']:.3f} mean_actual "
              f"{m['mean_actual']:.3f} rmse_cat {m['rmse_category_h1']} n_cat {m['n_category_h1']}")
    for name, c in calib.items():
        print(f"calib h1 {name}: " + "  ".join(f"{k} slope {v['slope']:.3f} pred {v['mean_pred']:.3f} "
                                                f"act {v['mean_actual']:.3f}" for k, v in c.items()))
    for v, r in vs_base.items():
        c = r["criteria"]
        print(f"{v} vs base: dMSE {-r['dm']['mean_diff']:+.4f} ({c['mse_change_pct']:+.3f}%) SE {r['dm']['se']:.4f} "
              f"p {r['dm']['p_one_sided']:.3g} p_holm {r['p_holm']:.3g}; criteria "
              + str({k: c[k] for k in c if k[0].isdigit()}) + f" adopt_A1={c['adopt_A1']}")
        print(f"   slope_dev_growth {c['slope_dev_growth']} abs_bias_growth {c['abs_bias_growth']:+.4f} "
              f"spearman3_change {c['spearman3_change']:+.4f} capture_change_pt {c['capture_change_pt']:+.2f}")
    for key, r in nested.items():
        c = r["criteria"]
        print(f"nested {key}: dMSE {-r['dm']['mean_diff']:+.4f} ({c['mse_change_pct']:+.3f}%) SE {r['dm']['se']:.4f} "
              f"p {r['dm']['p_one_sided']:.3g}; criteria " + str({k: c[k] for k in c if k[0].isdigit()})
              + f" adopt_A1={c['adopt_A1']}")
    print(f"V3 by X NaN: {x_split}")
    print(f"decision {decision}")
    print(f"runtime {runtime:.1f}s -> {path}")


if __name__ == "__main__":
    main()
