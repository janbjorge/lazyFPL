"""
R1 - leak-free team ratings. Spec frozen 2026-12-01 by the orchestrator, before the first run.
Base: B1 = ridge lambda=1, features [pts_ew12, min_ew1, home, str_team, str_opp, str_diff, pos_GKP, pos_DEF, pos_MID, pos_FWD],
      all-player training (R0 Q4, PROTOCOL A4). Dev cutoffs.
Variants (ridge lambda=1, all-player training, str_* removed):
  V1 goals:      [pts_ew12, min_ew1, home, team_gf_10, team_ga_10, opp_gf_10, opp_ga_10, pos_GKP, pos_DEF, pos_MID, pos_FWD]
  V2 goals+xG:   V1 + [team_xgf_10, team_xga_10, opp_xgf_10, opp_xga_10]
  V3 V2 x pos:   V2 + the 32 products of each of the 8 rating features with each of the 4 position one-hots
Ratings: features.py team_rating (EWMA half-life 10 team matches, shrunk to the league mean goals before t, weight 3).
Decision (PROTOCOL A4, leak removal): a variant passes if the one-sided 99% upper bound of its MSE change vs B1
  is below +0.5% of B1's MSE and criteria 3 and 6 hold vs B1. Report criteria 4-5 (A1) too.
Winner: among passing variants V1 by default; V2 replaces V1, then V3 replaces V2, only if it beats the simpler one
  under the full adoption rule with A1 criteria (Holm over these 2 nested comparisons). If none passes: report and stop.
Also report: the as-of check on every new feature, and per-position calibration of every model.
"""

from __future__ import annotations

import math
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import feat_products  # noqa: E402, F401  registers x__<a>__<b>
from data import POSITIONS  # noqa: E402
from evaluate import (YARDSTICKS, Harness, check_asof, cutoffs, dm, holm, print_table,  # noqa: E402
                      report_metrics, write_results)

POS = ["pos_GKP", "pos_DEF", "pos_MID", "pos_FWD"]
GOALS = ["team_gf_10", "team_ga_10", "opp_gf_10", "opp_ga_10"]
XG = ["team_xgf_10", "team_xga_10", "opp_xgf_10", "opp_xga_10"]
PROD = [f"x__{a}__{p}" for a in [*GOALS, *XG] for p in POS]
B1F = ["pts_ew12", "min_ew1", "home", "str_team", "str_opp", "str_diff", *POS]
V1F = ["pts_ew12", "min_ew1", "home", *GOALS, *POS]
V2F = [*V1F, *XG]
V3F = [*V2F, *PROD]
SPECS = {
    "B0": {"features": ["pts_last10"], "learner": "last10"},  # yardstick only (PROTOCOL section 4)
    "B1": {"features": B1F, "learner": "ridge", "lam": 1.0},
    "V1": {"features": V1F, "learner": "ridge", "lam": 1.0},
    "V2": {"features": V2F, "learner": "ridge", "lam": 1.0},
    "V3": {"features": V3F, "learner": "ridge", "lam": 1.0},
}
VARIANTS = ["V1", "V2", "V3"]
NESTED = [("V2", "V1"), ("V3", "V2")]  # (change, simpler base)
NI_MARGIN = 0.005  # PROTOCOL A4: +0.5% of the base MSE
Z99 = statistics.NormalDist().inv_cdf(0.99)


def criteria(base: dict, new: dict, p: float | None) -> dict:
    """PROTOCOL section 5 with A1's relative criteria 4-5. p: one-sided DM p (None: criterion 1 not tested)."""
    dev = {k: abs(new["calibration_slope_h1"][k] - 1) - abs(base["calibration_slope_h1"][k] - 1) for k in POSITIONS}
    c = {
        "1_p_lt_0.01": None if p is None else p < 0.01,
        "2_mse_drop_ge_0.5pct": (base["mse"] - new["mse"]) / base["mse"] >= 0.005,
        "3_spearman_drop_le_0.01": new["spearman3"] >= base["spearman3"] - 0.01,
        "4_A1_slope_dev_growth_le_0.05": all(v <= 0.05 for v in dev.values()),
        "5_A1_abs_bias_growth_le_0.05": abs(new["top_decile_bias_h1"]) - abs(base["top_decile_bias_h1"]) <= 0.05,
        "6_capture_drop_le_1pt": new["capture_pct"] >= base["capture_pct"] - 1.0,
        "mse_change_pct": 100 * (new["mse"] - base["mse"]) / base["mse"],
        "spearman3_change": new["spearman3"] - base["spearman3"],
        "capture_change_pt": new["capture_pct"] - base["capture_pct"],
        "slope_dev_growth": dev,
        "abs_bias_growth": abs(new["top_decile_bias_h1"]) - abs(base["top_decile_bias_h1"]),
        # absolute targets: a gate before Phase 3 (A1), informative here
        "abs_gate_slope_in_0.9_1.1": all(0.9 <= s <= 1.1 for s in new["calibration_slope_h1"].values()),
        "abs_gate_bias_le_0.3": abs(new["top_decile_bias_h1"]) <= 0.3,
    }
    keys = ["1_p_lt_0.01", "2_mse_drop_ge_0.5pct", "3_spearman_drop_le_0.01", "4_A1_slope_dev_growth_le_0.05",
            "5_A1_abs_bias_growth_le_0.05", "6_capture_drop_le_1pt"]
    c["adopt_A1"] = None if p is None else all(c[k] for k in keys)
    return c


def noninferior(E, pred_base, pred_new, base: dict, new: dict) -> dict:
    """A4: one-sided 99% upper bound of the per-cutoff mean MSE change (new - base) below +0.5% of base MSE."""
    r = dm(E, pred_base, pred_new)
    change, se = -r["mean_diff"], r["se"]
    margin = NI_MARGIN * base["mse"]
    ub = change + Z99 * se
    c = criteria(base, new, None)
    p_ni = 0.5 * math.erfc((margin - change) / se / math.sqrt(2))  # H0: change >= margin
    ok = ub < margin and c["3_spearman_drop_le_0.01"] and c["6_capture_drop_le_1pt"]
    return {"dm_vs_B1": r, "mse_change": change, "mse_change_pct_of_B1": 100 * change / base["mse"],
            "upper99": ub, "upper99_pct_of_B1": 100 * ub / base["mse"], "margin": margin, "p_noninferiority": p_ni,
            "criteria_vs_B1": c, "pass": ok}


def calib_by_pos(E, pred) -> dict:
    """h=1 per position: slope (as metrics), mean prediction, mean actual."""
    m1 = E["h"] == 1
    out = {}
    for pi, name in enumerate(POSITIONS):
        j = m1 & (E["pos"] == pi)
        p, y = pred[j], E["y"][j]
        out[name] = {"rows": int(j.sum()), "slope": float(np.cov(p, y)[0, 1] / p.var(ddof=1)),
                     "mean_pred": float(p.mean()), "mean_actual": float(y.mean())}
    return out


def main() -> None:
    t0 = time.time()
    h = Harness()
    cuts = cutoffs(h.d, "dev")
    E = h.eval_rows(cuts)
    runs = {name: h.run(spec, E) for name, spec in SPECS.items()}
    P = {name: r["pred"] for name, r in runs.items()}
    M = {name: report_metrics(E, p) for name, p in P.items()}
    calib = {name: calib_by_pos(E, p) for name, p in P.items()}
    new = [*GOALS, *XG, *PROD]
    asof = [check_asof(h, new, cuts[i]) for i in (0, len(cuts) // 2, len(cuts) - 1)]

    ni = {v: noninferior(E, P["B1"], P[v], M["B1"], M[v]) for v in VARIANTS}
    dms = {f"{a}_vs_{b}": dm(E, P[b], P[a]) for a, b in NESTED}
    padj = holm([r["p_one_sided"] for r in dms.values()])
    nested = {}
    for (a, b), (key, r), pa in zip(NESTED, dms.items(), padj):
        nested[key] = {"dm": r, "p_holm": pa, "criteria": criteria(M[b], M[a], pa)}

    passing = [v for v in VARIANTS if ni[v]["pass"]]
    winner, steps = (passing[0] if passing else None), []
    for a, b in NESTED:
        beats = bool(nested[f"{a}_vs_{b}"]["criteria"]["adopt_A1"])
        if winner == b and a in passing and beats:
            winner = a
        steps.append({"change": a, "base": b, "change_passes_A4": a in passing, "beats_base_A1": beats,
                      "winner_after": winner})
    decision = {"passing_A4": passing, "steps": steps, "winner": winner,
                "note": "none passes: report and stop" if winner is None else
                ("V1 fails A4: default taken as the simplest passing variant" if "V1" not in passing else "")}

    runtime = time.time() - t0
    fit = {name: {k: v for k, v in r.items() if k != "pred"} for name, r in runs.items()}
    path = write_results("r1", {
        "rung": "R1", "runtime_s": runtime, "specs": SPECS, "dev_cutoffs": len(cuts), "eval_rows": int(len(E["y"])),
        "asof_checks": asof, "fit": fit, "metrics_dev": M, "calibration_h1_by_position": calib,
        "noninferiority_vs_B1": ni, "nested": nested, "decision": decision, "z99": Z99, "yardsticks": YARDSTICKS})

    print(f"dev cutoffs {len(cuts)}, eval rows {len(E['y'])}")
    for a in asof:
        print(f"as-of {a['cutoff']} ({len(a['features'])} new features): train_mask {a['train_mask_same']} "
              f"train_feat {a['train_features_same']} pop {a['eval_population_same']} "
              f"eval_feat {a['eval_features_same']} pass={a['pass']}")
    print(f"fit {fit}")
    print_table(M)
    for name, c in calib.items():
        print(f"calib h1 {name}: " + "  ".join(f"{k} slope {v['slope']:.3f} pred {v['mean_pred']:.3f} "
                                                f"act {v['mean_actual']:.3f}" for k, v in c.items()))
    for v, r in ni.items():
        c = r["criteria_vs_B1"]
        print(f"A4 {v} vs B1: dMSE {r['mse_change']:+.4f} ({r['mse_change_pct_of_B1']:+.3f}%) SE {r['dm_vs_B1']['se']:.4f} "
              f"upper99 {r['upper99_pct_of_B1']:+.3f}% (margin +0.5%) p_NI {r['p_noninferiority']:.3g} "
              f"DM p(better) {r['dm_vs_B1']['p_one_sided']:.3g}; c3 {c['3_spearman_drop_le_0.01']} "
              f"c6 {c['6_capture_drop_le_1pt']} c4A1 {c['4_A1_slope_dev_growth_le_0.05']} "
              f"c5A1 {c['5_A1_abs_bias_growth_le_0.05']} -> pass={r['pass']}")
    for key, r in nested.items():
        c = r["criteria"]
        print(f"nested {key}: dMSE {-r['dm']['mean_diff']:+.4f} SE {r['dm']['se']:.4f} p {r['dm']['p_one_sided']:.3g} "
              f"p_holm {r['p_holm']:.3g}; criteria " + str({k: v for k, v in c.items() if k[0].isdigit()})
              + f" adopt_A1={c['adopt_A1']}")
    print(f"decision {decision}")
    print(f"runtime {runtime:.1f}s -> {path}")


if __name__ == "__main__":
    main()
