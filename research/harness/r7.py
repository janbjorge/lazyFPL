"""
R7 - minutes hurdle on the current best (added by amendment A6, before Phase 3). Spec frozen 2026-12-02 by the orchestrator, before the first run.
Base: the R6 winner, results/r6.json "winner" (R4 V2 if R6 kept the base). Dev cutoffs.
M = [min_ew3, mn_app5, mn_start5, mn_long5, mn_since, mn_seas, mn_value, mn_logsel, mn_ppa12] as in R2.
Variants:
  V1 hurdle:  learner minutes_hurdle; appear_features = m60_features = [min_ew1] + M + pos_*;
              pts_features = every base feature (including ts_xp and any R6 additions); lam=1, lam_logit=1.
  V2 hurdle+: V1 with ts_papp and ts_p60 also in appear_features and m60_features.
Decision: each variant against the base under the full adoption rule with A1 criteria, Holm over the 2. V2 replaces V1
  only if it beats V1 under the full rule. None passes: the base stays. This is the last rung before Phase 3.
Also report: everything R2 reported (Brier of P(appear) and P(60+) against "same as the last row" included), captain
  points, and the absolute gate (slopes in [0.9, 1.1], |top-decile bias| <= 0.3) for the winner on dev.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import minutes  # noqa: E402  registers mn_* and minutes_hurdle
import team_share  # noqa: E402, F401  registers ts_*
from evaluate import (LEARNERS, RESULTS, YARDSTICKS, Harness, check_asof, cutoffs, dm, holm,  # noqa: E402
                      print_table, report_metrics, write_results)
from r1 import calib_by_pos, criteria  # noqa: E402  criteria: PROTOCOL section 5 with A1's relative 4-5
from r2 import minutes_brier  # noqa: E402
from r6 import gate  # noqa: E402

POS = ["pos_GKP", "pos_DEF", "pos_MID", "pos_FWD"]
M = ["min_ew3", "mn_app5", "mn_start5", "mn_long5", "mn_since", "mn_seas", "mn_value", "mn_logsel", "mn_ppa12"]
TS = ["ts_papp", "ts_p60"]
R6 = json.loads((RESULTS / "r6.json").read_text())
BASE = R6["winner"]["spec"]
BASE_DEV_MSE = 6.902730519284208  # the R6 winner's dev MSE, as given by the orchestrator
MINF = ["min_ew1", *M, *POS]
SPECS = {
    "B0": {"features": ["pts_last10"], "learner": "last10"},  # yardstick only (PROTOCOL section 4)
    "base": BASE,
    "V1": {"features": BASE["features"], "learner": "minutes_hurdle", "appear_features": MINF,
           "m60_features": MINF, "pts_features": BASE["features"], "lam": 1.0, "lam_logit": 1.0},
    "V2": {"features": [*BASE["features"], *TS], "learner": "minutes_hurdle", "appear_features": [*MINF, *TS],
           "m60_features": [*MINF, *TS], "pts_features": BASE["features"], "lam": 1.0, "lam_logit": 1.0},
}
VARIANTS = ["V1", "V2"]


def main() -> None:
    t0 = time.time()
    h = Harness()
    cuts = cutoffs(h.d, "dev")
    E = h.eval_rows(cuts)
    fit, predict = LEARNERS["minutes_hurdle"]
    parts: dict[str, list] = {}
    current = [""]

    def predict_and_record(model, X):  # same prediction; keeps the parts for the Brier report
        parts.setdefault(current[0], []).append(np.column_stack(minutes.hurdle_parts(model, X)))
        return predict(model, X)

    LEARNERS["minutes_hurdle"] = (fit, predict_and_record)
    runs = {}
    for name, spec in SPECS.items():
        current[0] = name
        runs[name] = h.run(spec, E)
    P = {name: r["pred"] for name, r in runs.items()}
    Mx = {name: report_metrics(E, p) for name, p in P.items()}
    base_repro = {"mse": Mx["base"]["mse"], "expected": BASE_DEV_MSE,
                  "match_1e-9": abs(Mx["base"]["mse"] - BASE_DEV_MSE) < 1e-9}
    assert base_repro["match_1e-9"], base_repro
    calib = {name: calib_by_pos(E, p) for name, p in P.items()}
    asof = [check_asof(h, [*M, *TS], cuts[i]) for i in (0, len(cuts) // 2, len(cuts) - 1)]
    mb = {v: minutes_brier(h, E, np.concatenate(parts[v])) for v in VARIANTS}

    dms = {v: dm(E, P["base"], P[v]) for v in VARIANTS}
    padj = holm([dms[v]["p_one_sided"] for v in VARIANTS])
    vs_base = {v: {"dm": dms[v], "p_holm": pa, "criteria": criteria(Mx["base"], Mx[v], pa)}
               for v, pa in zip(VARIANTS, padj)}
    passing = [v for v in VARIANTS if vs_base[v]["criteria"]["adopt_A1"]]
    r = dm(E, P["V1"], P["V2"])  # single comparison; decides only if both pass
    v2_vs_v1 = {"dm": r, "criteria": criteria(Mx["V1"], Mx["V2"], r["p_one_sided"]), "used": passing == VARIANTS}
    if passing == VARIANTS:
        winner = "V2" if v2_vs_v1["criteria"]["adopt_A1"] else "V1"
    else:
        winner = passing[0] if passing else "base"
    gates = {name: gate(Mx[name]) for name in ("base", *VARIANTS)}
    decision = {"passing_vs_base": passing, "winner": winner, "absolute_gate_dev_winner": gates[winner],
                "outcome": "R7 fails: the base stays" if winner == "base" else f"{winner} replaces the base"}

    runtime = time.time() - t0
    fitinfo = {name: {k: v for k, v in r.items() if k != "pred"} for name, r in runs.items()}
    path = write_results("r7", {
        "rung": "R7", "runtime_s": runtime, "specs": SPECS, "base_reproduction": base_repro,
        "dev_cutoffs": len(cuts), "eval_rows": int(len(E["y"])), "asof_checks": asof, "fit": fitinfo,
        "metrics_dev": Mx, "calibration_h1_by_position": calib, "vs_base": vs_base, "V2_vs_V1": v2_vs_v1,
        "minutes_brier": mb, "absolute_gate_dev": gates, "decision": decision,
        "winner": {"name": winner, "spec": SPECS[winner]}, "yardsticks": YARDSTICKS})

    print(f"dev cutoffs {len(cuts)}, eval rows {len(E['y'])}; base reproduction {base_repro}")
    for a in asof:
        print(f"as-of {a['cutoff']} ({len(a['features'])} features): train_mask {a['train_mask_same']} "
              f"train_feat {a['train_features_same']} pop {a['eval_population_same']} "
              f"eval_feat {a['eval_features_same']} pass={a['pass']}")
    print(f"fit {fitinfo}")
    print_table(Mx)
    for name, m in Mx.items():
        print(f"{name}: pearson_h1 {m['pearson_h1']:.4f} captain {m['captain_mean_pts']:.3f} mean_pred "
              f"{m['mean_pred']:.3f} mean_actual {m['mean_actual']:.3f} rmse_cat {m['rmse_category_h1']}")
    for v, r in vs_base.items():
        c = r["criteria"]
        print(f"{v} vs base: dMSE {-r['dm']['mean_diff']:+.4f} ({c['mse_change_pct']:+.3f}%) SE {r['dm']['se']:.4f} "
              f"p {r['dm']['p_one_sided']:.3g} p_holm {r['p_holm']:.3g}; criteria "
              + str({k: c[k] for k in c if k[0].isdigit()}) + f" adopt_A1={c['adopt_A1']}")
        print(f"   slope_dev_growth {c['slope_dev_growth']} abs_bias_growth {c['abs_bias_growth']:+.4f} "
              f"spearman3_change {c['spearman3_change']:+.4f} capture_change_pt {c['capture_change_pt']:+.2f}")
    c, r = v2_vs_v1["criteria"], v2_vs_v1["dm"]
    print(f"V2 vs V1 (used={v2_vs_v1['used']}): dMSE {-r['mean_diff']:+.4f} ({c['mse_change_pct']:+.3f}%) "
          f"SE {r['se']:.4f} p {r['p_one_sided']:.3g}; criteria " + str({k: c[k] for k in c if k[0].isdigit()})
          + f" adopt_A1={c['adopt_A1']}")
    for v, b in mb.items():
        print(f"minutes Brier {v} (dev h=1): {b}")
    for name, g in gates.items():
        print(f"absolute gate dev {name}: {g}")
    print(f"decision {decision}")
    print(f"runtime {runtime:.1f}s -> {path}")


if __name__ == "__main__":
    main()
