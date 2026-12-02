"""
R2 - minutes model. Spec frozen 2026-12-01 by the orchestrator, before the first run.
Base: V1 from R1 (PROTOCOL A5): ridge lambda=1, features [pts_ew12, min_ew1, home, team_gf_10, team_ga_10, opp_gf_10,
      opp_ga_10, pos_GKP, pos_DEF, pos_MID, pos_FWD], all-player training, dev cutoffs, data.py with the zero-fill fix.
Minutes features M = [min_ew3, mn_app5, mn_start5, mn_long5, mn_since, mn_seas, mn_value, mn_logsel, mn_ppa12]
      (mn_tchg excluded: it never fires on eval queries).
Variants:
  V1 ridge+M: ridge lambda=1 on the base features + M.
  V2 hurdle:  learner minutes_hurdle; appear_features = m60_features = [min_ew1] + M + pos_*;
              pts_features = base features + M; lam=1, lam_logit=1.
Decision: full adoption rule with A1 criteria against the base, Holm over the 2 variants. If both pass, V2 replaces V1
  only if V2 beats V1 under the full rule (single comparison); otherwise V1 (fewer parts) wins. None passes: R2 fails.
Also report: the as-of check of M; V2's Brier for P(appear) and P(60+) on dev h=1 rows against "same as the last row";
  the OpenFPL category RMSEs (a minutes model should help Zeros and Blanks).
"""

from __future__ import annotations

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import minutes  # noqa: E402  registers mn_* and minutes_hurdle
from evaluate import (LEARNERS, YARDSTICKS, Harness, check_asof, cutoffs, dm, holm, print_table,  # noqa: E402
                      report_metrics, write_results)
from r1 import calib_by_pos, criteria  # noqa: E402  criteria: PROTOCOL section 5 with A1's relative 4-5

POS = ["pos_GKP", "pos_DEF", "pos_MID", "pos_FWD"]
BASEF = ["pts_ew12", "min_ew1", "home", "team_gf_10", "team_ga_10", "opp_gf_10", "opp_ga_10", *POS]
M = ["min_ew3", "mn_app5", "mn_start5", "mn_long5", "mn_since", "mn_seas", "mn_value", "mn_logsel", "mn_ppa12"]
MINF = ["min_ew1", *M, *POS]
SPECS = {
    "B0": {"features": ["pts_last10"], "learner": "last10"},  # yardstick only (PROTOCOL section 4)
    "base": {"features": BASEF, "learner": "ridge", "lam": 1.0},  # R1's V1 (PROTOCOL A5)
    "V1": {"features": [*BASEF, *M], "learner": "ridge", "lam": 1.0},
    "V2": {"features": [*BASEF, *M], "learner": "minutes_hurdle", "appear_features": MINF, "m60_features": MINF,
           "pts_features": [*BASEF, *M], "lam": 1.0, "lam_logit": 1.0},
}
VARIANTS = ["V1", "V2"]


def brier(p, y):
    return float(((p - y) ** 2).mean())


def minutes_brier(h, E, parts) -> dict:
    """V2's P(appear), P(60+ | appear) and P(60+) on dev h=1 rows with one fixture (a double's minutes are summed
    over its fixtures), against the last row before the deadline (appeared / played 60+)."""
    d, q = h.d, E["q"]
    nfx = np.bincount(q["row"], minlength=len(E["y"]))
    first = np.searchsorted(q["row"], np.arange(len(E["y"])))  # q rows are in E row order
    rows = np.flatnonzero((E["h"] == 1) & (nfx == 1))
    pa, p60 = parts[first[rows], 0], parts[first[rows], 1]
    ym = E["ymin"][rows]
    last = d.r["minutes"][d.start[E["p"][rows]] + E["n"][rows] - 1]
    app, long, lapp, llong = ym > 0, ym >= 60, last > 0, last >= 60
    out = {"rows_h1_single": int(len(rows)), "rows_h1_double_skipped": int(((E["h"] == 1) & (nfx > 1)).sum())}
    for name, p, y, base, sel in (("P(appear)", pa, app, lapp, np.ones(len(rows), bool)),
                                  ("P(60+ | appear)", p60, long, llong, app),
                                  ("P(60+)", pa * p60, long, llong, np.ones(len(rows), bool))):
        bm, bl = brier(p[sel], y[sel].astype(float)), brier(base[sel].astype(float), y[sel].astype(float))
        out[name] = {"rows": int(sel.sum()), "brier_model": bm, "brier_last_row": bl,
                     "skill_vs_last_row_pct": 100 * (1 - bm / bl), "mean_pred": float(p[sel].mean()),
                     "observed_rate": float(y[sel].mean())}
    return out


def main() -> None:
    t0 = time.time()
    h = Harness()
    cuts = cutoffs(h.d, "dev")
    E = h.eval_rows(cuts)
    fit, predict = LEARNERS["minutes_hurdle"]
    parts = []

    def predict_and_record(model, X):  # same prediction; keeps the parts for the Brier report
        parts.append(np.column_stack(minutes.hurdle_parts(model, X)))
        return predict(model, X)

    LEARNERS["minutes_hurdle"] = (fit, predict_and_record)
    runs = {name: h.run(spec, E) for name, spec in SPECS.items()}
    P = {name: r["pred"] for name, r in runs.items()}
    Mx = {name: report_metrics(E, p) for name, p in P.items()}
    calib = {name: calib_by_pos(E, p) for name, p in P.items()}
    asof = [check_asof(h, M, cuts[i]) for i in (0, len(cuts) // 2, len(cuts) - 1)]
    mb = minutes_brier(h, E, np.concatenate(parts))

    dms = {v: dm(E, P["base"], P[v]) for v in VARIANTS}
    padj = holm([dms[v]["p_one_sided"] for v in VARIANTS])
    vs_base = {v: {"dm": dms[v], "p_holm": pa, "criteria": criteria(Mx["base"], Mx[v], pa)}
               for v, pa in zip(VARIANTS, padj)}
    passing = [v for v in VARIANTS if vs_base[v]["criteria"]["adopt_A1"]]
    v2_vs_v1 = None
    if passing == VARIANTS:
        r = dm(E, P["V1"], P["V2"])
        v2_vs_v1 = {"dm": r, "criteria": criteria(Mx["V1"], Mx["V2"], r["p_one_sided"])}
        winner = "V2" if v2_vs_v1["criteria"]["adopt_A1"] else "V1"
    else:
        winner = passing[0] if passing else "base"
    decision = {"passing_vs_base": passing, "winner": winner,
                "outcome": "R2 fails: base stays" if winner == "base" else f"{winner} replaces the base"}

    runtime = time.time() - t0
    fitinfo = {name: {k: v for k, v in r.items() if k != "pred"} for name, r in runs.items()}
    path = write_results("r2", {
        "rung": "R2", "runtime_s": runtime, "specs": SPECS, "dev_cutoffs": len(cuts), "eval_rows": int(len(E["y"])),
        "asof_checks": asof, "fit": fitinfo, "metrics_dev": Mx, "calibration_h1_by_position": calib,
        "vs_base": vs_base, "V2_vs_V1": v2_vs_v1, "decision": decision, "minutes_brier_V2": mb,
        "winner": {"name": winner, "spec": SPECS[winner]}, "yardsticks": YARDSTICKS})

    print(f"dev cutoffs {len(cuts)}, eval rows {len(E['y'])}")
    for a in asof:
        print(f"as-of {a['cutoff']} ({len(a['features'])} features): train_mask {a['train_mask_same']} "
              f"train_feat {a['train_features_same']} pop {a['eval_population_same']} "
              f"eval_feat {a['eval_features_same']} pass={a['pass']}")
    print(f"fit {fitinfo}")
    print_table(Mx)
    for name, m in Mx.items():
        print(f"{name}: pearson_h1 {m['pearson_h1']:.4f} mean_pred {m['mean_pred']:.3f} mean_actual "
              f"{m['mean_actual']:.3f} rmse_cat {m['rmse_category_h1']} n_cat {m['n_category_h1']}")
    for v, r in vs_base.items():
        c = r["criteria"]
        print(f"{v} vs base: dMSE {-r['dm']['mean_diff']:+.4f} ({c['mse_change_pct']:+.3f}%) SE {r['dm']['se']:.4f} "
              f"p {r['dm']['p_one_sided']:.3g} p_holm {r['p_holm']:.3g}; criteria "
              + str({k: c[k] for k in c if k[0].isdigit()}) + f" adopt_A1={c['adopt_A1']}")
        print(f"   slope_dev_growth {c['slope_dev_growth']} abs_bias_growth {c['abs_bias_growth']:+.4f} "
              f"spearman3_change {c['spearman3_change']:+.4f} capture_change_pt {c['capture_change_pt']:+.2f}")
    if v2_vs_v1:
        c, r = v2_vs_v1["criteria"], v2_vs_v1["dm"]
        print(f"V2 vs V1: dMSE {-r['mean_diff']:+.4f} ({c['mse_change_pct']:+.3f}%) SE {r['se']:.4f} "
              f"p {r['p_one_sided']:.3g}; criteria " + str({k: c[k] for k in c if k[0].isdigit()})
              + f" adopt_A1={c['adopt_A1']}")
    print(f"minutes Brier V2 (dev h=1): {mb}")
    print(f"decision {decision}")
    print(f"runtime {runtime:.1f}s -> {path}")


if __name__ == "__main__":
    main()
