"""
R8 - per-position recalibration (amendment A7, before Phase 3). Spec frozen 2026-12-02 by the orchestrator, before the first run.
Base: the R7 winner, results/r7.json "winner".
Recalibration: a post-processing step on the base's per-fixture predictions, fitted inside each training window and
  never on eval rows. Per position, fit actual = a + b * pred on the training rows of the most recent K finished
  gameweeks before the deadline, using the base model's predictions on those rows (the model fitted on the whole
  window). Clip b to [0.5, 1.5]. Apply it to the eval predictions of that cutoff.
Variants:
  V1 slope and intercept, K = 10 gameweeks.
  V2 intercept only (b = 1), K = 10 gameweeks.
  V3 slope and intercept, K = 38 gameweeks.
Decision set: the rulechange cutoffs (2025-26 GW1-19), where the base fails the gate. A variant passes if both hold:
  (1) on rulechange, against the base: either the full adoption rule with A1 criteria (Holm over 3), or non-inferiority
      (A4 margin) plus every position's slope in [0.9, 1.1] and |top-decile bias| <= 0.3;
  (2) on dev, against the base: non-inferiority (A4 margin) with criteria 3 and 6.
  Order by parts: V2 < V1 = V3. Among passing variants take the lowest rulechange MSE; ties keep the simpler.
  None passes: the base stays and goes to Phase 3 with its rulechange gate failure documented.
Also report: per-position slopes and mean predicted vs actual on dev and on rulechange for the base and every variant,
  and the absolute gate for the winner on both sets.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import minutes  # noqa: E402, F401  registers mn_* (the base's minutes features)
import team_share  # noqa: E402, F401  registers ts_*
from data import POSITIONS, SEASONS  # noqa: E402
from evaluate import (LEARNERS, RESULTS, YARDSTICKS, Harness, cutoffs, dm, holm, print_table,  # noqa: E402
                      register_learner, report_metrics, write_results)
from r1 import calib_by_pos, criteria, noninferior  # noqa: E402  A1 criteria and the A4 margin

S25 = SEASONS.index("2025-26")
LAST_GW = 19  # rulechange targets stop here; GW20 on is holdout
R7 = json.loads((RESULTS / "r7.json").read_text())
BASE = R7["winner"]["spec"]


def recal(k: int, slope: bool) -> dict:
    return {**BASE, "learner": "recal", "base_learner": BASE["learner"], "recal_K": k, "recal_slope": slope,
            "recal_clip": [0.5, 1.5]}


SPECS = {
    "B0": {"features": ["pts_last10"], "learner": "last10"},  # yardstick only (PROTOCOL section 4)
    "base": BASE,
    "V1": recal(10, True),
    "V2": recal(10, False),
    "V3": recal(38, True),
}
VARIANTS = ["V1", "V2", "V3"]
PARTS = {"V2": 1, "V1": 2, "V3": 2}
RECAL_LOG: list[dict] = []  # per fit: K, slope flag, (a, b) per position, recal rows


def register_recal(d) -> None:
    """Learner "recal": the base learner on the whole window, then per position actual = a + b * pred on the window's
    rows of its K most recent gameweeks (by season and GW), with the base model's in-window predictions."""
    gwkey = d.r["season"].astype(int) * 100 + d.r["gw"].astype(int)

    def fit(X, y, spec, aux):
        bfit, bpred = LEARNERS[spec["base_learner"]]
        model = bfit(X, y, spec)
        cols = [spec["features"].index(f"pos_{p}") for p in POSITIONS]
        idx = aux["idx"]
        pos = np.argmax(X[:, cols], 1)
        assert (pos == d.r["pos"][idx]).all()
        key = gwkey[idx]
        # shortcut: "finished" = present among rows that kicked off before the deadline; FPL moves a rescheduled
        # fixture to the GW it is played in, so GW labels follow time
        sel = np.isin(key, np.unique(key)[-spec["recal_K"]:])
        p, yy, ps = bpred(model, X[sel]), y[sel], pos[sel]
        lo, hi = spec["recal_clip"]
        ab = np.tile([0.0, 1.0], (len(POSITIONS), 1))
        for pi in range(len(POSITIONS)):
            j = ps == pi
            if j.sum() < 2:
                continue
            b = 1.0
            if spec["recal_slope"] and p[j].var() > 0:
                b = float(np.clip(np.cov(p[j], yy[j])[0, 1] / p[j].var(ddof=1), lo, hi))
            ab[pi] = (yy[j].mean() - b * p[j].mean(), b)
        RECAL_LOG.append({"K": spec["recal_K"], "slope": spec["recal_slope"], "ab": ab, "rows": int(sel.sum()),
                          "latest": int(key.max())})
        return {"model": model, "predict": bpred, "cols": cols, "ab": ab}

    def predict(m, X):
        pos = np.argmax(X[:, m["cols"]], 1)
        return m["ab"][pos, 0] + m["ab"][pos, 1] * m["predict"](m["model"], X)

    register_learner("recal", fit, predict, aux=True)


def gate(m: dict) -> dict:
    """A1's absolute targets, a gate before Phase 3."""
    s = m["calibration_slope_h1"]
    ok_s, ok_b = all(0.9 <= v <= 1.1 for v in s.values()), abs(m["top_decile_bias_h1"]) <= 0.3
    return {"slopes": s, "top_decile_bias_h1": m["top_decile_bias_h1"], "slopes_in_0.9_1.1": ok_s,
            "abs_bias_le_0.3": ok_b, "pass": ok_s and ok_b}


def evaluate_set(h, kind: str) -> dict:
    cuts = cutoffs(h.d, kind)
    E = h.eval_rows(cuts)
    if kind == "rulechange":
        assert all(c[0] == S25 and c[1] <= LAST_GW and c[3] == LAST_GW for c in cuts), cuts
        assert E["gw"].max() <= LAST_GW and (E["season"] == S25).all(), "a target past GW19"
    RECAL_LOG.clear()
    runs = {name: h.run(spec, E) for name, spec in SPECS.items()}
    P = {name: r["pred"] for name, r in runs.items()}
    Mx = {name: report_metrics(E, p) for name, p in P.items()}
    params = {}
    for v in VARIANTS:
        logs = [g for g in RECAL_LOG if g["K"] == SPECS[v]["recal_K"] and g["slope"] == SPECS[v]["recal_slope"]]
        ab = np.array([g["ab"] for g in logs])
        params[v] = {"fits": len(logs), "recal_rows_min": min(g["rows"] for g in logs),
                     **{pn: {"a_mean": float(ab[:, pi, 0].mean()), "a_min": float(ab[:, pi, 0].min()),
                             "a_max": float(ab[:, pi, 0].max()), "b_mean": float(ab[:, pi, 1].mean()),
                             "b_min": float(ab[:, pi, 1].min()), "b_max": float(ab[:, pi, 1].max())}
                        for pi, pn in enumerate(POSITIONS)}}
    return {"cuts": cuts, "E": E, "P": P, "M": Mx, "calib": {n: calib_by_pos(E, p) for n, p in P.items()},
            "fit": {n: {k: v for k, v in r.items() if k != "pred"} for n, r in runs.items()}, "recal": params}


def main() -> None:
    t0 = time.time()
    h = Harness()
    register_recal(h.d)
    rc, dv = evaluate_set(h, "rulechange"), evaluate_set(h, "dev")
    r6 = json.loads((RESULTS / "r6.json").read_text())
    repro = {"dev_base_mse": dv["M"]["base"]["mse"],
             "r7_winner_dev_mse": R7["metrics_dev"][R7["winner"]["name"]]["mse"],
             "rulechange_base_mse": rc["M"]["base"]["mse"], "r6_base_rulechange_mse": r6["metrics_rulechange"]["base"]["mse"]}
    repro["match"] = (repro["dev_base_mse"] == repro["r7_winner_dev_mse"]
                      and repro["rulechange_base_mse"] == repro["r6_base_rulechange_mse"])

    E, P, M = rc["E"], rc["P"], rc["M"]
    dms = {v: dm(E, P["base"], P[v]) for v in VARIANTS}
    padj = holm([dms[v]["p_one_sided"] for v in VARIANTS])
    per = {}
    for v, pa in zip(VARIANTS, padj):
        full = criteria(M["base"], M[v], pa)
        ni_rc = noninferior(E, P["base"], P[v], M["base"], M[v])
        g = gate(M[v])
        margin_and_gate = bool(ni_rc["upper99"] < ni_rc["margin"] and g["pass"])
        ni_dv = noninferior(dv["E"], dv["P"]["base"], dv["P"][v], dv["M"]["base"], dv["M"][v])
        c1 = bool(full["adopt_A1"] or margin_and_gate)
        per[v] = {"rulechange": {"dm": dms[v], "p_holm": pa, "criteria_full_A1": full, "noninferiority": ni_rc,
                                 "gate": g, "margin_and_gate": margin_and_gate,
                                 "margin_gate_and_crit3_6": bool(ni_rc["pass"] and g["pass"]), "pass_1": c1},
                  "dev": {"noninferiority": ni_dv, "pass_2": bool(ni_dv["pass"])},
                  "pass": c1 and bool(ni_dv["pass"])}
    passing = [v for v in VARIANTS if per[v]["pass"]]
    winner = min(passing, key=lambda v: (M[v]["mse"], PARTS[v])) if passing else "base"
    outcome = (f"{winner} replaces the base" if winner != "base" else
               "R8 fails: the base stays and goes to Phase 3 with its rulechange gate failure documented")
    decision = {"passing": passing, "winner": winner, "outcome": outcome}
    gates = {"winner": winner, "rulechange": gate(M[winner]), "dev": gate(dv["M"][winner])}

    runtime = time.time() - t0
    out = {"rung": "R8", "runtime_s": runtime, "specs": SPECS, "base_reproduction": repro,
           "rulechange_cutoffs": len(rc["cuts"]), "rulechange_eval_rows": int(len(E["y"])),
           "max_target_gw_rulechange": int(E["gw"].max()), "dev_cutoffs": len(dv["cuts"]),
           "dev_eval_rows": int(len(dv["E"]["y"])), "fit": {"rulechange": rc["fit"], "dev": dv["fit"]},
           "recal_params": {"rulechange": rc["recal"], "dev": dv["recal"]},
           "metrics_rulechange": M, "metrics_dev": dv["M"],
           "calibration_h1_by_position": {"rulechange": rc["calib"], "dev": dv["calib"]},
           "per_variant": per, "decision": decision, "absolute_gate_winner": gates,
           "winner": {"name": winner, "spec": SPECS[winner]}, "yardsticks": YARDSTICKS}
    path = write_results("r8", out)

    print(f"base reproduction {repro}")
    for name, s in (("rulechange", rc), ("dev", dv)):
        print(f"--- {name}: cutoffs {len(s['cuts'])}, eval rows {len(s['E']['y'])}, max target GW "
              f"{int(s['E']['gw'].max())}")
        print_table(s["M"])
        for n, m in s["M"].items():
            print(f"{n}: pearson_h1 {m['pearson_h1']:.4f} mean_pred {m['mean_pred']:.3f} mean_actual "
                  f"{m['mean_actual']:.3f} captain {m['captain_mean_pts']:.3f} rmse_cat {m['rmse_category_h1']}")
        for n, c in s["calib"].items():
            print(f"calib h1 {n}: " + "  ".join(f"{k} slope {v['slope']:.3f} pred {v['mean_pred']:.3f} "
                                                 f"act {v['mean_actual']:.3f}" for k, v in c.items()))
        for v, p in s["recal"].items():
            print(f"recal {v} ({p['fits']} fits, min rows {p['recal_rows_min']}): " + "  ".join(
                f"{pn} a {p[pn]['a_mean']:+.3f} [{p[pn]['a_min']:+.2f},{p[pn]['a_max']:+.2f}] b {p[pn]['b_mean']:.3f} "
                f"[{p[pn]['b_min']:.2f},{p[pn]['b_max']:.2f}]" for pn in POSITIONS))
    for v, r in per.items():
        rr, c, ni, nd = r["rulechange"], r["rulechange"]["criteria_full_A1"], r["rulechange"]["noninferiority"], \
            r["dev"]["noninferiority"]
        print(f"{v} rulechange vs base: dMSE {-rr['dm']['mean_diff']:+.4f} ({c['mse_change_pct']:+.3f}%) "
              f"SE {rr['dm']['se']:.4f} p {rr['dm']['p_one_sided']:.3g} p_holm {rr['p_holm']:.3g}; full A1 "
              + str({k: c[k] for k in c if k[0].isdigit()}) + f" adopt_A1={c['adopt_A1']}")
        print(f"   NI upper99 {ni['upper99_pct_of_B1']:+.3f}% vs margin +0.5% (crit3 {ni['criteria_vs_B1']['3_spearman_drop_le_0.01']}"
              f" crit6 {ni['criteria_vs_B1']['6_capture_drop_le_1pt']}); gate {rr['gate']['pass']} "
              f"(slopes {rr['gate']['slopes']}, bias {rr['gate']['top_decile_bias_h1']:+.3f}); "
              f"margin+gate {rr['margin_and_gate']}; condition (1) {rr['pass_1']}")
        print(f"   dev NI: dMSE {nd['mse_change_pct_of_B1']:+.3f}% upper99 {nd['upper99_pct_of_B1']:+.3f}% "
              f"crit3 {nd['criteria_vs_B1']['3_spearman_drop_le_0.01']} crit6 {nd['criteria_vs_B1']['6_capture_drop_le_1pt']} "
              f"(spearman {nd['criteria_vs_B1']['spearman3_change']:+.4f}, capture {nd['criteria_vs_B1']['capture_change_pt']:+.2f}); "
              f"condition (2) {r['dev']['pass_2']}; pass {r['pass']}")
    print(f"decision {decision}")
    print(f"absolute gate {gates}")
    print(f"runtime {runtime:.1f}s -> {path}")


if __name__ == "__main__":
    main()
