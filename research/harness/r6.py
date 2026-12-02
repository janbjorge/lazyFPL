"""
R6 - the 2025-26 rule change (defensive-contribution points). Spec frozen 2026-12-02 by the orchestrator, before the first run.
Base: the R5 winner, results/r5.json "winner" (the R4 winner if R5 failed). Cutoffs: "rulechange" (2025-26 GW1-19, targets
  capped at GW19, never past it). Training uses every eligible row before each deadline, including earlier 2025-26 rows.
  ts_xp already applies each season's scoring table, so from 2025-26 it includes ts_dc.
New features: era = 1 for queries in 2025-26 or later, else 0 (as-of trivially); the products era x pos_GKP,
  era x pos_DEF, era x pos_MID, era x pos_FWD (E); and ts_dc (the defensive-contribution component of team_share.py).
Variants:
  V1 = base + [ts_dc]
  V2 = base + E
  V3 = base + [ts_dc] + E
Decision: each variant against the base on the rulechange cutoffs under the full adoption rule with A1 criteria, Holm
  over the 3. The order by parts is V1 < V2 < V3. A variant with more parts wins only if it beats every passing
  variant with fewer parts under the full rule. None passes: the base stays (R6 is a required adaptation rung, so its
  failure does not stop Phase 3).
Also report: the per-position calibration (slope, mean predicted vs actual) of the base and every variant on the
  rulechange cutoffs, especially DEF and MID, with DC actuals (2-point DC hits) against ts_dc; and the absolute gate
  (slopes in [0.9, 1.1], |top-decile bias| <= 0.3) for the winner on dev and on rulechange.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import feat_products  # noqa: E402, F401  registers x__<a>__<b> = a * b
import minutes  # noqa: E402, F401  registers mn_* (the base's minutes features)
import team_share as T  # noqa: E402  registers ts_*
from data import POSITIONS, SEASONS  # noqa: E402
from evaluate import (RESULTS, YARDSTICKS, Harness, cutoffs, dm, holm, print_table,  # noqa: E402
                      report_metrics, write_results)
from features import Features  # noqa: E402
from r1 import calib_by_pos, criteria  # noqa: E402  criteria: PROTOCOL section 5 with A1's relative 4-5

S25 = SEASONS.index("2025-26")
LAST_GW = 19  # rulechange targets stop here; GW20 on is holdout
Features.register("era", lambda f, name, q: (q["season"] >= S25).astype(float))
E_ = [f"x__era__pos_{p}" for p in POSITIONS]  # "E" in the spec
R5 = json.loads((RESULTS / "r5.json").read_text())
BASE = R5["winner"]["spec"]
SPECS = {
    "B0": {"features": ["pts_last10"], "learner": "last10"},  # yardstick only (PROTOCOL section 4)
    "base": BASE,
    "V1": {**BASE, "features": [*BASE["features"], "ts_dc"]},
    "V2": {**BASE, "features": [*BASE["features"], *E_]},
    "V3": {**BASE, "features": [*BASE["features"], "ts_dc", *E_]},
}
VARIANTS = ["V1", "V2", "V3"]
PAIRS = [("V2", "V1"), ("V3", "V1"), ("V3", "V2")]  # (more parts, fewer parts)


def gate(m: dict) -> dict:
    """A1's absolute targets, a gate before Phase 3."""
    s = m["calibration_slope_h1"]
    return {"slopes": s, "top_decile_bias_h1": m["top_decile_bias_h1"],
            "slopes_in_0.9_1.1": all(0.9 <= v <= 1.1 for v in s.values()),
            "abs_bias_le_0.3": abs(m["top_decile_bias_h1"]) <= 0.3,
            "pass": all(0.9 <= v <= 1.1 for v in s.values()) and abs(m["top_decile_bias_h1"]) <= 0.3}


def dc_calibration(h, E, preds: dict) -> dict:
    """ts_dc per player-GW (fixtures summed) against actual DC points (2 per hit), from 2025-26 GW1-19 rows only."""
    d, r, q = h.d, h.d.r, E["q"]
    rows = np.flatnonzero((r["season"] == S25) & (r["gw"] <= LAST_GW))  # never touch a holdout row
    pos = r["pos"][rows].astype(int)
    dcv = r["defensive_contribution"][rows]
    hit = (~np.isnan(dcv)) & (pos > 0) & (np.nan_to_num(dcv) >= T.DC_THRESHOLD[pos])
    ekey = (E["p"].astype(np.int64) * 10 + E["season"]) * 100 + E["gw"]
    dkey = (d.pidx[rows].astype(np.int64) * 10 + S25) * 100 + r["gw"][rows].astype(int)
    u = np.unique(ekey)
    keep = np.isin(dkey, u)
    act = np.bincount(np.searchsorted(u, dkey[keep]), T.DC_PTS * hit[keep], minlength=len(u))[np.searchsorted(u, ekey)]
    pdc = np.bincount(q["row"], h.X(["ts_dc"], E)[:, 0], minlength=len(E["y"]))
    out = {}
    for pi, pn in enumerate(POSITIONS):
        for hz, sel in (("all_h", E["pos"] == pi), ("h1", (E["pos"] == pi) & (E["h"] == 1))):
            p, a = pdc[sel], act[sel]
            out[f"{pn}_{hz}"] = {
                "rows": int(sel.sum()), "ts_dc_mean": float(p.mean()), "actual_dc_pts_mean": float(a.mean()),
                "actual_hit_rate": float((a / T.DC_PTS).mean()),
                "ts_dc_slope": float(np.cov(p, a)[0, 1] / p.var(ddof=1)) if p.var() > 0 else None,
                **{f"resid_mean_{n}": float((E["y"][sel] - preds[n][sel]).mean()) for n in preds}}
    return out


def main() -> None:
    t0 = time.time()
    h = Harness()
    cuts = cutoffs(h.d, "rulechange")
    assert all(c[0] == S25 and c[1] <= LAST_GW and c[3] == LAST_GW for c in cuts), cuts
    E = h.eval_rows(cuts)
    assert E["gw"].max() <= LAST_GW and (E["season"] == S25).all(), "a target past GW19"
    runs = {name: h.run(spec, E) for name, spec in SPECS.items()}
    P = {name: r["pred"] for name, r in runs.items()}
    Mx = {name: report_metrics(E, p) for name, p in P.items()}
    calib = {name: calib_by_pos(E, p) for name, p in P.items()}
    dcc = dc_calibration(h, E, {n: P[n] for n in ("base", *VARIANTS)})

    dms = {v: dm(E, P["base"], P[v]) for v in VARIANTS}
    padj = holm([dms[v]["p_one_sided"] for v in VARIANTS])
    vs_base = {v: {"dm": dms[v], "p_holm": pa, "criteria": criteria(Mx["base"], Mx[v], pa)}
               for v, pa in zip(VARIANTS, padj)}
    passing = [v for v in VARIANTS if vs_base[v]["criteria"]["adopt_A1"]]
    nested = {}
    for a, b in PAIRS:  # single comparisons: raw one-sided p
        r = dm(E, P[b], P[a])
        nested[f"{a}_vs_{b}"] = {"dm": r, "criteria": criteria(Mx[b], Mx[a], r["p_one_sided"])}
    winner, steps = (passing[0] if passing else "base"), []
    for v in passing[1:]:
        beats = {u: bool(nested[f"{v}_vs_{u}"]["criteria"]["adopt_A1"]) for u in passing[:passing.index(v)]}
        if all(beats.values()):
            winner = v
        steps.append({"variant": v, "beats_every_smaller_passing": beats, "winner_after": winner})
    outcome = (f"{winner} replaces the base" if winner != "base" else
               "R6 fails: the base stays (a required adaptation rung: Phase 3 goes ahead)")
    decision = {"passing_vs_base": passing, "steps": steps, "winner": winner, "outcome": outcome}

    # the winner on dev cutoffs, for the absolute gate (era and ts_dc are 0 on every dev row)
    dcuts = cutoffs(h.d, "dev")
    Ed = h.eval_rows(dcuts)
    md = report_metrics(Ed, h.run(SPECS[winner], Ed)["pred"])
    r5_mse = R5["metrics_dev"][R5["winner"]["name"]]["mse"]
    gates = {"winner": winner, "dev": gate(md), "rulechange": gate(Mx[winner]),
             "dev_mse": md["mse"], "r5_winner_dev_mse": r5_mse}

    runtime = time.time() - t0
    fitinfo = {name: {k: v for k, v in r.items() if k != "pred"} for name, r in runs.items()}
    path = write_results("r6", {
        "rung": "R6", "runtime_s": runtime, "specs": SPECS, "rulechange_cutoffs": len(cuts),
        "eval_rows": int(len(E["y"])), "max_target_gw": int(E["gw"].max()), "fit": fitinfo,
        "metrics_rulechange": Mx, "calibration_h1_by_position": calib, "dc_calibration": dcc, "vs_base": vs_base,
        "nested": nested, "decision": decision, "absolute_gate": gates,
        "winner": {"name": winner, "spec": SPECS[winner]}, "yardsticks": YARDSTICKS})

    print(f"rulechange cutoffs {len(cuts)} (GW {cuts[0][1]}-{cuts[-1][1]}), eval rows {len(E['y'])}, "
          f"max target GW {int(E['gw'].max())}")
    print(f"fit {fitinfo}")
    print_table(Mx)
    for name, m in Mx.items():
        print(f"{name}: pearson_h1 {m['pearson_h1']:.4f} mean_pred {m['mean_pred']:.3f} mean_actual "
              f"{m['mean_actual']:.3f} captain {m['captain_mean_pts']:.3f} rmse_cat {m['rmse_category_h1']} "
              f"n_cat {m['n_category_h1']}")
    for name, c in calib.items():
        print(f"calib h1 {name}: " + "  ".join(f"{k} slope {v['slope']:.3f} pred {v['mean_pred']:.3f} "
                                                f"act {v['mean_actual']:.3f}" for k, v in c.items()))
    for key, c in dcc.items():
        print(f"DC {key}: rows {c['rows']} ts_dc {c['ts_dc_mean']:.3f} actual {c['actual_dc_pts_mean']:.3f} "
              f"hit rate {c['actual_hit_rate']:.3f} slope {c['ts_dc_slope']} residual means "
              + " ".join(f"{k[11:]} {v:+.3f}" for k, v in c.items() if k.startswith("resid_mean_")))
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
    print(f"decision {decision}")
    print(f"absolute gate {gates}")
    print(f"runtime {runtime:.1f}s -> {path}")


if __name__ == "__main__":
    main()
