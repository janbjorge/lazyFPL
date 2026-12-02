"""
R4 - team then share ("who with / who against"). Spec frozen 2026-12-01 by the orchestrator, before the first run.
Base: the R2 winner, results/r2.json "winner" (ridge lambda=1, R1-V1 features + M); R3 failed, so it is unchanged. Dev cutoffs.
New features from team_share.py, as built and checked on 2021-22 (team half-life 20, shares half-life 38, priors as
  in its report): ts_xp, its components C = [ts_app, ts_goal, ts_assist, ts_cs, ts_gc, ts_saves, ts_bonus, ts_dc,
  ts_misc], and the rate columns R = [ts_lam_for, ts_lam_against, ts_papp, ts_p60].
Variants:
  V1 structural alone: prediction = ts_xp (no fit; identity on the one feature).
  V2 stack:            ridge lambda=1 on the base features + [ts_xp].
  V3 stack components: ridge lambda=1 on the base features + C + R.
Decision: each variant against the base under the full adoption rule with A1 criteria, Holm over the 3. The order by
  parts is V1 < V2 < V3. Among passing variants, a variant with more parts wins only if it beats every passing variant
  with fewer parts under the full rule (single comparisons). None passes: R4 fails, which is the second failed rung in
  a row (R3), so the improvement rungs stop (PROTOCOL section 6).
Also report: as-of check of every ts_ feature at 3 dev cutoffs; per-position calibration; captain points; the OpenFPL
  category RMSEs; V1's component means against actual component means on dev rows (where the data has the parts).
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import minutes  # noqa: E402, F401  registers mn_* (the R2 winner's minutes features)
import team_share as T  # noqa: E402  registers ts_*
from data import POSITIONS, SEASONS  # noqa: E402
from evaluate import (RESULTS, YARDSTICKS, Harness, check_asof, cutoffs, dm, holm, print_table,  # noqa: E402
                      register_learner, report_metrics, write_results)
from r1 import calib_by_pos, criteria  # noqa: E402  criteria: PROTOCOL section 5 with A1's relative 4-5

register_learner("identity", lambda X, y, spec: None, lambda m, X: X[:, 0])  # V1: the one feature, unchanged

C = ["ts_app", "ts_goal", "ts_assist", "ts_cs", "ts_gc", "ts_saves", "ts_bonus", "ts_dc", "ts_misc"]
RATES = ["ts_lam_for", "ts_lam_against", "ts_papp", "ts_p60"]  # "R" in the spec
R2 = json.loads((RESULTS / "r2.json").read_text())
BASE = R2["winner"]["spec"]
SPECS = {
    "B0": {"features": ["pts_last10"], "learner": "last10"},  # yardstick only (PROTOCOL section 4)
    "base": BASE,
    "V1": {"features": ["ts_xp"], "learner": "identity"},
    "V2": {**BASE, "features": [*BASE["features"], "ts_xp"]},
    "V3": {**BASE, "features": [*BASE["features"], *C, *RATES]},
}
VARIANTS = ["V1", "V2", "V3"]
PAIRS = [("V2", "V1"), ("V3", "V1"), ("V3", "V2")]  # (more parts, fewer parts)
DEV_SEASONS = [SEASONS.index(s) for s in ("2022-23", "2023-24", "2024-25")]


def component_means(h, E) -> dict:
    """V1's components per player-GW (a double's fixtures summed) against the same parts of total_points, from the
    dev-season rows of that player and GW (0 when he has no row). DC is 0 in these seasons; misc is the rest."""
    d, r, q = h.d, h.d.r, E["q"]
    s, pos = r["season"].astype(int), r["pos"].astype(int)
    mn = np.nan_to_num(r["minutes"])
    real = {"ts_app": np.where(mn >= 60, 2.0, np.where(mn > 0, 1.0, 0.0)),
            "ts_goal": r["goals_scored"] * T.GOAL_PTS[s, pos], "ts_assist": T.ASSIST_PTS * r["assists"],
            "ts_cs": r["clean_sheets"] * T.CS_PTS[pos], "ts_gc": -((pos <= 1) * (r["goals_conceded"] // 2)),
            "ts_saves": (pos == 0) * (r["saves"] // 3), "ts_bonus": r["bonus"], "ts_dc": np.zeros(len(mn))}
    real["ts_misc"] = r["total_points"] - sum(real.values())
    real["appearances"], real["appearances_60"] = (mn > 0).astype(float), (mn >= 60).astype(float)
    ekey = (E["p"].astype(np.int64) * 10 + E["season"]) * 100 + E["gw"]
    dkey = (d.pidx.astype(np.int64) * 10 + s) * 100 + r["gw"].astype(int)
    u = np.unique(ekey)
    keep = np.isin(s, DEV_SEASONS) & np.isin(dkey, u)
    at, ei = np.searchsorted(u, dkey[keep]), np.searchsorted(u, ekey)
    act = {k: np.bincount(at, v[keep], minlength=len(u))[ei] for k, v in real.items()}
    assert np.allclose(sum(act[k] for k in C), E["y"]), "components must add up to the target"
    Xq = h.X([*C, "ts_papp", "ts_p60"], E)
    pred = {k: np.bincount(q["row"], Xq[:, i], minlength=len(E["y"])) for i, k in enumerate(C)}
    pred["appearances"] = np.bincount(q["row"], Xq[:, len(C)], minlength=len(E["y"]))
    pred["appearances_60"] = np.bincount(q["row"], Xq[:, len(C) + 1], minlength=len(E["y"]))
    out = {}
    for name, sel in (("all", np.ones(len(E["y"]), bool)), *((pn, E["pos"] == pi) for pi, pn in enumerate(POSITIONS))):
        out[name] = {"rows": int(sel.sum()), **{k: {"pred": float(pred[k][sel].mean()), "actual": float(act[k][sel].mean())}
                                                 for k in pred}}
    return out


def main() -> None:
    t0 = time.time()
    h = Harness()
    cuts = cutoffs(h.d, "dev")
    E = h.eval_rows(cuts)
    runs = {name: h.run(spec, E) for name, spec in SPECS.items()}
    P = {name: r["pred"] for name, r in runs.items()}
    Mx = {name: report_metrics(E, p) for name, p in P.items()}
    calib = {name: calib_by_pos(E, p) for name, p in P.items()}
    asof = [check_asof(h, T.NAMES, cuts[i]) for i in (0, len(cuts) // 2, len(cuts) - 1)]
    r2_mse = R2["metrics_dev"][R2["winner"]["name"]]["mse"]
    repro = {"r2_winner": R2["winner"]["name"], "r2_mse": r2_mse, "r4_base_mse": Mx["base"]["mse"],
             "abs_diff": abs(Mx["base"]["mse"] - r2_mse)}
    comps = component_means(h, E)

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
               "R4 fails: base stays; second failed rung in a row (R3), so the improvement rungs stop "
               "(PROTOCOL section 6)")
    decision = {"passing_vs_base": passing, "steps": steps, "winner": winner, "outcome": outcome}

    runtime = time.time() - t0
    fitinfo = {name: {k: v for k, v in r.items() if k != "pred"} for name, r in runs.items()}
    path = write_results("r4", {
        "rung": "R4", "runtime_s": runtime, "specs": SPECS, "dev_cutoffs": len(cuts), "eval_rows": int(len(E["y"])),
        "base_reproduces_r2": repro, "asof_checks": asof, "fit": fitinfo, "metrics_dev": Mx,
        "calibration_h1_by_position": calib, "vs_base": vs_base, "nested": nested, "decision": decision,
        "v1_component_means_dev": comps, "winner": {"name": winner, "spec": SPECS[winner]}, "yardsticks": YARDSTICKS})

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
              f"{m['mean_actual']:.3f} captain {m['captain_mean_pts']:.3f} rmse_cat {m['rmse_category_h1']} "
              f"n_cat {m['n_category_h1']}")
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
    for name, c in comps.items():
        print(f"V1 components {name} (rows {c['rows']}), pred/actual: " + "; ".join(
            f"{k.removeprefix('ts_')} {v['pred']:.3f}/{v['actual']:.3f}" for k, v in c.items() if k != "rows"))
    print(f"decision {decision}")
    print(f"runtime {runtime:.1f}s -> {path}")


if __name__ == "__main__":
    main()
