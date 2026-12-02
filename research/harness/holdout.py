"""
Must run at commit 10a98a4 (parent of 318a375): it imports populate.HistoricTeam, and Team has no strength field.
Phase 3 - holdout, run once. Spec frozen 2026-12-02 by the orchestrator, before the run.
Model: research/results/final_spec.json (R4 V2: ridge lambda=1 on the 21 listed features, all-player training).
  Before running, verify that every module's SHA-256 matches final_spec.json "module_sha256"; on any mismatch, stop.
Cutoffs: kind "holdout" (2025-26 GW20-38 + 2026-27 GW1-10), via cutoffs(d, "holdout", holdout=True), one run only.
Compared on identical rows: the final model; B0 (mean of the last 10 rows); and, as a reference, the production
  per-player network (ref_mlp.py logic) wherever it can run.
Report: every PROTOCOL section 4 metric per model (MSE, MSE per h, Spearman3, capture, captain points, top-decile bias,
  calibration slopes per position, Pearson h1, OpenFPL category RMSEs, regulars MSE/Spearman); DM final vs B0 and
  final vs network (Newey-West lag 2); the absolute gate (slopes in [0.9, 1.1], |top-decile bias| <= 0.3); per-position
  mean predicted vs actual; the same table split into the 2025-26 part and the 2026-27 part.
Pass rule for integration: the final model beats B0 on holdout MSE with one-sided DM p < 0.01. Otherwise report and stop.
The result is final either way: no model, feature or parameter changes after this run.
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import json
import multiprocessing
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
FINAL = json.loads((ROOT / "research" / "results" / "final_spec.json").read_text())
SHA = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in FINAL["module_sha256"]}
if SHA != FINAL["module_sha256"]:  # before any harness module is imported or any data is read
    sys.exit(f"module SHA-256 mismatch, stopping: {[p for p in SHA if SHA[p] != FINAL['module_sha256'][p]]}")

import numpy as np  # noqa: E402

import minutes  # noqa: E402,F401  registers mn_*
import ref_mlp  # noqa: E402  the production network's logic, reused as is
import team_share  # noqa: E402,F401  registers ts_*
from data import POSITIONS, SEASONS, VAASTAV, _read  # noqa: E402
from evaluate import YARDSTICKS, Harness, _json, cutoffs, dm, metrics, print_table, write_results  # noqa: E402
from r1 import calib_by_pos, criteria  # noqa: E402  A1 helpers
from r8 import gate  # noqa: E402  A1 absolute gate

# --dry: a few dev cutoffs instead of the holdout, so every step is exercised once without reading a holdout row;
# the last season is treated as blocked for the network and nothing is written.
DRY = "--dry" in sys.argv
WORKERS = 4
B0 = {"features": ["pts_last10"], "learner": "last10"}


def loader_check(si: int) -> str | None:
    """None if production's populate can validate the season's teams.csv rows (HistoricTeam), else why not."""
    import pydantic

    from lazyfpl.application.populate import HistoricTeam

    for row in _read(VAASTAV / SEASONS[si] / "teams.csv"):
        try:
            HistoricTeam.model_validate(row)
        except pydantic.ValidationError as e:
            err = e.errors()[0]
            return (f"lazyfpl/application/populate.py HistoricTeam.model_validate rejects {SEASONS[si]} teams.csv "
                    f"row {row.get('short_name')}: field {err['loc']}: {err['msg']} (input {err.get('input')!r})")
    return None


def report(E, pred, sel) -> dict:
    m = metrics(E, pred, sel)
    reg = metrics(E, pred, sel & E["regular"])
    m["regulars"] = {"rows": reg["rows"], "mse": reg["mse"], "spearman3": reg["spearman3"]}
    return m


def calib(E, pred, sel) -> dict:
    return calib_by_pos({k: E[k][sel] for k in ("h", "pos", "y")}, pred[sel])


def main() -> None:
    t0 = time.time()
    h = Harness()
    d = h.d
    cuts = cutoffs(d, "dev")[33::8] if DRY else cutoffs(d, "holdout", holdout=True)
    E = h.eval_rows(cuts)
    n = len(E["y"])
    seasons = sorted({c[0] for c in cuts})
    runs = {"final": h.run(FINAL["spec"], E), "B0": h.run(B0, E)}
    P = {k: r["pred"] for k, r in runs.items()}

    # The production network wherever its loader can run (ref_mlp.py: no xP scored as 0).
    blocked = {si: err for si in seasons if (err := loader_check(si))}
    if DRY:
        blocked[seasons[-1]] = "dry run: treated as blocked"
    net_cuts = [ci for ci, c in enumerate(cuts) if c[0] not in blocked]
    tasks = [(ci, cuts[ci], [(int(e), int(E["p"][e]), int(E["gw"][e]), int(E["team"][e]))
                             for e in np.flatnonzero(E["cut"] == ci)]) for ci in net_cuts]
    net, has = np.zeros(n), np.zeros(n, bool)
    per_cut, counts = {}, collections.Counter()
    t1 = time.time()
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(WORKERS, mp_context=ctx, initializer=ref_mlp._init) as ex:
        for ci, out, cnt, info in ex.map(ref_mlp.predict_cut, tasks):
            e = np.fromiter(out, int, len(out))
            net[e] = np.fromiter(out.values(), float, len(out))
            has[e] = True
            counts.update(cnt)
            per_cut[ci] = {"cutoff": [SEASONS[cuts[ci][0]], cuts[ci][1]], **cnt, **info,
                           "rows": int((E["cut"] == ci).sum()), "rows_predicted": len(out)}
            print(f"network cut {per_cut[ci]['cutoff']} players {cnt['players']} trained {cnt['trained']} "
                  f"rows {per_cut[ci]['rows']}/{len(out)} train {info['train_s']:.1f}s", flush=True)
    net_s = time.time() - t1
    P["network"] = net
    net_rows = np.isin(E["season"], [si for si in seasons if si not in blocked])

    parts = {"all": np.ones(n, bool), **{SEASONS[si]: E["season"] == si for si in seasons}}
    M, C = {}, {}
    for part, sel in parts.items():
        models = ["final", "B0", *(["network"] if has.any() and not (sel & ~net_rows).any() else [])]
        M[part] = {m: report(E, P[m], sel) for m in models}
        C[part] = {m: calib(E, P[m], sel) for m in models}
    tests = {"final_vs_B0": dm(E, P["B0"], P["final"]),
             **{f"final_vs_B0_{SEASONS[si]}": dm(E, P["B0"], P["final"], parts[SEASONS[si]]) for si in seasons}}
    crit = {"final_vs_B0": criteria(M["all"]["B0"], M["all"]["final"], tests["final_vs_B0"]["p_one_sided"])}
    if has.any():
        M["network_predicted_rows"] = {m: report(E, P[m], has) for m in ("final", "B0", "network")}
        C["network_predicted_rows"] = {m: calib(E, P[m], has) for m in ("final", "B0", "network")}
        tests["final_vs_network"] = dm(E, P["network"], P["final"], net_rows)
        tests["final_vs_network_predicted_rows"] = dm(E, P["network"], P["final"], has)
        crit["final_vs_network"] = criteria(report(E, P["network"], net_rows), report(E, P["final"], net_rows),
                                            tests["final_vs_network"]["p_one_sided"])
    gates = {part: gate(M[part]["final"]) for part in parts}
    r = tests["final_vs_B0"]
    beats = M["all"]["final"]["mse"] < M["all"]["B0"]["mse"]
    passed = bool(beats and r["p_one_sided"] < 0.01)
    decision = {"final_mse": M["all"]["final"]["mse"], "B0_mse": M["all"]["B0"]["mse"],
                "mse_change_pct": 100 * (M["all"]["final"]["mse"] / M["all"]["B0"]["mse"] - 1),
                "dm_p_one_sided": r["p_one_sided"], "final_beats_B0_mse": beats, "pass": passed,
                "outcome": "pass: integrate the final model (Phase 4)" if passed else "fail: report and stop"}
    coverage = {"loader_blocked": {SEASONS[si]: err for si, err in blocked.items()},
                "cutoffs_run": [[SEASONS[cuts[ci][0]], cuts[ci][1]] for ci in net_cuts],
                "cutoffs_not_run": [[SEASONS[c[0]], c[1]] for ci, c in enumerate(cuts) if ci not in net_cuts],
                "rows": n, "rows_in_seasons_run": int(net_rows.sum()), "rows_predicted": int(has.sum()),
                "share_of_all_rows": float(has.mean()),
                "share_of_rows_in_seasons_run": float(has[net_rows].mean()) if net_rows.any() else None,
                "share_of_regulars_in_seasons_run": float(has[net_rows & E["regular"]].mean()) if net_rows.any() else None,
                "counts": dict(counts), "per_cutoff": per_cut}
    stats = {SEASONS[si]: {"cutoffs": [c[1] for c in cuts if c[0] == si], "rows": int(parts[SEASONS[si]].sum()),
                           "max_target_gw": int(E["gw"][parts[SEASONS[si]]].max())} for si in seasons}
    runtime = time.time() - t0
    payload = {"phase": 3, "dry_run": DRY, "spec_docstring": __doc__, "final_spec": FINAL,
               "hash_check": {"module_sha256": SHA, "match": True},
               "ref_mlp_sha256": hashlib.sha256((HERE / "ref_mlp.py").read_bytes()).hexdigest(),
               "runtime_s": runtime, "network_wall_s": net_s, "workers": WORKERS, "n_cutoffs": len(cuts),
               "eval_rows": n, "by_season": stats, "eval_stats": E["stats"],
               "fit": {k: {a: b for a, b in v.items() if a != "pred"} for k, v in runs.items()},
               "metrics": M, "calibration_h1_by_position": C, "dm": tests, "criteria_informative_A1": crit,
               "absolute_gate_final": gates, "network_coverage": coverage, "decision": decision,
               "yardsticks": YARDSTICKS}
    if DRY:
        json.dumps(_json(payload))  # serialisable; nothing written
        Ed = h.eval_rows(cutoffs(d, "dev"))
        mse = float(((h.run(FINAL["spec"], Ed)["pred"] - Ed["y"]) ** 2).mean())
        print(f"dry: final model dev MSE {mse!r}, final_spec dev_mse {FINAL['dev_mse']!r}, "
              f"equal {mse == FINAL['dev_mse']}")
    else:
        print(f"-> {write_results('holdout', payload)}", flush=True)

    print(f"hash check: all {len(SHA)} modules match final_spec.json; ref_mlp.py {payload['ref_mlp_sha256']}")
    print(f"cutoffs {len(cuts)}, eval rows {n}, by season {stats}")
    print(f"fit {payload['fit']}")
    for part, mm in M.items():
        print(f"--- {part}")
        print_table(mm)
        for name, m in mm.items():
            print(f"{name}: rows {m['rows']} pearson_h1 {m['pearson_h1']:.4f} mean_pred {m['mean_pred']:.3f} "
                  f"mean_actual {m['mean_actual']:.3f} captain {m['captain_mean_pts']:.3f} "
                  f"rmse_cat {m['rmse_category_h1']} n_cat {m['n_category_h1']}")
        for name, c in C[part].items():
            print(f"calib h1 {name}: " + "  ".join(f"{k} slope {v['slope']:.3f} pred {v['mean_pred']:.3f} "
                                                   f"act {v['mean_actual']:.3f}" for k, v in c.items()))
    for k, t in tests.items():
        print(f"DM {k}: dMSE(base-new) {t['mean_diff']:+.4f} SE {t['se']:.4f} stat {t['stat']:.2f} "
              f"p {t['p_one_sided']:.3g} cutoffs {t['n_cutoffs']}")
    for k, c in crit.items():
        print(f"A1 criteria (informative) {k}: " + str({a: b for a, b in c.items() if a[0].isdigit()})
              + f" mse {c['mse_change_pct']:+.3f}% spearman {c['spearman3_change']:+.4f} capture {c['capture_change_pt']:+.2f}")
    for part, g in gates.items():
        print(f"gate final {part}: pass {g['pass']} slopes {g['slopes']} bias {g['top_decile_bias_h1']:+.3f}")
    cov = {k: v for k, v in coverage.items() if k != "per_cutoff"}
    print(f"network coverage {cov}")
    print(f"decision {decision}")
    print(f"runtime {runtime:.1f}s (network {net_s:.1f}s, {WORKERS} workers)")


if __name__ == "__main__":
    main()
