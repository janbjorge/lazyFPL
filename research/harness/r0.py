"""
R0 - harness and power. Spec frozen 2026-12-01 by the orchestrator, before the first run.

Models:
  B0: per-fixture prediction = mean total_points of the player's last 10 rows before the deadline (fewer if not available); no fit.
  B1: ridge, lambda=1 on window-standardised features (intercept unpenalised), features
      [pts_ew12, min_ew1, home, str_team, str_opp, str_diff, pos_GKP, pos_DEF, pos_MID, pos_FWD],
      trained on every population-eligible player-fixture row that kicked off before the deadline.
Questions and pass conditions:
  Q1 reproduction: B1 on the old pool (codes in live_codes, regulars mtm3 >= 60, all 3 horizons non-blank,
     2024-25 cutoffs GW8-35), RMSE of 3-GW sums. Pass if within +-2% of 5.834 (EVIDENCE.md section 3; the old unit
     was 3 fixtures and the old data had survivorship, so a small gap is expected). Outside +-2%: explain the gap.
  Q2 baselines: B0 and B1 on dev cutoffs, clean population: every PROTOCOL.md section 4 metric; DM test B1 vs B0.
  Q3 power: A/A = B1 vs B1 trained on a bootstrap resample (with replacement, seed 0) of each window's training rows.
     Report the HAC SE of the per-cutoff mean loss difference and MDE = 2.8 x SE as % of B1 MSE; also the SE of B1 vs B0.
  Q4 training population: B1 trained on all players vs B1 trained only on players whose code is in live_codes, both
     scored on the same clean population. Adoption rule with all-player training as the change. If it passes,
     Phase 4 must keep departed players in lazyfpl's data.
  Q5 leak self-check: B1 plus feature leak_target (the row's own total_points). Pass if its MSE < 50% of B1's MSE.
No other variants.
"""

from __future__ import annotations

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from data import SEASONS  # noqa: E402
from evaluate import (YARDSTICKS, Harness, adoption, check_asof, cutoffs, dm, holm, print_table,  # noqa: E402
                      report_metrics, sums3, write_results)

OLD_RMSE3 = 5.834  # EVIDENCE.md section 3
OLD_POOL = {"player_cutoffs": 3514, "mean_actual_3": 8.87}  # EVIDENCE.md section 1 (MLP table pool)
DATA_MD_ROWS = {"2020-21": 24365, "2021-22": 25447, "2022-23": 26505, "2023-24": 29725, "2024-25": 27605,
                "2025-26": 29757, "2026-27": 6562}  # DATA.md section 2
B1F = ["pts_ew12", "min_ew1", "home", "str_team", "str_opp", "str_diff", "pos_GKP", "pos_DEF", "pos_MID", "pos_FWD"]
SPECS = {
    "B0": {"features": ["pts_last10"], "learner": "last10"},
    "B1": {"features": B1F, "learner": "ridge", "lam": 1.0},
    "B1_boot": {"features": B1F, "learner": "ridge", "lam": 1.0, "bootstrap": 0},
    "B1_live": {"features": B1F, "learner": "ridge", "lam": 1.0, "train_filter": "live"},
    "B1_leak": {"features": [*B1F, "leak_target"], "learner": "ridge", "lam": 1.0},
}


def main() -> None:
    t0 = time.time()
    h = Harness()
    d = h.d
    rows = {}
    for si, s in enumerate(SEASONS):
        dropped = sum(v for k, v in d.dropped.items() if k.startswith(s))
        rows[s] = {"data_md": DATA_MD_ROWS[s], "raw": d.raw_rows[s], "dropped": dropped,
                   "loaded": int((d.r["season"] == si).sum()),
                   "training_eligible": int((h.train_ok & (d.r["season"] == si)).sum())}
        assert rows[s]["raw"] == DATA_MD_ROWS[s] and rows[s]["loaded"] == rows[s]["raw"] - dropped, rows[s]
    guard = {}
    for kw in ({}, {"holdout": True}):
        try:
            cutoffs(d, "holdout", **kw)
            guard[f"holdout={bool(kw)}"] = "allowed"
        except PermissionError:
            guard[f"holdout={bool(kw)}"] = "refused"
    assert set(guard.values()) == {"refused"}, guard

    cuts = cutoffs(d, "dev")
    E = h.eval_rows(cuts)
    st = E["stats"]
    per_cut = {k: [int(np.min([s[k] for s in st])), float(np.median([s[k] for s in st])),
                   int(np.max([s[k] for s in st]))] for k in ("players", "rows", "blank_rows", "full3_players")}
    runs = {name: h.run(spec, E) for name, spec in SPECS.items()}
    P = {name: r["pred"] for name, r in runs.items()}
    M = {name: report_metrics(E, p) for name, p in P.items()}
    asof = check_asof(h, [*B1F, "pts_last10", "team_gf_10", "opp_xga_10"], cuts[len(cuts) // 2])

    # Q1: the old pool
    cut_gw = np.array([c[1] for c in cuts])[E["cut"]]
    s24 = SEASONS.index("2024-25")
    old = (E["season"] == s24) & (cut_gw >= 8) & (cut_gw <= 35) & E["live"] & E["regular"] & (E["n"] >= 3)
    _, _, ps, ys = sums3(E, P["B1"], old)
    rmse3 = float(np.sqrt(((ps - ys) ** 2).mean()))
    _, _, ps0, _ = sums3(E, P["B0"], old)
    q1 = {"rmse3_B1": rmse3, "target": OLD_RMSE3, "gap_pct": 100 * (rmse3 / OLD_RMSE3 - 1),
          "pass": abs(rmse3 / OLD_RMSE3 - 1) <= 0.02, "player_cutoffs": int(len(ps)),
          "mean_actual_3": float(ys.mean()), "mean_pred_3": float(ps.mean()),
          "rmse3_B0": float(np.sqrt(((ps0 - ys) ** 2).mean())), "old_pool": OLD_POOL}
    # Q2
    dm21 = dm(E, P["B0"], P["B1"])
    q2 = {"B0": M["B0"], "B1": M["B1"], "dm_B1_vs_B0": dm21,
          "adoption_B1_vs_B0_informative": adoption(M["B0"], M["B1"], dm21["p_one_sided"])}
    # Q3
    aa = dm(E, P["B1"], P["B1_boot"])
    q3 = {"aa": aa, "se_aa": aa["se"], "mde_pct_of_B1_mse": 100 * 2.8 * aa["se"] / M["B1"]["mse"],
          "se_B1_vs_B0": dm21["se"], "mde_pct_B1_vs_B0_se": 100 * 2.8 * dm21["se"] / M["B1"]["mse"],
          "B1_boot": M["B1_boot"]}
    # Q4: change = all-player training (B1); base = live-only training
    dm4 = dm(E, P["B1_live"], P["B1"])
    p4 = holm([dm4["p_one_sided"]])[0]
    q4 = {"B1_live": M["B1_live"], "dm_all_vs_live": dm4, "p_holm": p4,
          "criteria": adoption(M["B1_live"], M["B1"], p4)}
    q4["pass"] = q4["criteria"]["adopt"]
    # Q5
    ratio = M["B1_leak"]["mse"] / M["B1"]["mse"]
    q5 = {"mse_B1_leak": M["B1_leak"]["mse"], "mse_B1": M["B1"]["mse"], "ratio": ratio, "pass": ratio < 0.5}

    runtime = time.time() - t0
    fit = {name: {k: v for k, v in r.items() if k != "pred"} for name, r in runs.items()}
    path = write_results("r0", {
        "rung": "R0", "runtime_s": runtime, "specs": SPECS, "data_rows": rows, "dropped": dict(d.dropped),
        "holdout_guard": guard, "asof_check": asof, "dev_cutoffs": len(cuts), "eval_rows": int(len(E["y"])),
        "per_cutoff_min_median_max": per_cut, "per_cutoff": st, "fit": fit, "metrics_dev": M,
        "Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5, "yardsticks": YARDSTICKS})

    print(f"data rows ok: {rows}")
    print(f"dropped {dict(d.dropped)}; holdout guard {guard}; as-of check pass={asof['pass']}")
    print(f"dev cutoffs {len(cuts)}, eval rows {len(E['y'])}, per cutoff min/median/max {per_cut}")
    print(f"fit {fit}")
    print_table(M)
    print(f"Q1 old pool: B1 RMSE3 {rmse3:.3f} vs {OLD_RMSE3} ({q1['gap_pct']:+.1f}%) pass={q1['pass']}; "
          f"{q1['player_cutoffs']} player-cutoffs, mean actual {q1['mean_actual_3']:.2f}, B0 RMSE3 {q1['rmse3_B0']:.3f}")
    print(f"Q2 DM B1 vs B0: dMSE {dm21['mean_diff']:+.3f} SE {dm21['se']:.3f} p {dm21['p_one_sided']:.2e}")
    print(f"Q3 A/A: dMSE {aa['mean_diff']:+.4f} SE {aa['se']:.4f} -> MDE {q3['mde_pct_of_B1_mse']:.2f}% of B1 MSE; "
          f"SE B1 vs B0 {dm21['se']:.4f}")
    print(f"Q4 all vs live training: dMSE {dm4['mean_diff']:+.4f} SE {dm4['se']:.4f} p {dm4['p_one_sided']:.3g}; "
          f"criteria {q4['criteria']}")
    print(f"Q5 leak: MSE {q5['mse_B1_leak']:.3f} / {q5['mse_B1']:.3f} = {ratio:.3f} pass={q5['pass']}")
    print(f"runtime {runtime:.1f}s -> {path}")


if __name__ == "__main__":
    main()
