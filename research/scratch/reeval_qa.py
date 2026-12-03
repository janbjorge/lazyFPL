"""QA of the re-evaluation probes (2026-12-02). Exploratory, NOT a rung. The holdout (2025-26 GW20+, 2026-27) is
never scored and none of its snapshots is read.

1. Isolation: scramble every outcome at or after a cutoff; nothing used before it may change (training rows of the
   own-kickoff and per-horizon sets, eval population, eval features). A feature that leaks must fail the same test.
2. Timing: every target fixture kicks off at or after its cutoff, so no target can be a training row.
3. Targets: each eval row's points against an independent source, the change in fplcache's cumulative total_points
   between the snapshots before and after the gameweek.
4. Selection: the specs picked on dev, unchanged, on the rule-change cutoffs (2025-26 GW1-19), which no availability
   variant was scored on; and the dev gain season by season.
Run: uv run --no-project --with numpy python -I research/scratch/reeval_qa.py
"""

from __future__ import annotations

import copy
import json
import lzma
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import reeval as R  # noqa: E402  (puts research/harness on sys.path)

from data import SEASONS  # noqa: E402
from evaluate import Harness, cutoffs, dm, report_metrics  # noqa: E402

AV = [*R.BASE, "av_cop", "av_x_ts_xp", "av_x_pts_ew12", "av_x_min_ew1"]
RICH = [*AV, "av_st_i", "av_st_d", "av_st_s", "av_st_u", "av_fresh_pts_ew12", "av_fresh_ts_xp", "av_tin", "av_tout"]
EVERY = [*RICH, "av_ep", "nz_logsel", "nz_value", "nz_seas", "sh_pts12_k5", "sh_n", "rest_days"]
RHO = {1: 1.0, 2: 0.6, 3: 0.5}  # picked on dev by reeval.py; fixed here


def scrambled(h: Harness, T: float) -> Harness:
    """As evaluate.check_asof: random values in every outcome column of rows and matches at or after T."""
    d, rng = h.d, np.random.default_rng(0)
    d2 = copy.copy(d)
    d2.r, d2.m = dict(d.r), dict(d.m)
    fut, mfut = d.r["kickoff"] >= T, d.m["kickoff"] >= T
    for k, v in d.r.items():
        if v.dtype.kind == "f" and k != "kickoff":
            d2.r[k] = np.where(fut, rng.integers(0, 120, len(v)).astype(float), v)
    for k in ("gf", "ga", "xgf", "xga"):
        d2.m[k] = np.where(mfut, rng.random(len(mfut)) * 5, d.m[k])
    return Harness(d2)


def isolation(L: R.Lab, ci: int, names: list[str]) -> dict:
    cut = L.cuts[ci]
    T = cut[2]
    L2 = R.Lab(scrambled(L.h, T), cuts=[cut])
    same = lambda a, b: bool(a.shape == b.shape and np.allclose(a, b, equal_nan=True))  # noqa: E731
    out = {"cutoff": [SEASONS[cut[0]], cut[1]], "features": len(names)}
    (X1, y1, t1), (X2, y2, t2) = L.std(names)[0], L2.std(names)[0]
    out["own_kickoff_rows"] = int((t1 < T).sum())
    out["own_kickoff_same"] = same(X1[t1 < T], X2[t2 < T]) and same(y1[t1 < T], y2[t2 < T])
    m1, m2 = L.matched(names), L2.matched(names)
    for hz in (1, 2, 3):
        (X1, y1, t1), (X2, y2, t2) = m1[hz], m2[hz]
        out[f"horizon{hz}_same"] = same(X1[t1 < T], X2[t2 < T]) and same(y1[t1 < T], y2[t2 < T])
    a, b = L.bounds[ci], L.bounds[ci + 1]
    rows = L.E["cut"] == ci
    out["eval_rows"] = int(rows.sum())
    out["eval_population_same"] = bool(np.array_equal(L.E["p"][rows], L2.E["p"]) and
                                       np.array_equal(L.E["gw"][rows], L2.E["gw"]))
    out["eval_features_same"] = same(L.h.X(names, L.E)[a:b], L2.h.X(names, L2.E))
    out["pass"] = all(v for k, v in out.items() if k.endswith("_same"))
    return out


def timing(h: Harness, cuts) -> dict:
    """Earliest kickoff of each target gameweek minus the cutoff time: negative means a target is a training row."""
    d, m = h.d, h.d.m
    worst, bad = np.inf, []
    for si, g, T, gmax in cuts:
        for gt in range(g, min(g + 3, gmax + 1)):
            ko = m["kickoff"][(m["season"] == si) & (m["gw"] == gt)]
            if len(ko):
                worst = min(worst, float(ko.min() - T))
                if ko.min() < T:
                    bad.append([SEASONS[si], g, gt, float((ko.min() - T) / 3600)])
    return {"cutoffs": len(cuts), "min_seconds_target_after_cutoff": worst, "targets_before_cutoff": bad}


def cumulative(season: str, gw: int) -> dict[int, int] | None:
    name = "season_end" if gw == 39 else f"gw{gw:02d}"
    path = R.SNAP_DIR / season / f"{name}.json.xz"
    if not path.exists():
        return None
    return {e["code"]: e["total_points"] for e in json.loads(lzma.open(path).read())["elements"]}


def targets(L: R.Lab, last: dict[str, int]) -> dict:
    """last: season -> last snapshot gameweek allowed (39 = season end)."""
    E, d = L.E, L.h.d
    cache: dict = {}

    def snap(s: int, g: int) -> dict[int, int] | None:
        if (s, g) not in cache:
            cache[s, g] = cumulative(SEASONS[s], g) if g <= last[SEASONS[s]] else None
        return cache[s, g]

    diff, missing, no_snap = [], 0, 0
    for s, g, code, y in zip(E["season"].tolist(), E["gw"].tolist(), E["code"].tolist(), E["y"].tolist()):
        after, before = snap(s, g + 1), ({} if g == 1 else snap(s, g))  # the GW1 snapshot holds last season's totals
        if after is None or before is None:
            no_snap += 1
        elif code not in after or (g > 1 and code not in before):
            missing += 1
        else:
            diff.append(after[code] - before.get(code, 0) - y)
    diff = np.array(diff)
    off = diff[diff != 0]
    return {"rows": int(len(E["y"])), "checked": int(len(diff)), "no_snapshot": no_snap, "player_not_in_snapshot": missing,
            "equal": int((diff == 0).sum()), "equal_share": float((diff == 0).mean()),
            "mean_abs_diff_all": float(np.abs(diff).mean()), "mismatch_abs_le_3": int((np.abs(off) <= 3).sum()),
            "mismatch_abs_gt_3": int((np.abs(off) > 3).sum()),
            "duplicate_eval_rows": int(len(E["y"]) - len(set(zip(E["cut"].tolist(), E["p"].tolist(), E["gw"].tolist()))))}


def variants(L: R.Lab) -> dict[str, np.ndarray]:
    q = L.E["q"]
    cop, _, _ = R.snap_cols(L.h.f, q)
    c1 = np.where(np.isnan(cop), 1.0, cop)
    rho = np.array([RHO[int(z)] for z in L.qh])
    return {"base": L.run(R.BASE, L.std(R.BASE)),
            "hmatch": L.run(R.BASE, L.matched(R.BASE)),
            "post_decay_hmatch": L.run(R.BASE, L.matched(R.BASE), post=lambda pq: pq * (1 - (1 - c1) * rho)),
            "av_hmatch": L.run(AV, L.matched(AV)),
            "av_rich_hmatch": L.run(RICH, L.matched(RICH))}


def table(L: R.Lab, P: dict, sel=None) -> dict:
    out = {}
    for k, v in P.items():
        m = report_metrics(L.E, v) if sel is None else None
        e2 = (v - L.E["y"]) ** 2
        s = np.ones(len(e2), bool) if sel is None else sel
        t = dm(L.E, P["base"], v, sel=s)
        out[k] = {"mse": float(e2[s].mean()), "d_pct": 100 * float(e2[s].mean() / ((P["base"] - L.E["y"]) ** 2)[s].mean() - 1),
                  "p": t["p_one_sided"], "n_cutoffs": t["n_cutoffs"]}
        if m:
            out[k] |= {"spearman3": m["spearman3"], "capture": m["capture_pct"], "bias10": m["top_decile_bias_h1"],
                       "slopes": m["calibration_slope_h1"],
                       "slope_h": [R.slope(v[L.E["h"] == z], L.E["y"][L.E["h"] == z]) for z in (1, 2, 3)]}
        extra = ("" if not m else f" Sp3 {m['spearman3']:.3f} capt {m['capture_pct']:.1f} slopes "
                 + "/".join(f"{x:.2f}" for x in m["calibration_slope_h1"].values()) + " by h "
                 + "/".join(f"{x:.2f}" for x in out[k]["slope_h"]))
        print(f"   {k:18s} MSE {out[k]['mse']:.3f} ({out[k]['d_pct']:+.3f}%, p {out[k]['p']:.1e}){extra}")
    return out


def main() -> None:
    t0 = time.time()
    res: dict = {"note": "exploratory QA; holdout not scored, no holdout-period snapshot read"}
    R.SNAPS.update(R.load_snaps({"2025-26": 19}))
    h = Harness()
    dev, rule = R.Lab(h), R.Lab(h, kind="rulechange")
    print(f"dev rows {len(dev.E['y'])}, rulechange rows {len(rule.E['y'])}, snapshots {len(R.SNAPS)}")

    print("1 isolation (scramble the future)")
    res["isolation"] = [isolation(dev, ci, EVERY) for ci in (0, len(dev.cuts) // 2, len(dev.cuts) - 1)]
    res["isolation"].append(isolation(rule, len(rule.cuts) - 1, EVERY))
    for r in res["isolation"]:
        print("  ", r)
    neg = isolation(dev, len(dev.cuts) // 2, [*R.BASE, "leak_target"])
    res["isolation_negative_control"] = neg
    print("   negative control (a feature that is the answer), must fail:", {k: v for k, v in neg.items() if "same" in k or k == "pass"})
    assert not neg["pass"], "the isolation test cannot detect a leak"

    print("2 timing")
    res["timing"] = {"dev": timing(h, dev.cuts), "rulechange": timing(h, rule.cuts)}
    print("  ", res["timing"])

    print("3 targets against fplcache cumulative points")
    res["targets"] = {"dev": targets(dev, {s: 39 for s in SEASONS}),
                      "rulechange": targets(rule, {s: 39 for s in SEASONS} | {"2025-26": 20})}
    for k, v in res["targets"].items():
        print("  ", k, v)

    print("4a dev, season by season")
    P = variants(dev)
    res["dev"] = {"all": table(dev, P)}
    for si in sorted(set(dev.E["season"].tolist())):
        print("  ", SEASONS[si])
        res["dev"][SEASONS[si]] = table(dev, P, sel=dev.E["season"] == si)
    print("4b rule-change cutoffs (2025-26 GW1-19): specs fixed on dev, first time scored here")
    res["rulechange"] = table(rule, variants(rule))
    res["runtime_s"] = time.time() - t0
    pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"runtime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
