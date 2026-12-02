"""Exploratory probe, not a rung (no adoption decision). Dev cutoffs only, holdout untouched.
Q1: would an ensemble of the mean help? Models: base (R4 V2 ridge), lgbm (R5 V2), ts_only (ridge on ts_xp), B0,
    5 bootstrap ridges. Error correlations; equal average base+lgbm; a stack fitted forward-only
    (weights from earlier dev seasons, scored on 2023-24 and 2024-25).
Q2: how big is the uncertainty? Epistemic: bootstrap spread and model disagreement vs the error.
    Aleatoric: outcome spread per xP bin (h=1); 80% intervals from forward-only empirical quantiles per position x bin.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))

import numpy as np  # noqa: E402

import learners  # noqa: E402, F401
import minutes  # noqa: E402, F401
import team_share  # noqa: E402, F401
from evaluate import RESULTS, Harness, cutoffs, dm, report_metrics  # noqa: E402

BASE = json.loads((RESULTS / "r4.json").read_text())["winner"]["spec"]
h = Harness()
cuts = cutoffs(h.d, "dev")
E = h.eval_rows(cuts)
specs = {"B0": {"features": ["pts_last10"], "learner": "last10"}, "base": BASE,
         "lgbm": {"features": BASE["features"], "learner": "lgbm"},
         "ts_only": {"features": ["ts_xp"], "learner": "ridge", "lam": 1.0}}
for s in range(5):
    specs[f"boot{s}"] = {**BASE, "bootstrap": s}
P = {k: h.run(v, E)["pred"] for k, v in specs.items()}
y, season, pos, hh, n = E["y"], E["season"], E["pos"], E["h"], E["n"]
out = {"rows": int(len(y)), "cutoffs": len(cuts)}

# Q1 ------------------------------------------------------------------
names = ["base", "lgbm", "ts_only", "B0"]
err = np.array([P[k] - y for k in names])
out["mse"] = {k: float(np.mean((P[k] - y) ** 2)) for k in names}
out["error_corr"] = {f"{a}~{b}": float(np.corrcoef(err[i], err[j])[0, 1])
                     for i, a in enumerate(names) for j, b in enumerate(names) if i < j}
seasons = sorted(set(season.tolist()))
later = season > seasons[0]
avg = (P["base"] + P["lgbm"]) / 2
stack = np.full(len(y), np.nan)
weights = {}
for s in seasons[1:]:
    tr, te = season < s, season == s
    Z = np.c_[np.ones(len(y)), *[P[k] for k in names]]
    w, *_ = np.linalg.lstsq(Z[tr], y[tr], rcond=None)
    stack[te] = Z[te] @ w
    weights[int(s)] = dict(zip(["intercept", *names], map(float, w)))
out["stack_weights"] = weights
def cmp(pred, sel, label):
    r = dm(E, P["base"], pred, sel=sel)
    mb, mn = np.mean((P["base"][sel] - y[sel]) ** 2), np.mean((pred[sel] - y[sel]) ** 2)
    return {"label": label, "mse_base": float(mb), "mse_new": float(mn), "change_pct": float((mn / mb - 1) * 100),
            "p_one_sided": float(r["p_one_sided"])}
allrows = np.ones(len(y), bool)
out["ensembles"] = [cmp(avg, allrows, "avg(base,lgbm), all dev"), cmp(avg, later, "avg(base,lgbm), later seasons"),
                    cmp(stack, later, "forward stack of 4, later seasons")]
mb, ma = report_metrics(E, P["base"]), report_metrics(E, avg)
out["avg_vs_base_secondary"] = {k: [mb[k], ma[k]] for k in ("spearman3", "capture_pct", "captain_mean_pts")}

# Q2 epistemic --------------------------------------------------------
B = np.array([P[f"boot{s}"] for s in range(5)])
bsd = B.std(0, ddof=1)
res = P["base"] - y
out["bootstrap_sd"] = {"mean": float(bsd.mean()), "p90": float(np.quantile(bsd, 0.9)), "max": float(bsd.max()),
                       "resid_sd": float(res.std()),
                       "mean_sd_n_le_10": float(bsd[n <= 10].mean()), "mean_sd_n_gt_10": float(bsd[n > 10].mean())}
dis = np.abs(P["base"] - P["lgbm"]) + np.abs(P["base"] - P["ts_only"])
top = dis >= np.quantile(dis, 0.9)
out["disagreement"] = {"corr_with_abs_resid": float(np.corrcoef(dis, np.abs(res))[0, 1]),
                       "mse_top_decile_disagreement": float(np.mean(res[top] ** 2)),
                       "mse_rest": float(np.mean(res[~top] ** 2)),
                       "mean_pred_top": float(P["base"][top].mean()), "mean_pred_rest": float(P["base"][~top].mean())}

# Q2 aleatoric --------------------------------------------------------
m1 = hh == 1
edges = [1, 2, 3, 4, 5, 6]
bins = np.digitize(P["base"], edges)
lab = ["<1", "1-2", "2-3", "3-4", "4-5", "5-6", ">=6"]
tab = []
for b in range(len(lab)):
    s = m1 & (bins == b)
    if s.sum() < 30:
        continue
    yy = y[s]
    tab.append({"xP": lab[b], "n": int(s.sum()), "mean_pred": float(P["base"][s].mean()), "mean_y": float(yy.mean()),
                "sd_y": float(yy.std()), "p_le_1": float((yy <= 1).mean()), "p_ge_5": float((yy >= 5).mean()),
                "p_ge_10": float((yy >= 10).mean()), "q10": float(np.quantile(yy, 0.1)), "q50": float(np.median(yy)),
                "q90": float(np.quantile(yy, 0.9))})
out["outcome_by_xP_h1"] = tab
cov, width, nrow = 0, 0.0, 0
for s in seasons[1:]:
    tr, te = m1 & (season < s), m1 & (season == s)
    for p_ in range(4):
        for b in range(len(lab)):
            a, t = tr & (pos == p_) & (bins == b), te & (pos == p_) & (bins == b)
            if t.sum() == 0:
                continue
            src = a if a.sum() >= 30 else tr & (bins == b)
            lo, hi = np.quantile(y[src], [0.1, 0.9])
            cov += int(((y[t] >= lo) & (y[t] <= hi)).sum())
            width += float((hi - lo) * t.sum())
            nrow += int(t.sum())
out["interval80_forward"] = {"rows": nrow, "coverage": cov / nrow, "mean_width": width / nrow}
(HERE / "ensemble_probe.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
