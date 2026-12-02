"""R2 build check, not a rung and not dev: the minutes parts fitted on 2020-21 rows, scored on 2021-22 rows.

Both seasons are training-only (PROTOCOL.md section 1). Rows: the training population (Harness.train_ok), each a
query as of its own kickoff, so its features use only earlier rows. Reports:
  1. as-of check (check_asof) of every minutes feature at a 2021-22 cutoff;
  2. Brier of P(appear) on all rows, P(60+ | appear) on appeared rows and P(60+) = P(appear) P(60+ | appear) on
     all rows, against "same as the last row" (the last row appeared / played 60+) and the 2020-21 base rate;
  3. calibration in deciles of each prediction;
  4. informative: per-row MSE of the hurdle xP (pts_features = PTS_F, and = all features) against ridge on the same
     features;
  5. smoke run of Harness.run with the learner on one 2021-22 cutoff (aux targets plumbed through).
Run: uv run --no-project --with numpy python -I research/harness/minutes_check.py
"""

from __future__ import annotations

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from data import SEASONS  # noqa: E402
from evaluate import Harness, _ridge_fit, _ridge_predict, check_asof  # noqa: E402
from minutes import hurdle_fit, hurdle_parts, hurdle_predict  # noqa: E402

POS = ["pos_GKP", "pos_DEF", "pos_MID", "pos_FWD"]
MIN_F = ["min_ew1", "min_ew3", "mn_app5", "mn_start5", "mn_long5", "mn_since", "mn_tchg", "mn_seas", "mn_value",
         "mn_logsel", *POS]
PTS_F = ["mn_ppa12", "pts_ew12", "home", "team_gf_10", "team_ga_10", "opp_gf_10", "opp_ga_10", *POS]
FEATS = list(dict.fromkeys([*MIN_F, *PTS_F]))
SPEC = {"learner": "minutes_hurdle", "features": FEATS, "appear_features": MIN_F, "m60_features": MIN_F,
        "pts_features": PTS_F, "lam": 1.0, "lam_logit": 1.0}


def brier(p, y):
    return float(((p - y) ** 2).mean())


def deciles(p, y):
    """(mean prediction, observed rate, rows) per decile of p."""
    edges = np.quantile(p, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
    return [(float(p[b == k].mean()), float(y[b == k].mean()), int((b == k).sum()))
            for k in range(10) if (b == k).any()]


def show(name, p, y, last, base):
    skill = 100 * (1 - brier(p, y) / brier(last, y))
    print(f"{name}: rows {len(y)}  Brier model {brier(p, y):.4f}  last-row {brier(last, y):.4f}  "
          f"base rate {brier(np.full(len(y), base), y):.4f}  skill vs last-row {skill:.1f}%")
    print("   decile  mean_pred  observed  rows")
    for k, (mp, ob, nr) in enumerate(deciles(p, y)):
        print(f"   {k:6d}  {mp:9.3f}  {ob:8.3f}  {nr:5d}")


def main() -> None:
    t0 = time.time()
    h = Harness()
    d = h.d
    s21 = SEASONS.index("2021-22")
    cut = (s21, 20, d.deadline[(s21, 20)], 38)
    asof = check_asof(h, [*FEATS, "mn_app3", "mn_ppa3"], cut)
    print(f"as-of check at 2021-22 GW20: pass={asof['pass']} {asof}")

    X = h.X(FEATS)
    y, mins = d.r["total_points"], d.r["minutes"]
    fit_rows = np.flatnonzero(h.train_ok & (d.r["season"] == 0))
    ev = np.flatnonzero(h.train_ok & (d.r["season"] == s21))
    model = hurdle_fit(X[fit_rows], y[fit_rows], SPEC, {"idx": fit_rows, "minutes": mins[fit_rows]})
    pa, p60, e59, e60 = hurdle_parts(model, X[ev])
    app, long = mins[ev] > 0, mins[ev] >= 60
    last = ev - 1  # train_ok rows have n >= 1, so the row before is the same player's
    lapp, llong = (mins[last] > 0).astype(float), (mins[last] >= 60).astype(float)
    fa, fl = mins[fit_rows] > 0, mins[fit_rows] >= 60
    print(f"fit rows 2020-21: {len(fit_rows)}  scored rows 2021-22: {len(ev)}")
    show("P(appear)", pa, app.astype(float), lapp, fa.mean())
    show("P(60+ | appear)", p60[app], long[app].astype(float), llong[app], fl[fa].mean())
    show("P(60+)", pa * p60, long.astype(float), llong, fl.mean())
    print(f"E[pts | 1-59] mean pred {e59[app & ~long].mean():.3f} actual {y[ev][app & ~long].mean():.3f}; "
          f"E[pts | 60+] mean pred {e60[long].mean():.3f} actual {y[ev][long].mean():.3f}")

    # informative: next-row xP, same features, ridge vs hurdle
    xp = hurdle_predict(model, X[ev])
    base = {"ridge_union": FEATS, "ridge_B1_no_str": ["pts_ew12", "min_ew1", "home", *POS]}
    for nm, cols in base.items():
        j = [FEATS.index(c) if c in FEATS else None for c in cols]
        Xi = X[:, j] if None not in j else h.X(cols)
        r = _ridge_predict(_ridge_fit(Xi[fit_rows], y[fit_rows], {"lam": 1.0}), Xi[ev])
        print(f"MSE {nm}: {((r - y[ev]) ** 2).mean():.4f} (mean pred {r.mean():.3f})")
    print(f"MSE minutes_hurdle: {((xp - y[ev]) ** 2).mean():.4f} "
          f"(mean pred {xp.mean():.3f}, actual {y[ev].mean():.3f})")
    aux = {"idx": fit_rows, "minutes": mins[fit_rows]}
    xa = hurdle_predict(hurdle_fit(X[fit_rows], y[fit_rows], dict(SPEC, pts_features=FEATS), aux), X[ev])
    print(f"MSE minutes_hurdle, pts_features = all features: {((xa - y[ev]) ** 2).mean():.4f} "
          f"(mean pred {xa.mean():.3f})")
    tf = X[ev][:, FEATS.index("mn_tchg")]
    print(f"mn_tchg = 1 on {100 * tf.mean():.2f}% of scored rows")

    # smoke: Harness.run passes aux targets to the learner (one non-dev cutoff, trains on rows before it)
    E = h.eval_rows([cut])
    run = h.run(SPEC, E)
    ridge = h.run({"learner": "ridge", "features": FEATS, "lam": 1.0}, E)
    te = E["q"]["team"] != np.array([d.r["team"][d.start[p] + n - 1] for p, n in zip(E["q"]["p"], E["q"]["n"])])
    print(f"Harness.run at 2021-22 GW20: rows {len(E['y'])}, hurdle MSE {((run['pred'] - E['y']) ** 2).mean():.4f} "
          f"mean pred {run['pred'].mean():.3f}, ridge_union MSE {((ridge['pred'] - E['y']) ** 2).mean():.4f}, "
          f"actual mean {E['y'].mean():.3f}, finite {bool(np.isfinite(run['pred']).all())}, "
          f"eval queries with query team != last row team: {int(te.sum())}, mn_tchg = 1 on "
          f"{100 * h.X(['mn_tchg'], E).mean():.2f}% of eval queries")
    print(f"runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
