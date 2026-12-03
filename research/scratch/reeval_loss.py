"""Loss probe (2026-12-02). Exploratory, NOT a rung: dev cutoffs only, holdout never read.

Same rows and features as the frozen recipe (R4 V2, each training row as of its own kickoff); only the training loss
changes. Every model is still judged as a mean (MSE, calibration) and as a ranker (Spearman, capture, captain).
Run: uv run --no-project --with numpy --with lightgbm python -I research/scratch/reeval_loss.py
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from reeval import BASE, Lab, slope  # noqa: E402  (puts research/harness on sys.path)

from evaluate import dm, report_metrics  # noqa: E402

LGBM = {"num_leaves": 7, "learning_rate": 0.03, "min_data_in_leaf": 300, "bagging_fraction": 0.8, "bagging_freq": 1,
        "feature_fraction": 0.8, "lambda_l2": 1.0, "seed": 0, "num_threads": 4, "deterministic": True,
        "force_row_wise": True, "verbose": -1}  # learners.py LGBM (R5), objective set per variant


def design(X, Xe):
    """Standardise on the training rows, NaN to the mean, intercept first (as evaluate._ridge_fit)."""
    mu = np.nanmean(X, 0)
    sd = np.where(np.isnan(X), mu, X).std(0)
    sd[sd == 0] = 1.0
    z = lambda A: np.c_[np.ones(len(A)), (np.where(np.isnan(A), mu, A) - mu) / sd]  # noqa: E731
    return z(X), z(Xe)


def wls(Z, y, w, lam=1.0):
    pen = lam * np.eye(Z.shape[1])
    pen[0, 0] = 0.0
    Zw = Z * w[:, None]
    return np.linalg.solve(Zw.T @ Z + pen, Zw.T @ y)


def ols(X, y, Xe):
    Z, Ze = design(X, Xe)
    return Ze @ wls(Z, y, np.ones(len(y)))


def efficient(X, y, Xe):
    """Feasible GLS: the outcome variance grows with xP, so weight each row by 1 / fitted variance."""
    Z, Ze = design(X, Xe)
    p = Z @ wls(Z, y, np.ones(len(y)))
    A = np.c_[np.ones(len(p)), np.maximum(p, 0.0)]
    var = np.maximum(A @ np.linalg.lstsq(A, (y - p) ** 2, rcond=None)[0], 0.5)
    return Ze @ wls(Z, y, 1 / var)


def decision(X, y, Xe):
    """The opposite: rows of players we would pick (high xP) count more."""
    Z, Ze = design(X, Xe)
    p = Z @ wls(Z, y, np.ones(len(y)))
    return Ze @ wls(Z, y, np.maximum(p, 0.5))


def irls(robust):
    def run(X, y, Xe):
        Z, Ze = design(X, Xe)
        w = wls(Z, y, np.ones(len(y)))
        for _ in range(25):
            w = wls(Z, y, robust(y - Z @ w))
        return Ze @ w
    return run


huber = irls(lambda r: np.minimum(1.0, 3.0 / np.maximum(np.abs(r), 1e-9)))  # delta 3 points
mae = irls(lambda r: 1.0 / np.maximum(np.abs(r), 0.05))  # the median


def poisson(X, y, Xe):
    """Log-link Poisson GLM by IRLS on max(points, 0): its mean is the product of the effects, not their sum."""
    Z, Ze = design(X, Xe)
    yp = np.maximum(y, 0.0)
    w = np.zeros(Z.shape[1])
    w[0] = np.log(yp.mean())
    for _ in range(30):
        eta = np.clip(Z @ w, -8, 4)
        m = np.exp(eta)
        new = wls(Z, eta + (yp - m) / m, m)
        done = np.abs(new - w).max() < 1e-7
        w = new
        if done:
            break
    return np.exp(np.clip(Ze @ w, -8, 4))


def gbm(objective, **extra):
    def run(X, y, Xe):
        import lightgbm as lgb  # noqa: PLC0415

        yy = np.maximum(y, 0.0) if objective in ("poisson", "tweedie") else y
        params = {**LGBM, "objective": objective, **extra}
        return lgb.train(params, lgb.Dataset(X, yy, params={"verbose": -1}), num_boost_round=300).predict(Xe)
    return run


def walk(L: Lab, names, fitpred, keep_rows=None):
    E, q = L.E, L.E["q"]
    X, y, tk = L.std(names)[0]
    if keep_rows is not None:
        X, y, tk = X[keep_rows], y[keep_rows], tk[keep_rows]
    Xev = L.h.X(names, E)
    pq = np.zeros(len(q["cut"]))
    for ci, (_, _, T, _) in enumerate(L.cuts):
        a, b = L.bounds[ci], L.bounds[ci + 1]
        pq[a:b] = fitpred(X[tk < T], y[tk < T], Xev[a:b])
    return np.bincount(q["row"], pq, minlength=len(E["cut"]))


def main() -> None:
    t0 = time.time()
    L = Lab()
    E, h = L.E, L.h
    y = E["y"]
    LOG = [*BASE, "lg_ts_xp", "lg_pts_ew12"]  # a log link needs the level features on a log scale too
    from features import Features  # noqa: PLC0415
    Features.register("lg_", lambda f, name, q: np.log(np.maximum(f.matrix([name[3:]], q)[:, 0], 0.0) + 0.1))
    ok = h.train_ok
    regular = (h.f.last_mean("minutes", 3, h.tq["p"], h.tq["n"]) >= 60)[ok]  # the pool lazyfpl picks from
    P = {"mse (base)": walk(L, BASE, ols)}
    assert np.allclose(P["mse (base)"], h.run({"features": BASE, "learner": "ridge", "lam": 1}, E)["pred"])
    for name, names, fn in (
        ("mse +log feats", LOG, ols), ("gls 1/var", BASE, efficient), ("decision-weighted", BASE, decision),
        ("huber d=3", BASE, huber), ("mae", BASE, mae), ("poisson", BASE, poisson), ("poisson +log", LOG, poisson),
        ("gbm l2", BASE, gbm("regression")), ("gbm poisson", BASE, gbm("poisson")),
        ("gbm tweedie1.2", BASE, gbm("tweedie", tweedie_variance_power=1.2)),
        ("gbm huber", BASE, gbm("huber", alpha=3.0)),
    ):
        P[name] = walk(L, names, fn)
        print(f"  done {name} {time.time() - t0:.0f}s", flush=True)
    P["mse, regulars only"] = walk(L, BASE, ols, keep_rows=regular)
    M = {k: report_metrics(E, v) for k, v in P.items()}
    reg = E["regular"]
    h1 = E["h"] == 1
    res = {}
    print(f"negative-point rows {float((y < 0).mean()):.4f}, mean of min(y, 0) {float(np.minimum(y, 0).mean()):+.4f}")
    print(f"{'loss':20s} {'MSE':>6s} {'d%':>7s} {'p':>8s} {'bias':>6s} {'Sp3':>6s} {'capt%':>6s} {'capt':>5s} {'bias10':>6s} "
          f"{'slope G/D/M/F':>20s} {'regMSE':>6s} {'reg d%':>7s} {'reg p':>8s} {'regSp':>6s} {'reg slope':>9s}")
    b = "mse (base)"
    for k, m in M.items():
        t, tr = dm(E, P[b], P[k]), dm(E, P[b], P[k], sel=reg)
        res[k] = {"mse": m["mse"], "d_pct": 100 * (m["mse"] / M[b]["mse"] - 1), "p": t["p_one_sided"],
                  "bias": m["mean_pred"] - m["mean_actual"], "spearman3": m["spearman3"], "capture": m["capture_pct"],
                  "captain": m["captain_mean_pts"], "bias10": m["top_decile_bias_h1"],
                  "slopes": m["calibration_slope_h1"], "reg_mse": m["regulars"]["mse"],
                  "reg_d_pct": 100 * (m["regulars"]["mse"] / M[b]["regulars"]["mse"] - 1), "reg_p": tr["p_one_sided"],
                  "reg_spearman3": m["regulars"]["spearman3"], "reg_slope_h1": slope(P[k][reg & h1], y[reg & h1])}
        r = res[k]
        print(f"{k:20s} {r['mse']:6.3f} {r['d_pct']:+7.3f} {r['p']:8.1e} {r['bias']:+6.3f} {r['spearman3']:6.3f} "
              f"{r['capture']:6.1f} {r['captain']:5.2f} {r['bias10']:+6.2f} "
              f"{'/'.join(f'{v:.2f}' for v in r['slopes'].values()):>20s} {r['reg_mse']:6.3f} {r['reg_d_pct']:+7.3f} "
              f"{r['reg_p']:8.1e} {r['reg_spearman3']:6.3f} {r['reg_slope_h1']:9.2f}")
    pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(
        {"note": "exploratory, dev cutoffs only", "rows": int(len(y)), "regular_rows": int(reg.sum()), "models": res,
         "runtime_s": time.time() - t0}, indent=1) + "\n")
    print(f"runtime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
