"""R5 learners, registered through evaluate.register_learner. Importing this module registers all three.

  lgbm       one LightGBM regressor (objective "regression", L2) on all training rows.
  lgbm_pos   one LightGBM per position, as OpenFPL (PRIOR-ART.md section 1); the pos_* one-hots in spec["features"]
             pick each row's model.
  ridge_pos  one evaluate.py ridge per position (spec key lam, default 1.0). A column that is NaN in every training
             row of a position becomes 0 there (like feat_underlying.ridge_safe), so it gets weight 0.

LightGBM spec keys and defaults (LGBM): num_leaves, learning_rate, n_estimators, min_child_samples, subsample
(bagging fraction, redrawn every tree), colsample (feature fraction per tree), reg_lambda (L2 on leaf values), seed,
num_threads. Determinism: deterministic=True, force_row_wise=True, a fixed seed and a fixed thread count give the
same predictions run to run (learners_check.py checks it); a different num_threads may not.
NaN: LightGBM routes missing values natively; an all-NaN column never splits. No early stopping: n_estimators is
fixed, so nothing is tuned on the test rows.
lightgbm is imported at the first LightGBM fit, so ridge_pos needs only numpy. Run with
  uv run --no-project --with numpy --with lightgbm python -I research/harness/<script>.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from evaluate import _ridge_fit, _ridge_predict, register_learner  # noqa: E402

# Defaults: the best of the settings tried on the 2021-22 pseudo walk-forward (learners_check.py); more capacity
# (num_leaves 15 or 31) and less (num_leaves 4, min_child_samples 1000) both had a higher MSE there.
LGBM = {"num_leaves": 7, "learning_rate": 0.03, "n_estimators": 300, "min_child_samples": 300, "subsample": 0.8,
        "colsample": 0.8, "reg_lambda": 1.0, "seed": 0, "num_threads": 4}


def _lgbm_fit(X, y, spec):
    import lightgbm as lgb  # noqa: PLC0415  optional dependency: only the LightGBM learners need it

    s = {k: spec.get(k, v) for k, v in LGBM.items()}
    params = {"objective": "regression", "num_leaves": s["num_leaves"], "learning_rate": s["learning_rate"],
              "min_data_in_leaf": s["min_child_samples"], "bagging_fraction": s["subsample"],
              "bagging_freq": 1 if s["subsample"] < 1 else 0, "feature_fraction": s["colsample"],
              "lambda_l2": s["reg_lambda"], "seed": s["seed"], "num_threads": s["num_threads"],
              "deterministic": True, "force_row_wise": True, "verbose": -1}
    return lgb.train(params, lgb.Dataset(X, y, params={"verbose": -1}), num_boost_round=s["n_estimators"])


def _lgbm_predict(m, X):
    return m.predict(X)


def _ridge_nan_fit(X, y, spec):
    return _ridge_fit(np.where(np.isnan(X).all(0), 0.0, X), y, spec)


def _group(X, spec):
    """Position index of each row, from the pos_* one-hot columns of spec["features"]."""
    cols = [i for i, nm in enumerate(spec["features"]) if nm.startswith("pos_")]
    if not cols:
        raise ValueError("per-position learners need pos_* features")
    P = X[:, cols]
    if not np.all(P.sum(1) == 1):
        raise ValueError("every row needs exactly one pos_* = 1")
    return P.argmax(1)


def _per_position(fit, predict):
    def pfit(X, y, spec):
        g = _group(X, spec)
        return {"spec": spec, "models": {k: fit(X[g == k], y[g == k], spec) for k in np.unique(g)}}

    def ppredict(m, X):
        g = _group(X, m["spec"])
        out = np.full(len(X), np.nan)
        for k in np.unique(g):
            out[g == k] = predict(m["models"][k], X[g == k])  # KeyError: a position with no training rows
        return out

    return pfit, ppredict


register_learner("lgbm", _lgbm_fit, _lgbm_predict)
register_learner("lgbm_pos", *_per_position(_lgbm_fit, _lgbm_predict))
register_learner("ridge_pos", *_per_position(_ridge_nan_fit, _ridge_predict))
