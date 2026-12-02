"""R2 minutes model: as-of minutes features (prefix "mn_") and the learner "minutes_hurdle".

Importing this module registers both. Run it directly for a synthetic self-test of the logistic fit:
  uv run --no-project --with numpy python -I research/harness/minutes.py

Features. Each uses only the player's rows before the query (as of its time); NaN when there are none.
  mn_app<k>    share of the last k rows with minutes > 0 (fewer rows if not available)
  mn_start<k>  share of the last k rows started: column starts from 2022-23, before it minutes >= 60
  mn_long<k>   share of the last k rows with minutes >= 60
  mn_since     rows since the last appearance (0: appeared in the last row; never: all rows), capped at 10
  mn_tchg      1 if the last row's team differs from the row before it, or from the query's team. The second
               part fires only on training rows (an eval query's team is the last row's team).
  mn_seas      appearances so far in the query's season
  mn_value     price (value / 10) of the last row
  mn_logsel    log(1 + selected) of the last row
  mn_ppa<hl>   points per appearance: EWMA of total_points over rows with minutes > 0, half-life hl rows
Built-ins the minutes parts can use too: min_ew<hl> (minutes / 90 EWMA), pos_<POS>.

Learner "minutes_hurdle" (takes evaluate.py's aux training targets):
  xP = P(appear) * [P(60+ | appear) * E[pts | 60+] + (1 - P(60+ | appear)) * E[pts | 1-59]]
  P(appear), P(60+ | appear): L2 logistic regressions (Newton) on window-standardised features, NaN -> mean.
  E[pts | 1-59], E[pts | 60+]: evaluate.py's ridge on the rows in each band.
  Spec keys: features (the union, in X column order); appear_features, m60_features, pts_features (names taken
  from features); lam (ridge, default 1.0); lam_logit (both logistic fits, default 1.0).
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from evaluate import _ridge_fit, _ridge_predict, register_learner  # noqa: E402
from features import Features  # noqa: E402

SINCE_CAP = 10
PARTS = ("appear_features", "m60_features", "pts_features")


def _rows(f: Features):
    """Per-row arrays derived from the data, cached on the Features instance (a scrambled copy gets its own)."""
    if ("mn", "rows") not in f._pcache:
        r = f.d.r
        m = r["minutes"]
        flags = {"app": m > 0, "long": m >= 60, "start": np.where(np.isnan(r["starts"]), m >= 60, r["starts"] > 0)}
        cum = {k: np.r_[0.0, np.cumsum(v)] for k, v in flags.items()}  # cum[k][i]: sum over global rows < i
        last_app = np.maximum.accumulate(np.where(flags["app"], np.arange(len(m)), -1))
        skey = f.d.pidx * 16 + r["season"]  # rows are sorted by player then kickoff, so also by this key
        f._pcache[("mn", "rows")] = cum, last_app, skey
    return f._pcache[("mn", "rows")]


def _mn(f: Features, name: str, q: dict) -> np.ndarray:
    d = f.d
    p, n = q["p"], q["n"]
    s = d.start[p]
    ok = n >= 1
    i = np.where(ok, s + n - 1, 0)  # the last row before the query; n == 0 is masked to NaN at the end
    cum, last_app, skey = _rows(f)
    kind = name[3:].rstrip("0123456789")
    arg = name[3 + len(kind):]
    if kind in ("app", "start", "long"):
        k = np.minimum(int(arg), n)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = (cum[kind][s + n] - cum[kind][s + n - k]) / k
    elif kind == "ppa":
        key = ("mn", "ppa", float(arg))
        if key not in f._pcache:
            pts = np.where(d.r["minutes"] > 0, d.r["total_points"], np.nan)  # _after skips NaN rows
            f._pcache[key] = f._after(pts, d.start, d.end, f.poff, float(arg))
        S, W = f._pcache[key]
        with np.errstate(invalid="ignore", divide="ignore"):
            out = S[f.poff[p] + n] / W[f.poff[p] + n]
    elif name == "mn_since":
        la = last_app[i]
        out = np.minimum(np.where(la >= s, i - la, n), SINCE_CAP).astype(float)
    elif name == "mn_tchg":
        team = d.r["team"]
        out = ((team[i] != q["team"]) | ((n >= 2) & (team[np.maximum(i - 1, 0)] != team[i]))).astype(float)
    elif name == "mn_seas":
        first = np.searchsorted(skey, p * 16 + q["season"], side="left")  # first row of the query's season
        out = cum["app"][s + n] - cum["app"][np.minimum(first, s + n)]
    elif name == "mn_value":
        out = d.r["value"][i] / 10
    elif name == "mn_logsel":
        out = np.log1p(d.r["selected"][i])
    else:
        raise KeyError(name)
    return np.where(ok, out, np.nan)


Features.register("mn_", _mn)


# ---------------------------------------------------------------- learner
def logit_fit(X: np.ndarray, y: np.ndarray, lam: float = 1.0, iters: int = 50, tol: float = 1e-9) -> dict:
    """L2 logistic regression by Newton's method; X standardised in the window (NaN -> mean), intercept unpenalised."""
    mu = np.nanmean(X, 0)
    X = np.where(np.isnan(X), mu, X)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    pen = lam * np.eye(Z.shape[1])
    pen[0, 0] = 0.0
    w = np.zeros(Z.shape[1])
    rate = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    w[0] = np.log(rate / (1 - rate))
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        step = np.linalg.solve((Z * (pr * (1 - pr))[:, None]).T @ Z + pen, Z.T @ (pr - y) + pen @ w)
        w -= step
        if np.abs(step).max() < tol:
            break
    return {"mu": mu, "sd": sd, "w": w}


def logit_predict(m: dict, X: np.ndarray) -> np.ndarray:
    X = np.where(np.isnan(X), m["mu"], X)
    return 1 / (1 + np.exp(-np.clip(m["w"][0] + ((X - m["mu"]) / m["sd"]) @ m["w"][1:], -30, 30)))


def hurdle_fit(X: np.ndarray, y: np.ndarray, spec: dict, aux: dict) -> dict:
    mins = aux["minutes"]
    assert len(mins) == len(y) == len(X)
    cols = {k: [spec["features"].index(nm) for nm in spec[k]] for k in PARTS}
    app, long = mins > 0, mins >= 60
    short = app & ~long
    lam = spec.get("lam_logit", 1.0)
    a, b, c = cols["appear_features"], cols["m60_features"], cols["pts_features"]
    return {"cols": cols,
            "appear": logit_fit(X[:, a], app.astype(float), lam),
            "m60": logit_fit(X[app][:, b], long[app].astype(float), lam),
            "pts59": _ridge_fit(X[short][:, c], y[short], spec),
            "pts60": _ridge_fit(X[long][:, c], y[long], spec)}


def hurdle_parts(model: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """P(appear), P(60+ | appear), E[pts | 1-59], E[pts | 60+] per row of X."""
    c = model["cols"]
    return (logit_predict(model["appear"], X[:, c["appear_features"]]),
            logit_predict(model["m60"], X[:, c["m60_features"]]),
            _ridge_predict(model["pts59"], X[:, c["pts_features"]]),
            _ridge_predict(model["pts60"], X[:, c["pts_features"]]))


def hurdle_predict(model: dict, X: np.ndarray) -> np.ndarray:
    pa, p60, e59, e60 = hurdle_parts(model, X)
    return pa * (p60 * e60 + (1 - p60) * e59)  # 0 minutes means 0 points


register_learner("minutes_hurdle", hurdle_fit, hurdle_predict, aux=True)


def _selftest() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200_000, 2)) * [1.0, 3.0] + [0.0, 5.0]
    X[::50, 1] = np.nan  # filled with the mean, like the ridge
    z = 0.5 + 1.5 * X[:, 0] - 0.4 * (np.nan_to_num(X[:, 1], nan=5.0) - 5)
    y = (rng.random(len(z)) < 1 / (1 + np.exp(-z))).astype(float)
    m = logit_fit(X, y, lam=0.0)
    b = m["w"][1:] / m["sd"]  # slopes on the raw scale
    assert np.allclose(b, [1.5, -0.4], atol=0.03), b
    assert abs(logit_predict(m, X).mean() - y.mean()) < 1e-9  # score equation of the unpenalised intercept
    print(f"selftest ok: slopes {b.round(3).tolist()}")


if __name__ == "__main__":
    _selftest()
