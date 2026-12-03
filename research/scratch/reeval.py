"""Re-evaluation probe (2026-12-02). Exploratory, NOT a rung: dev cutoffs only, holdout never read.

Questions: (1) is lambda doing anything; (2) train/serve horizon skew: training rows are as of their own kickoff,
predictions for h = 2, 3 are 1-2 gameweeks stale; (3) unnormalised features (ownership count, price, season
appearances); (4) no shrinkage of player form; (5) availability from fplcache (chance_of_playing, ep_next);
(6) ceiling: how much would perfect minutes knowledge be worth.
Run: uv run --no-project --with numpy python -I research/scratch/reeval.py
"""

from __future__ import annotations

import datetime as dt
import json
import lzma
import pathlib
import sys
import time

HARNESS = pathlib.Path(__file__).resolve().parents[1] / "harness"
sys.path.insert(0, str(HARNESS))

import numpy as np  # noqa: E402

import learners  # noqa: E402  lightgbm is imported only at an lgbm fit (--lgbm)
import minutes  # noqa: E402, F401
import team_share  # noqa: E402, F401
from data import POSITIONS, SEASONS  # noqa: E402
from evaluate import Harness, _ridge_fit, _ridge_predict, cutoffs, dm, report_metrics  # noqa: E402
from features import Features  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
SNAP_DIR = ROOT / ".cache/model_eval/fplcache"
SNAP_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25"]  # dev and earlier only: no holdout-period snapshot is read
BASE = json.loads((ROOT / "research/results/final_spec.json").read_text())["spec"]["features"]
STATUS_COP = {"a": 1.0, "d": 0.5}  # chance when the flag itself is null; any other status: 0


# ---------------------------------------------------------------- snapshots
def load_snaps(more: dict[str, int] | None = None) -> dict[int, tuple]:
    """more: season -> last gameweek to read, for a season outside SNAP_SEASONS (reeval_qa.py: 2025-26 up to GW19)."""
    man = json.loads((HARNESS / "fplcache_manifest.json").read_text())
    out = {}
    last = {s: 99 for s in SNAP_SEASONS} | (more or {})
    for season in last:
        si = SEASONS.index(season)
        for gw, pick in man["seasons"][season]["gameweeks"].items():
            path = SNAP_DIR / season / f"gw{int(gw):02d}.json.xz"
            if not path.exists() or int(gw) > last[season]:
                continue
            boot = json.loads(lzma.open(path).read())
            els = boot["elements"]
            now = dt.datetime.fromisoformat(pick["snapshot"])
            code = np.array([e["code"] for e in els])
            owned = np.array([float(e["selected_by_percent"]) for e in els]) / 100 * boot["total_players"] + 1000
            extra = np.column_stack([
                *[[float(e.get("status") == c) for e in els] for c in "idsu"],
                # days since the news was added, capped at 30; no news: 30
                [min((now - dt.datetime.fromisoformat(e["news_added"])).total_seconds() / 86400, 30.0)
                 if e.get("news_added") else 30.0 for e in els],
                np.clip(np.array([e["transfers_in_event"] for e in els]) / owned, 0, 1),
                np.clip(np.array([e["transfers_out_event"] for e in els]) / owned, 0, 1),
            ])
            cop = np.array([e["chance_of_playing_next_round"] / 100 if e.get("chance_of_playing_next_round") is not None
                            else STATUS_COP.get(e.get("status"), 0.0) for e in els])
            ep = np.array([float(e["ep_next"]) if e.get("ep_next") not in (None, "") and int(gw) > 1 else np.nan
                           for e in els])  # GW1 snapshot is pre-season (DATA.md section 6)
            o = np.argsort(code)
            out[si * 100 + int(gw)] = (code[o], cop[o], ep[o], extra[o])
    return out


SNAPS: dict = {}
_SNAP_CACHE: dict = {}


EXTRA = ["st_i", "st_d", "st_s", "st_u", "newsage", "tin", "tout"]


def snap_cols(f: Features, q: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hit = _SNAP_CACHE.get(id(q))
    if hit is not None and hit[0] is q:
        return hit[1]
    code = f.d.codes[q["p"].astype(int)]
    cop, ep = np.full(len(code), np.nan), np.full(len(code), np.nan)
    extra = np.tile(np.array([0, 0, 0, 0, 30.0, 0, 0]), (len(code), 1))  # no snapshot: no flag, no transfers
    for sg in np.unique(q["sg"]):
        tab = SNAPS.get(int(sg))
        if tab is None:
            continue
        j = np.flatnonzero(q["sg"] == sg)
        k = np.minimum(np.searchsorted(tab[0], code[j]), len(tab[0]) - 1)
        ok = tab[0][k] == code[j]
        cop[j[ok]], ep[j[ok]] = tab[1][k[ok]], tab[2][k[ok]]
        extra[j[ok]] = tab[3][k[ok]]
    s, g = (q["sg"] // 100).astype(int), (q["sg"] % 100).astype(int)
    nfix = np.array([len(f.d.team_gw.get((a, b, int(c)), ())) for a, b, c in zip(s, g, q["team"])])
    ep = np.where(nfix > 0, ep / np.maximum(nfix, 1), np.nan)  # per fixture of the snapshot's gameweek
    _SNAP_CACHE[id(q)] = (q, (cop, ep, extra))
    return cop, ep, extra


def _av(f: Features, name: str, q: dict) -> np.ndarray:
    cop, ep, extra = snap_cols(f, q)
    if name == "av_ep":
        return ep
    if name[3:] in EXTRA:
        return extra[:, EXTRA.index(name[3:])]
    if name.startswith("av_fresh_"):  # a flag whose news is at most a week old, times a feature
        return (cop < 1) * (extra[:, 4] <= 7) * f.matrix([name[9:]], q)[:, 0]
    c1 = np.where(np.isnan(cop), 1.0, cop)  # no snapshot (2020-21): assume available
    if name == "av_cop":
        return c1
    if name.startswith("av_x_"):
        return c1 * f.matrix([name[5:]], q)[:, 0]
    raise KeyError(name)


Features.register("av_", _av)


# ---------------------------------------------------------------- normalised and shrunk features
def _nz(f: Features, name: str, q: dict) -> np.ndarray:
    d, r = f.d, f.d.r
    if "nz" not in f._pcache:
        s, g, pos = r["season"].astype(int), r["gw"].astype(int), r["pos"].astype(int)
        sg = s * 100 + g
        first = np.r_[True, (d.pidx[1:] != d.pidx[:-1]) | (sg[1:] != sg[:-1])]  # one row per player-gameweek
        tot = np.bincount(sg[first], np.nan_to_num(r["selected"][first]), minlength=sg.max() + 1) / 15
        key = sg * 4 + pos
        v = r["value"]
        okv = first & ~np.isnan(v)
        cnt = np.bincount(key[okv], minlength=key.max() + 1)
        mean = np.bincount(key[okv], v[okv], minlength=key.max() + 1) / np.maximum(cnt, 1)
        var = np.bincount(key[okv], v[okv] ** 2, minlength=key.max() + 1) / np.maximum(cnt, 1) - mean ** 2
        f._pcache["nz"] = (np.log1p(r["selected"]) - np.log(np.maximum(tot[sg], 1.0)),
                           (v - mean[key]) / np.sqrt(np.maximum(var[key], 1e-9)))
    logshare, zvalue = f._pcache["nz"]
    p, n = q["p"], q["n"]
    s0 = d.start[p]
    ok = n >= 1
    i = np.where(ok, s0 + n - 1, 0)
    if name == "nz_logsel":
        out = logshare[i]
    elif name == "nz_value":
        out = zvalue[i]
    elif name == "nz_seas":  # share of his rows this season in which he appeared, 3 pseudo rows at 0.5
        cum, _, skey = minutes._rows(f)
        first = np.minimum(np.searchsorted(skey, p * 16 + q["season"], side="left"), s0 + n)
        out = (cum["app"][s0 + n] - cum["app"][first] + 1.5) / (s0 + n - first + 3.0)
    else:
        raise KeyError(name)
    return np.where(ok, out, np.nan)


def _sh(f: Features, name: str, q: dict) -> np.ndarray:
    r = f.d.r
    p, n = q["p"], q["n"]
    if name == "sh_n":
        return np.log1p(np.minimum(n, 114)).astype(float)
    k = float(name.split("_k")[1])  # sh_pts12_k5: pts EWMA shrunk with k pseudo rows at the 2020-21 position mean
    if "sh_mu" not in f._pcache:
        s0 = r["season"] == 0
        f._pcache["sh_mu"] = np.array([r["total_points"][s0 & (r["pos"] == pi)].mean() for pi in range(4)])
    S, W = f.player_sw("total_points", 12.0)
    i = f.poff[p] + n
    return (S[i] + k * f._pcache["sh_mu"][q["pos"].astype(int)]) / (W[i] + k)


def _rest(f: Features, name: str, q: dict) -> np.ndarray:
    """Days since the team's previous league match before t, capped at 14 (cups and Europe are not in the data)."""
    d = f.d
    ti = np.array([d.tidx_of.get(int(x), -1) for x in q["team"]])
    n = np.where(ti >= 0, d.team_count_before(np.maximum(ti, 0), q["t"]), 0)
    last = d.m["kickoff"][np.maximum(d.mstart[np.maximum(ti, 0)] + n - 1, 0)]
    return np.where(n > 0, np.minimum((q["t"] - last) / 86400, 14.0), np.nan)


Features.register("rest_", _rest)
Features.register("nz_", _nz)
Features.register("sh_", _sh)


# ---------------------------------------------------------------- training sets and the walk-forward
def fit(X, y, lam):
    return _ridge_fit(np.where(np.isnan(X).all(0), 0.0, X), y, {"lam": lam})


def train_queries(h: Harness, hz: int):
    """Every row as of the deadline of gameweek (its gw - hz + 1): the freshness a horizon-hz prediction has."""
    d, r = h.d, h.d.r
    s, g = r["season"].astype(int), r["gw"].astype(int)
    t = np.array([d.deadline.get((a, b - hz + 1), np.nan) for a, b in zip(s.tolist(), g.tolist())])
    ok = ~np.isnan(t)
    n = np.zeros(len(t), int)
    n[ok] = d.count_before(d.pidx[ok], t[ok])
    ok &= n >= 1
    ok[ok] = h.active(d.pidx[ok], n[ok], t[ok])
    i = np.flatnonzero(ok)
    q = {"p": d.pidx[i], "n": n[i], "t": t[i], "team": r["team"][i], "opp": r["opp"][i], "home": r["home"][i],
         "season": r["season"][i], "pos": r["pos"][i], "leak": r["total_points"][i], "sg": s[i] * 100 + g[i] - hz + 1}
    return q, r["total_points"][i], r["kickoff"][i], i


class Lab:
    def __init__(self, h: Harness | None = None, cuts: list | None = None, kind: str = "dev") -> None:
        self.h = h = h or Harness()
        d, r = h.d, h.d.r
        self.cuts = cuts or cutoffs(d, kind)
        self.E = E = h.eval_rows(self.cuts)
        q = E["q"]
        cut_sg = np.array([si * 100 + g for si, g, _, _ in self.cuts])
        q["sg"] = cut_sg[q["cut"]]
        h.tq["sg"] = r["season"].astype(int) * 100 + r["gw"].astype(int)
        self.qh = E["h"][q["row"]]
        self.bounds = np.searchsorted(q["cut"], np.arange(len(self.cuts) + 1))
        self.hq = {hz: train_queries(h, hz) for hz in (1, 2, 3)}
        self._hx: dict = {}

    def std(self, names):
        """One training set for every horizon: each row as of its own kickoff (the frozen recipe)."""
        ok = self.h.train_ok
        return {0: (self.h.X(names)[ok], self.h.d.r["total_points"][ok], self.h.tq["t"][ok])}

    def matched(self, names, horizons=(1, 2, 3)):
        out = {}
        for hz in horizons:
            q, y, tk, _ = self.hq[hz]
            cols = []
            for nm in names:
                if (hz, nm) not in self._hx:
                    self._hx[hz, nm] = self.h.f.matrix([nm], q)[:, 0]
                cols.append(self._hx[hz, nm])
            out[hz] = (np.column_stack(cols), y, tk)
        return out

    def pooled(self, names):
        """One model on the rows of all three horizons stacked."""
        m = self.matched(names)
        return {0: tuple(np.concatenate([m[hz][k] for hz in (1, 2, 3)]) for k in range(3))}

    def run(self, names, train, lam=1.0, post=None, years=None, lgbm=False):
        E, q = self.E, self.E["q"]
        Xev = self.h.X(names, E)
        pq = np.zeros(len(q["cut"]))
        for ci, (_, _, T, _) in enumerate(self.cuts):
            a, b = self.bounds[ci], self.bounds[ci + 1]
            for hz, (X, y, tk) in train.items():
                keep = tk < T
                if years is not None:  # only the last years of training rows
                    keep &= tk >= T - years * 365.25 * 86400
                sel = np.arange(a, b) if hz == 0 else a + np.flatnonzero(self.qh[a:b] == hz)
                if lgbm:
                    pq[sel] = learners._lgbm_predict(learners._lgbm_fit(X[keep], y[keep], {}), Xev[sel])
                else:
                    pq[sel] = _ridge_predict(fit(X[keep], y[keep], lam), Xev[sel])
        if post is not None:
            pq = post(pq)
        return np.bincount(q["row"], pq, minlength=len(E["cut"]))


def slope(p, y):
    return float(np.cov(p, y)[0, 1] / p.var(ddof=1))


def main() -> None:
    t0 = time.time()
    SNAPS.update(load_snaps())
    L = Lab()
    E, q, h = L.E, L.E["q"], L.h
    y = E["y"]
    print(f"snapshots {len(SNAPS)}, dev cutoffs {len(L.cuts)}, eval rows {len(y)}, load {time.time() - t0:.0f}s")
    cop_q, ep_q, _ = snap_cols(h.f, q)
    c1 = np.where(np.isnan(cop_q), 1.0, cop_q)
    P: dict[str, np.ndarray] = {}
    P["base"] = L.run(BASE, L.std(BASE))
    assert np.allclose(P["base"], h.run({"features": BASE, "learner": "ridge", "lam": 1}, E)["pred"])

    # 1 lambda
    for lam in (100, 1000, 10000):
        P[f"lam{lam}"] = L.run(BASE, L.std(BASE), lam=lam)
    # 2 horizon skew
    P["h1_deadline"] = L.run(BASE, {0: L.matched(BASE, (1,))[1]})  # as of the GW deadline, one model
    P["hmatch"] = L.run(BASE, L.matched(BASE))  # one model per horizon
    P["hpool"] = L.run(BASE, L.pooled(BASE))  # one model, 3 horizons stacked
    # 3 normalisation
    swap = {"mn_logsel": "nz_logsel", "mn_value": "nz_value", "mn_seas": "nz_seas"}
    for old, new in swap.items():
        names = [new if x == old else x for x in BASE]
        P[new] = L.run(names, L.std(names))
    NZ = [swap.get(x, x) for x in BASE]
    P["nz_all"] = L.run(NZ, L.std(NZ))
    P["nz_add"] = L.run([*BASE, *swap.values()], L.std([*BASE, *swap.values()]))
    # 4 shrunk form
    for k in (3, 8):
        names = [*BASE, f"sh_pts12_k{k}", "sh_n"]
        P[f"shrink_k{k}"] = L.run(names, L.std(names))
    # 5 availability
    only_h1 = lambda pq: np.where(L.qh == 1, pq * c1, pq)  # noqa: E731
    P["post_cop_h1"] = L.run(BASE, L.std(BASE), post=only_h1)
    P["post_cop_all"] = L.run(BASE, L.std(BASE), post=lambda pq: pq * c1)
    AV = [*BASE, "av_cop", "av_x_ts_xp", "av_x_pts_ew12", "av_x_min_ew1"]
    P["av"] = L.run(AV, L.std(AV))
    P["av_hmatch"] = L.run(AV, L.matched(AV))
    P["av_ep"] = L.run([*AV, "av_ep"], L.std([*AV, "av_ep"]))
    P["av_ep_hmatch"] = L.run([*AV, "av_ep"], L.matched([*AV, "av_ep"]))
    P["ep_only_hmatch"] = L.run([*BASE, "av_ep"], L.matched([*BASE, "av_ep"]))
    ALL = [*NZ, "av_cop", "av_x_ts_xp", "av_x_pts_ew12", "av_x_min_ew1", "av_ep"]
    P["all_hmatch"] = L.run(ALL, L.matched(ALL))
    P["all_noep_hmatch"] = L.run(ALL[:-1], L.matched(ALL[:-1]))

    # 7 round 2: a rule that needs no snapshot history in training (constants only), on the horizon-matched base
    hq = L.run(BASE, L.matched(BASE), post=lambda pq: pq)  # same as hmatch, per row
    Xb = h.X(BASE, E)
    pq_h = np.zeros(len(L.qh))
    tr = L.matched(BASE)
    for ci, (_, _, T, _) in enumerate(L.cuts):
        a, b = L.bounds[ci], L.bounds[ci + 1]
        for hz, (X, yy, tk) in tr.items():
            sel = a + np.flatnonzero(L.qh[a:b] == hz)
            pq_h[sel] = _ridge_predict(fit(X[tk < T], yy[tk < T], 1.0), Xb[sel])
    assert np.allclose(np.bincount(q["row"], pq_h, minlength=len(y)), hq)
    yq = y[q["row"]]  # a double's two queries share the row's points: only for picking rho, single fixtures
    single = np.bincount(q["row"], minlength=len(y))[q["row"]] == 1
    rho = {1: 1.0}
    for hz in (2, 3):
        j = single & (L.qh == hz)
        grid = {r_: float(((pq_h[j] * (1 - (1 - c1[j]) * r_) - yq[j]) ** 2).mean()) for r_ in np.arange(0, 1.01, 0.1)}
        rho[hz] = float(min(grid, key=grid.get))
    print("post-hoc decay rho per horizon (picked on dev, in-sample):", rho)
    rho_q = np.array([rho[int(z)] for z in L.qh])
    P["post_decay_hmatch"] = np.bincount(q["row"], pq_h * (1 - (1 - c1) * rho_q), minlength=len(y))
    # 8 richer availability, rest days, crowd transfers
    ST = [*AV, "av_st_i", "av_st_d", "av_st_s", "av_st_u", "av_fresh_pts_ew12", "av_fresh_ts_xp"]
    P["av_status_hmatch"] = L.run(ST, L.matched(ST))
    TR = [*AV, "av_tin", "av_tout"]
    P["av_transfers_hmatch"] = L.run(TR, L.matched(TR))
    RICH = [*ST, "av_tin", "av_tout"]
    P["av_rich_hmatch"] = L.run(RICH, L.matched(RICH))
    P["av_rest_hmatch"] = L.run([*AV, "rest_days"], L.matched([*AV, "rest_days"]))
    # 9 how much training history is needed
    for yrs in (1, 2, 3):
        P[f"av_hmatch_{yrs}y"] = L.run(AV, L.matched(AV), years=yrs)
    # 10 learner: LightGBM (R5 defaults) on the same rows
    if "--lgbm" in sys.argv:
        RAW = [*BASE, "av_cop", *("av_" + e for e in EXTRA)]
        P["lgbm_base"] = L.run(BASE, L.std(BASE), lgbm=True)
        P["lgbm_av_hmatch"] = L.run(AV, L.matched(AV), lgbm=True)
        P["lgbm_rich_hmatch"] = L.run(RAW, L.matched(RAW), lgbm=True)
        P["avg_ridge_lgbm_rich"] = (P["av_rich_hmatch"] + P["lgbm_rich_hmatch"]) / 2

    # 6 oracle minutes: perfect knowledge of who plays (and of 60+)
    d, r = h.d, h.d.r
    mins_of = {(int(a), int(b), int(c), int(e), int(g)): float(m) for a, b, c, e, g, m in
               zip(d.pidx, r["season"], r["team"], r["opp"], r["home"], np.nan_to_num(r["minutes"]))}
    qmin = np.array([mins_of.get(k, 0.0) for k in zip(q["p"].tolist(), q["season"].tolist(), q["team"].tolist(),
                                                      q["opp"].tolist(), q["home"].tolist())])
    tmin = np.nan_to_num(r["minutes"])[h.train_ok]
    Xtr, ytr, ttr = L.std(BASE)[0]
    Xev = h.X(BASE, E)
    for name, long in (("oracle_appear", False), ("oracle_minutes", True)):
        pq = np.zeros(len(qmin))
        A = np.c_[Xtr, tmin >= 60] if long else Xtr
        B = np.c_[Xev, qmin >= 60] if long else Xev
        for ci, (_, _, T, _) in enumerate(L.cuts):
            a, b = L.bounds[ci], L.bounds[ci + 1]
            keep = (ttr < T) & (tmin > 0)
            pq[a:b] = np.where(qmin[a:b] > 0, _ridge_predict(fit(A[keep], ytr[keep], 1.0), B[a:b]), 0.0)
        P[name] = np.bincount(q["row"], pq, minlength=len(y))

    # ---- report
    M = {k: report_metrics(E, v) for k, v in P.items()}
    res = {}
    print(f"{'model':16s} {'MSE':>6s} {'d%':>7s} {'p':>8s} {'h1':>6s} {'h2':>6s} {'h3':>6s} {'Sp3':>6s} {'capt%':>6s} "
          f"{'capt':>5s} {'bias10':>6s} {'slope G/D/M/F':>20s} {'slope h1/h2/h3':>16s} {'pear1':>6s} {'regMSE':>6s} {'regSp':>6s}")
    for k, m in M.items():
        t = dm(E, P["base"], P[k])
        sh = [slope(P[k][E["h"] == z], y[E["h"] == z]) for z in (1, 2, 3)]
        res[k] = {"mse": m["mse"], "mse_h": m["mse_h"], "d_pct": 100 * (m["mse"] / M["base"]["mse"] - 1),
                  "p": t["p_one_sided"], "spearman3": m["spearman3"], "capture": m["capture_pct"],
                  "captain": m["captain_mean_pts"], "bias10": m["top_decile_bias_h1"],
                  "slopes": m["calibration_slope_h1"], "slope_h": sh, "pearson_h1": m["pearson_h1"],
                  "regulars": m["regulars"]}
        print(f"{k:16s} {m['mse']:6.3f} {res[k]['d_pct']:+7.3f} {t['p_one_sided']:8.1e} {m['mse_h']['1']:6.3f} "
              f"{m['mse_h']['2']:6.3f} {m['mse_h']['3']:6.3f} {m['spearman3']:6.3f} {m['capture_pct']:6.1f} "
              f"{m['captain_mean_pts']:5.2f} {m['top_decile_bias_h1']:+6.2f} "
              f"{'/'.join(f'{v:.2f}' for v in m['calibration_slope_h1'].values()):>20s} "
              f"{'/'.join(f'{v:.2f}' for v in sh):>16s} {m['pearson_h1']:6.3f} {m['regulars']['mse']:6.3f} "
              f"{m['regulars']['spearman3']:6.3f}")
    pairs = [("av", "av_hmatch"), ("hmatch", "av_hmatch"), ("av_hmatch", "av_ep_hmatch"), ("hmatch", "hpool"),
             ("av_ep_hmatch", "all_hmatch"), ("post_decay_hmatch", "av_hmatch"), ("av_hmatch", "av_status_hmatch"),
             ("av_hmatch", "av_transfers_hmatch"), ("av_hmatch", "av_rich_hmatch"), ("av_hmatch", "av_rest_hmatch"),
             ("av_hmatch", "av_hmatch_2y"), ("av_hmatch", "lgbm_av_hmatch"), ("av_rich_hmatch", "lgbm_rich_hmatch"),
             ("av_rich_hmatch", "avg_ridge_lgbm_rich"), ("base", "lgbm_base")]
    for a, b in pairs:
        if a not in P or b not in P:
            continue
        t = dm(E, P[a], P[b])
        print(f"{b} vs {a}: d% {100 * (M[b]['mse'] / M[a]['mse'] - 1):+.3f} p {t['p_one_sided']:.1e}")

    # where the error sits, h = 1
    row_cop = np.full(len(y), np.nan)
    row_cop[q["row"]] = cop_q
    row_ep = np.bincount(q["row"], np.nan_to_num(ep_q), minlength=len(y))
    row_ep[np.bincount(q["row"], np.isnan(ep_q), minlength=len(y)) > 0] = np.nan
    h1 = E["h"] == 1
    diag = {"cop_h1": [], "by_h_cop": []}
    print("h=1 rows by chance_of_playing at the deadline: n, share appeared, actual, base pred, av_hmatch pred, base MSE, av MSE")
    for lo, hi, lab in ((-1, 0.01, "0"), (0.01, 0.3, "25"), (0.3, 0.6, "50"), (0.6, 0.9, "75"), (0.9, 2, "100/none")):
        j = h1 & (row_cop > lo) & (row_cop <= hi)
        rowd = {"cop": lab, "n": int(j.sum()), "appeared": float((E["ymin"][j] > 0).mean()), "actual": float(y[j].mean()),
                "base": float(P["base"][j].mean()), "av_hmatch": float(P["av_hmatch"][j].mean()),
                "base_mse": float(((P["base"][j] - y[j]) ** 2).mean()),
                "av_mse": float(((P["av_hmatch"][j] - y[j]) ** 2).mean())}
        diag["cop_h1"].append(rowd)
        print("  ", rowd)
    print("share of rows with cop < 0.9 that appeared, by horizon (does a flag persist?)")
    for z in (1, 2, 3):
        j = (E["h"] == z) & (row_cop < 0.9)
        k = (E["h"] == z) & (row_cop < 0.01)
        diag["by_h_cop"].append({"h": z, "n_flagged": int(j.sum()), "appeared": float((E["ymin"][j] > 0).mean()),
                                 "n_cop0": int(k.sum()), "appeared_cop0": float((E["ymin"][k] > 0).mean())})
        print("  ", diag["by_h_cop"][-1])
    j = h1 & ~np.isnan(row_ep)
    ep = {"rows": int(j.sum()), "ep_next_mse": float(((row_ep[j] - y[j]) ** 2).mean()),
          "base_mse": float(((P["base"][j] - y[j]) ** 2).mean()),
          "av_hmatch_mse": float(((P["av_hmatch"][j] - y[j]) ** 2).mean()),
          "av_ep_hmatch_mse": float(((P["av_ep_hmatch"][j] - y[j]) ** 2).mean()),
          "ep_next_slope": slope(row_ep[j], y[j]), "ep_next_pearson": float(np.corrcoef(row_ep[j], y[j])[0, 1]),
          "base_pearson": float(np.corrcoef(P["base"][j], y[j])[0, 1]),
          "corr_ep_base": float(np.corrcoef(row_ep[j], P["base"][j])[0, 1])}
    print("ep_next benchmark, h=1:", ep)
    played = E["ymin"] > 0
    split = {"share_zero_min_rows": float((~played).mean()),
             "base_mse_zero_min": float(((P["base"][~played] - y[~played]) ** 2).mean()),
             "base_mse_played": float(((P["base"][played] - y[played]) ** 2).mean()),
             "var_y": float(y.var()), "var_y_played": float(y[played].var())}
    print("error split:", split)
    (pathlib.Path(__file__).with_suffix(".json")).write_text(json.dumps(
        {"note": "exploratory, dev cutoffs only", "rows": int(len(y)), "models": res, "diag": diag, "ep_next": ep,
         "split": split, "runtime_s": time.time() - t0}, indent=1) + "\n")
    print(f"runtime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
