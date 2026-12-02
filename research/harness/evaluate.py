"""Evaluation harness: PROTOCOL.md sections 1-5.

Cutoffs, eval rows, training rows, models, metrics, significance and results. Rung scripts import it; they
add features with features.Features.register and learners with register_learner, without editing this file.
Run from the repo root: uv run --no-project --with numpy python -I research/harness/<script>.py
"""

from __future__ import annotations

import copy
import json
import math
import pathlib
import sys
import time
from collections.abc import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from data import POSITIONS, SEASONS, Data  # noqa: E402
from features import Features  # noqa: E402

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
HORIZONS = 3
APPEAR_WINDOW = 5  # team matches before the query time
REGULAR_MIN = 60.0  # mean minutes over the last 3 rows
SQUAD = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
MIN_GROUP = 10  # players per cutoff x position group for Spearman
CUTOFF_KINDS = {
    "dev": [("2022-23", range(6, 39)), ("2023-24", range(6, 39)), ("2024-25", range(6, 39))],
    "rulechange": [("2025-26", range(1, 20))],
    "holdout": [("2025-26", range(20, 39)), ("2026-27", range(1, 11))],
}
# Yardsticks quoted on every report (PROTOCOL.md section 4). Informative only: other pools and windows.
YARDSTICKS = {
    "noise_ceiling_max_pearson_3fixtures": {"2022-23": 0.513, "2023-24": 0.541, "2024-25": 0.396,
                                             "source": "EVIDENCE.md section 5 (scratch/eval_loss.py)"},
    "openfpl_rmse_h1": {"Zeros": 0.818, "Blanks": 1.291, "Tickers": 1.517, "Haulers": 5.142,
                        "source": "PRIOR-ART.md section 1, 2024-25 GW32-38"},
}


def cutoffs(d: Data, kind: str, holdout: bool = False) -> list[tuple[int, int, float, int]]:
    """(season index, gw, deadline, last target gw) in time order; a GW without fixtures (2022-23 GW7) has no
    cutoff. Targets stop at the kind's last GW in that season, so rule-change h=2,3 never reach the holdout."""
    if kind == "holdout" and not (holdout and (RESULTS / "final_spec.json").exists()):
        raise PermissionError("holdout cutoffs need holdout=True and research/results/final_spec.json "
                              "(PROTOCOL.md section 1)")
    out = []
    for season, gws in CUTOFF_KINDS[kind]:
        si = SEASONS.index(season)
        out += [(si, g, d.deadline[(si, g)], max(gws)) for g in gws if (si, g) in d.deadline]
    return sorted(out, key=lambda c: c[2])


# ---------------------------------------------------------------- learners
LEARNERS: dict[str, tuple[Callable, Callable]] = {}
AUX_LEARNERS: set[str] = set()  # learners whose fit also gets the training rows' aux targets


def register_learner(name: str, fit: Callable, predict: Callable, aux: bool = False) -> None:
    """fit(X, y, spec) -> model; predict(model, X) -> y_hat. X may hold NaN (see _fill).
    aux=True: fit(X, y, spec, aux), aux = {"idx": training row indices into Data.r, "minutes": their minutes}."""
    LEARNERS[name] = (fit, predict)
    if aux:
        AUX_LEARNERS.add(name)


def _ridge_fit(X, y, spec):
    mu = np.nanmean(X, 0)
    X = np.where(np.isnan(X), mu, X)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    pen = spec.get("lam", 1.0) * np.eye(Z.shape[1])
    pen[0, 0] = 0.0  # intercept unpenalised
    return {"mu": mu, "sd": sd, "w": np.linalg.solve(Z.T @ Z + pen, Z.T @ y)}


def _ridge_predict(m, X):
    X = np.where(np.isnan(X), m["mu"], X)
    return m["w"][0] + ((X - m["mu"]) / m["sd"]) @ m["w"][1:]


register_learner("ridge", _ridge_fit, _ridge_predict)
register_learner("last10", lambda X, y, spec: None, lambda m, X: X[:, 0])  # B0: features ["pts_last10"]

# Train filters: name -> fn(harness) -> bool mask over all player-fixture rows.
TRAIN_FILTERS: dict[str, Callable] = {
    "live": lambda h: np.isin(h.d.r["code"], np.array(sorted(h.d.live_codes))),
}


# ---------------------------------------------------------------- harness
class Harness:
    def __init__(self, d: Data | None = None) -> None:
        self.d = d = d or Data()
        self.f = Features(d)
        r = d.r
        n = np.arange(len(r["code"])) - d.start[d.pidx]
        # Training queries: every row, as of its own kickoff. Same keys as eval queries.
        self.tq = {"p": d.pidx, "n": n, "t": r["kickoff"], "team": r["team"], "opp": r["opp"], "home": r["home"],
                   "season": r["season"], "pos": r["pos"], "leak": r["total_points"]}
        ok = n >= 1
        ok[ok] = self.active(d.pidx[ok], n[ok], r["kickoff"][ok])
        self.train_ok = ok
        self._tcols: dict[str, np.ndarray] = {}
        self._season_teams = {si: np.unique(d.m["team"][d.m["season"] == si]) for si in range(len(SEASONS))}
        self._own = {(int(p), int(s), int(f)): float(y) for p, s, f, y in
                     zip(d.pidx, r["season"], r["fixture"], r["total_points"])}

    def active(self, p, n, t):
        """Appeared (minutes > 0) in at least 1 of the team's last 5 matches before t, where the team is that of
        the player's last row before t. p: player index, n >= 1: the player's rows before t."""
        d = self.d
        last = d.start[p] + n - 1
        team = d.r["team"][last]
        ti = np.searchsorted(d.teams, team)
        nm = d.team_count_before(ti, t)
        first = d.mstart[ti] + np.maximum(nm - APPEAR_WINDOW, 0)
        lo = np.where(nm > 0, d.m["kickoff"][np.minimum(first, len(d.m["kickoff"]) - 1)], np.inf)
        ok = np.zeros(len(p), bool)
        for j in range(int(n.max(initial=0))):
            idx = np.maximum(last - j, 0)
            valid = (j < n) & (d.r["kickoff"][idx] >= lo)
            if not valid.any():
                break
            ok |= valid & (d.r["team"][idx] == team) & (d.r["minutes"][idx] > 0)
        return ok

    def eval_rows(self, cuts: list[tuple[int, int, float]]) -> dict:
        """Player-gameweek rows (PROTOCOL.md section 2) plus fixture-level queries q (q["row"] -> row)."""
        d = self.d
        last_gw = {}  # last GW of a season with rows and every fixture finished
        for si in range(len(SEASONS)):
            last_gw[si] = int(d.r["gw"][d.r["season"] == si].max())
            last_gw[si] = min([last_gw[si], *[g - 1 for s, g in d.unfinished if s == si]])
        E = {k: [] for k in ("cut", "season", "gw", "h", "p", "code", "n", "team", "pos", "regular", "live",
                             "y", "ymin", "full3")}
        Q = {k: [] for k in ("row", "cut", "p", "n", "t", "team", "opp", "home", "season", "pos", "leak")}
        stats = []
        allp = np.arange(len(d.codes))
        for ci, (si, g, T, gmax) in enumerate(cuts):
            n = d.count_before(allp, np.full(len(allp), T))
            p, n = allp[n >= 1], n[n >= 1]
            act = self.active(p, n, np.full(len(p), T))
            p, n = p[act], n[act]
            last = d.start[p] + n - 1
            team = d.r["team"][last]
            # A relegated team's last 5 matches are last season's: it plays no target GW, so drop it here.
            ins = np.isin(team, self._season_teams[si])
            out_of_season = int((~ins).sum())
            p, n, last, team = p[ins], n[ins], last[ins], team[ins]
            same = d.r["season"][last] == si
            pos = np.array([int(d.r["pos"][li]) if s else d.pos_of.get((si, int(d.codes[pp])), int(d.r["pos"][li]))
                            for pp, li, s in zip(p, last, same)], dtype=int)  # position from the target season
            regular = self.f.last_mean("minutes", 3, p, n) >= REGULAR_MIN
            code = d.codes[p]
            live = np.isin(code, np.array(sorted(d.live_codes)))
            nh = np.zeros(len(p), int)
            blanks = 0
            row0 = len(E["cut"])
            for h in range(1, HORIZONS + 1):
                gt = g + h - 1
                if gt > min(last_gw[si], gmax):  # past the season or the cutoff kind, or not finished yet
                    break
                for k in range(len(p)):
                    fx = d.team_gw.get((si, gt, int(team[k])))
                    if not fx:
                        blanks += 1  # team blank: prediction 0, left out of the metrics
                        continue
                    nh[k] += 1
                    pk = int(p[k])
                    y, ymin = d.target.get((pk, si, gt), (0.0, 0.0))  # left or no row: 0, kept
                    row = len(E["cut"])
                    for key, v in (("cut", ci), ("season", si), ("gw", gt), ("h", h), ("p", pk), ("code", int(code[k])),
                                   ("n", int(n[k])), ("team", int(team[k])), ("pos", int(pos[k])),
                                   ("regular", bool(regular[k])), ("live", bool(live[k])), ("y", y), ("ymin", ymin),
                                   ("full3", False)):
                        E[key].append(v)
                    for opp, home, fid in fx:
                        for key, v in (("row", row), ("cut", ci), ("p", pk), ("n", int(n[k])), ("t", T),
                                       ("team", int(team[k])), ("opp", opp), ("home", home), ("season", si),
                                       ("pos", int(pos[k])), ("leak", self._own.get((pk, si, fid), 0.0))):
                            Q[key].append(v)
            full = {int(pp) for pp, c in zip(p, nh) if c == HORIZONS}
            for i in range(row0, len(E["cut"])):
                E["full3"][i] = E["p"][i] in full
            stats.append({"season": SEASONS[si], "gw": g, "players": int(len(p)), "rows": len(E["cut"]) - row0,
                          "blank_rows": blanks, "full3_players": len(full), "team_not_in_season": out_of_season})
        E = {k: np.array(v) for k, v in E.items()}
        E["q"] = {k: np.array(v) for k, v in Q.items()}
        E["cuts"] = cuts
        E["stats"] = stats
        E["_cols"] = {}
        return E

    # ------------------------------------------------------------ features
    def _col(self, cache, q, name):
        if name not in cache:
            cache[name] = self.f.matrix([name], q)[:, 0]
        return cache[name]

    def X(self, names, E=None):
        if E is None:
            return np.column_stack([self._col(self._tcols, self.tq, nm) for nm in names])
        return np.column_stack([self._col(E["_cols"], E["q"], nm) for nm in names])

    # ------------------------------------------------------------ models
    def run(self, spec: dict, E: dict) -> dict:
        """Train per cutoff (rows before the deadline) and predict E. Returns pred per E row and fit info."""
        fit, predict = LEARNERS[spec["learner"]]
        names = spec["features"]
        Xtr, Xev = self.X(names), self.X(names, E)
        y = self.d.r["total_points"]
        base = self.train_ok.copy()
        if spec.get("train_filter"):
            base &= TRAIN_FILTERS[spec["train_filter"]](self)
        rng = np.random.default_rng(spec["bootstrap"]) if spec.get("bootstrap") is not None else None
        q = E["q"]
        bounds = np.searchsorted(q["cut"], np.arange(len(E["cuts"]) + 1))
        pq = np.zeros(len(q["cut"]))
        n_train, nan_train = [], 0
        for ci, (_, _, T, _) in enumerate(E["cuts"]):
            idx = np.flatnonzero(base & (self.tq["t"] < T))
            if rng is not None:
                idx = idx[rng.integers(0, len(idx), len(idx))]
            n_train.append(len(idx))
            Xi = Xtr[idx]
            nan_train += int(np.isnan(Xi).sum())
            extra = ({"idx": idx, "minutes": self.d.r["minutes"][idx]},) if spec["learner"] in AUX_LEARNERS else ()
            model = fit(Xi, y[idx], spec, *extra)
            a, b = bounds[ci], bounds[ci + 1]
            pq[a:b] = predict(model, Xev[a:b])
        pred = np.bincount(q["row"], pq, minlength=len(E["cut"]))  # doubles: sum the fixtures
        return {"pred": pred, "n_train_min": int(min(n_train)), "n_train_max": int(max(n_train)),
                "nan_filled_train": nan_train, "nan_filled_eval": int(np.isnan(Xev).sum())}


# ---------------------------------------------------------------- metrics
def rank(x):
    """Average ranks (ties share the mean rank)."""
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    _, inv = np.unique(x, return_inverse=True)
    return (np.bincount(inv, r) / np.bincount(inv))[inv]


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return math.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def sums3(E, pred, sel):
    """3-GW sums per player-cutoff with all 3 horizons: (cut, pos, pred sum, actual sum)."""
    m = sel & E["full3"]
    key = E["cut"][m] * 10**6 + E["p"][m]
    u, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return (E["cut"][m][first], E["pos"][m][first], np.bincount(inv, pred[m]), np.bincount(inv, E["y"][m]))


def metrics(E: dict, pred: np.ndarray, sel: np.ndarray | None = None) -> dict:
    sel = np.ones(len(E["y"]), bool) if sel is None else sel
    y, h = E["y"], E["h"]
    e2 = (pred - y) ** 2
    out = {"rows": int(sel.sum()), "mean_pred": float(pred[sel].mean()), "mean_actual": float(y[sel].mean()),
           "mse": float(e2[sel].mean()),
           "mse_h": {str(k): float(e2[sel & (h == k)].mean()) for k in range(1, HORIZONS + 1)}}
    cut, pos, ps, ys = sums3(E, pred, sel)
    sp, gain, best = [], 0.0, 0.0
    for c in np.unique(cut):
        for pi, name in enumerate(POSITIONS):
            j = np.flatnonzero((cut == c) & (pos == pi))
            if len(j) >= MIN_GROUP:
                s = spearman(ps[j], ys[j])
                if not math.isnan(s):
                    sp.append(s)
            k = SQUAD[name]
            if len(j) >= k:
                pool = ys[j].mean()
                gain += (ys[j[np.argsort(-ps[j], kind="stable")[:k]]] - pool).sum()
                best += (np.sort(ys[j])[-k:] - pool).sum()
    out["spearman3"] = float(np.mean(sp)) if sp else math.nan
    out["spearman_groups"] = len(sp)
    out["capture_pct"] = float(100 * gain / best) if best > 0 else math.nan
    out["rmse3"] = float(np.sqrt(((ps - ys) ** 2).mean())) if len(ps) else math.nan
    out["player_cutoffs_full3"] = int(len(ps))
    m1 = sel & (h == 1)
    p1, y1, c1 = pred[m1], y[m1], E["cut"][m1]
    out["pearson_h1"] = float(np.corrcoef(p1, y1)[0, 1])
    out["calibration_slope_h1"] = {}
    for pi, name in enumerate(POSITIONS):
        j = E["pos"][m1] == pi
        out["calibration_slope_h1"][name] = float(np.cov(p1[j], y1[j])[0, 1] / p1[j].var(ddof=1))
    top, cap = [], []
    for c in np.unique(c1):
        j = np.flatnonzero(c1 == c)
        top.append(j[p1[j] >= np.quantile(p1[j], 0.9)])  # top decile of predictions within the cutoff
        cap.append(y1[j[np.argmax(p1[j])]])
    top = np.concatenate(top)
    out["top_decile_bias_h1"] = float((y1[top] - p1[top]).mean())
    out["captain_mean_pts"] = float(np.mean(cap))
    ym = E["ymin"][m1]
    cats = {"Zeros": ym == 0, "Blanks": (ym > 0) & (y1 <= 2), "Tickers": (ym > 0) & (y1 >= 3) & (y1 <= 4),
            "Haulers": (ym > 0) & (y1 >= 5)}
    out["rmse_category_h1"] = {k: float(np.sqrt(((p1[v] - y1[v]) ** 2).mean())) for k, v in cats.items()}
    out["n_category_h1"] = {k: int(v.sum()) for k, v in cats.items()}
    return out


def report_metrics(E, pred) -> dict:
    """All PROTOCOL section 4 metrics, plus MSE and Spearman on the regulars subset."""
    m = metrics(E, pred)
    reg = metrics(E, pred, E["regular"])
    m["regulars"] = {"rows": reg["rows"], "mse": reg["mse"], "spearman3": reg["spearman3"]}
    return m


# ---------------------------------------------------------------- significance and adoption
def dm(E: dict, pred_base, pred_new, sel=None, lag: int = 2) -> dict:
    """Diebold-Mariano on per-cutoff mean squared-error difference (base - new), Newey-West variance at lag 2.
    One-sided p: small when new is better."""
    sel = np.ones(len(E["y"]), bool) if sel is None else sel
    diff = (pred_base - E["y"]) ** 2 - (pred_new - E["y"]) ** 2
    cuts = E["cut"][sel]
    ds = np.bincount(cuts, diff[sel]) / np.maximum(np.bincount(cuts), 1)
    ds = ds[np.bincount(cuts) > 0]  # chronological: cut index follows the deadline order
    T = len(ds)
    u = ds - ds.mean()
    s = u @ u / T + 2 * sum((1 - L / (lag + 1)) * (u[L:] @ u[:-L]) / T for L in range(1, lag + 1))
    se = math.sqrt(max(s, 0.0) / T)
    stat = ds.mean() / se if se > 0 else math.nan
    return {"mean_diff": float(ds.mean()), "se": se, "stat": float(stat),
            "p_one_sided": float(0.5 * math.erfc(stat / math.sqrt(2))) if se > 0 else math.nan, "n_cutoffs": T}


def holm(ps: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, same order as given."""
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = run
    return adj


def adoption(base: dict, new: dict, p: float) -> dict:
    """PROTOCOL.md section 5. base/new: metrics(); p: one-sided DM p (Holm-adjusted when variants > 1)."""
    c = {
        "1_p_lt_0.01": p < 0.01,
        "2_mse_drop_ge_0.5pct": (base["mse"] - new["mse"]) / base["mse"] >= 0.005,
        "3_spearman_drop_le_0.01": new["spearman3"] >= base["spearman3"] - 0.01,
        "4_calibration_slope_in_0.9_1.1": all(0.9 <= s <= 1.1 for s in new["calibration_slope_h1"].values()),
        "5_top_decile_abs_bias_le_0.3": abs(new["top_decile_bias_h1"]) <= 0.3,
        "6_capture_drop_le_1pt": new["capture_pct"] >= base["capture_pct"] - 1.0,
    }
    c["adopt"] = all(c.values())
    c["mse_change_pct"] = 100 * (new["mse"] - base["mse"]) / base["mse"]
    return c


# ---------------------------------------------------------------- leak check and results
def check_asof(h: Harness, names: list[str], cut: tuple[int, int, float, int], seed: int = 0) -> dict:
    """Scramble every row and team match at or after the cutoff; nothing computed as of the cutoff (training
    mask, features of rows that kicked off at or before it, eval queries at it) may change."""
    d, T = h.d, cut[2]
    rng = np.random.default_rng(seed)
    d2 = copy.copy(d)
    d2.r, d2.m = dict(d.r), dict(d.m)
    fut, mfut = d.r["kickoff"] >= T, d.m["kickoff"] >= T
    for k, v in d.r.items():
        if v.dtype.kind == "f" and k != "kickoff":
            d2.r[k] = np.where(fut, rng.integers(0, 120, len(v)).astype(float), v)
    for k in ("gf", "ga", "xgf", "xga"):
        d2.m[k] = np.where(mfut, rng.random(len(mfut)) * 5, d.m[k])
    h2 = Harness(d2)
    rows = d.r["kickoff"] <= T
    names = [n for n in names if n != "leak_target"]
    E1, E2 = h.eval_rows([cut]), h2.eval_rows([cut])
    same_train = bool(np.array_equal(h.train_ok[rows], h2.train_ok[rows]))
    feat_train = bool(np.allclose(h.X(names)[rows], h2.X(names)[rows], equal_nan=True))
    feat_eval = bool(np.allclose(h.X(names, E1), h2.X(names, E2), equal_nan=True))
    same_pop = bool(np.array_equal(E1["p"], E2["p"]))
    at_cut = int((d.r["kickoff"] == T).sum())
    return {"cutoff": [SEASONS[cut[0]], cut[1]], "features": names, "rows_checked": int(rows.sum()),
            "rows_at_cutoff_own_value_scrambled": at_cut, "train_mask_same": same_train,
            "train_features_same": feat_train, "eval_population_same": same_pop, "eval_features_same": feat_eval,
            "pass": same_train and feat_train and same_pop and feat_eval}


def _json(x):
    if isinstance(x, dict):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(x) else float(x)
    return x


def write_results(rung: str, payload: dict) -> pathlib.Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{rung}.json"
    path.write_text(json.dumps(_json(payload), indent=1) + "\n")
    return path


def print_table(models: dict[str, dict]) -> None:
    """Compact report: one line per model."""
    print(f"{'model':12s} {'MSE':>6s} {'h1':>6s} {'h2':>6s} {'h3':>6s} {'Spear3':>6s} {'capt%':>6s} {'capt':>5s} "
          f"{'bias10':>6s} {'slope G/D/M/F':>20s} {'RMSE Z/B/T/H':>24s} {'regMSE':>6s} {'regSp':>6s}")
    for name, m in models.items():
        sl = "/".join(f"{v:.2f}" for v in m["calibration_slope_h1"].values())
        rc = "/".join(f"{v:.2f}" for v in m["rmse_category_h1"].values())
        print(f"{name:12s} {m['mse']:6.3f} {m['mse_h']['1']:6.3f} {m['mse_h']['2']:6.3f} {m['mse_h']['3']:6.3f} "
              f"{m['spearman3']:6.3f} {m['capture_pct']:6.1f} {m['captain_mean_pts']:5.2f} "
              f"{m['top_decile_bias_h1']:+6.2f} {sl:>20s} {rc:>24s} {m['regulars']['mse']:6.3f} "
              f"{m['regulars']['spearman3']:6.3f}")


def _selftest() -> None:
    assert list(rank(np.array([3.0, 1.0, 3.0, 2.0]))) == [2.5, 0.0, 2.5, 1.0]
    assert abs(spearman(np.arange(5.0), np.arange(5.0) ** 3) - 1) < 1e-12
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    E = {"y": np.zeros(40), "cut": np.repeat(np.arange(20), 2)}
    r = dm(E, np.ones(40), np.full(40, 0.5))
    assert abs(r["mean_diff"] - 0.75) < 1e-12 and r["se"] == 0
    print("selftest ok")


if __name__ == "__main__":
    _selftest()
