
"""How fast does form decay? Sweep EWMA half-lives and training-row recency weights. Scratch."""
from __future__ import annotations
import collections, datetime, json, pathlib, sys
import numpy as np

LOOKAHEAD, MIN_MTM, SEASON = 3, 60.0, "2024-25"
POS = ["GKP", "DEF", "MID", "FWD"]
SQUAD = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
CUTOFF_GWS = range(8, 36)
HALF = [1, 12, 1e9]  # in games; 1e9 = plain career mean

raw = json.loads((pathlib.Path.home() / ".cache/lazyfpl/games.json").read_text())
played = [g for g in raw["games"] if not g["upcoming"]]
by_player = collections.defaultdict(list)
for g in played: by_player[g["player_id"]].append(g)

# Per (player, i): features from games[:i] (history) + fixture features of games[i].
P, I, KO, Y, POSN, MTM, FIX, MIN_T, SEL, GRP = [], [], [], [], [], [], [], [], [], []
EW_PTS = {h: [] for h in HALF}; EW_MIN = {h: [] for h in HALF}
for pid, gs in by_player.items():
    gs.sort(key=lambda g: g["kickoff"])
    pts = np.array([g["points"] or 0 for g in gs], float)
    mins = np.array([(g["minutes"] or 0) / 90 for g in gs], float)
    for i in range(3, len(gs)):
        lag = np.arange(i)[::-1]  # 0 = most recent prior game
        for h in HALF:
            w = 0.5 ** (lag / h)
            EW_PTS[h].append(w @ pts[:i] / w.sum()); EW_MIN[h].append(w @ mins[:i] / w.sum())
        t = gs[i]
        P.append(pid); I.append(i); KO.append(t["kickoff"]); Y.append(pts[i]); POSN.append(t["position"])
        MTM.append(mins[i-3:i].mean() * 90); MIN_T.append(t["minutes"] or 0)
        SEL.append(np.log1p(max(gs[i-1]["selected"], 0))); GRP.append(f'{t["session"]}|{t["gw"]}|{t["position"]}')
        FIX.append([float(t["is_home"]), t["opponent_strength"], t["team_strength"],
                    t["team_strength"] - t["opponent_strength"], *[float(t["position"] == p) for p in POS]])
P, I, Y, MTM, FIX, MIN_T, SEL = map(np.array, (P, I, Y, MTM, FIX, MIN_T, SEL)); GRP = np.unique(np.array(GRP), return_inverse=True)[1]; KO = np.array(KO); POSN = np.array(POSN)
EW_PTS = {h: np.array(v) for h, v in EW_PTS.items()}; EW_MIN = {h: np.array(v) for h, v in EW_MIN.items()}
row_of = {(p, i): k for k, (p, i) in enumerate(zip(P, I))}
KO_DT = np.array([datetime.datetime.fromisoformat(k.replace("Z", "+00:00")).timestamp() for k in KO])

# eval rows: per cutoff, players with >= 3 prior games, mtm >= 60, 3 future fixtures.
# history features come from the row of fixture 1 (all games before the cutoff), fixture features per fixture.
season_ko = collections.defaultdict(list)
for g in played:
    if g["session"] == SEASON: season_ko[g["gw"]].append(g["kickoff"])
EVAL = []  # (cutoff, hist_row, [fixture rows], actual sum, pos)
for cgw in CUTOFF_GWS:
    cut = min(season_ko[cgw])
    for pid, gs in by_player.items():
        i0 = sum(1 for g in gs if g["kickoff"] < cut)
        if i0 < 3 or len(gs) - i0 < LOOKAHEAD: continue
        r0 = row_of[(pid, i0)]
        if MTM[r0] < MIN_MTM: continue
        rows = [row_of[(pid, i0 + j)] for j in range(LOOKAHEAD)]
        EVAL.append((cgw, cut, r0, rows, Y[rows].sum(), POSN[r0]))
CUTS = {cgw: cut for cgw, cut, *_ in EVAL}


def rank(x): return np.argsort(np.argsort(x))

def adam(grad_fn, w, iters, lr):
    m = np.zeros_like(w); v = np.zeros_like(w)
    for t in range(1, iters + 1):
        g = grad_fn(w); m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        w = w - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return w

def softmax(a):
    a = a - a.max(1, keepdims=True); e = np.exp(a); return e / e.sum(1, keepdims=True)

def softmax_reg(Z, cls, K, iters=400, lr=0.05, l2=1e-3):
    Y1 = np.eye(K)[cls]; n, d = Z.shape
    def g(wf):
        W = wf.reshape(d, K); P_ = softmax(Z @ W)
        return (Z.T @ (P_ - Y1) / n + l2 * W).ravel()
    W = adam(g, np.zeros(d * K), iters, lr).reshape(d, K)
    return lambda Zn: softmax(Zn @ W)

def ridge_w(Z, y, lam=1.0): return np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ y)

# ---- fitters: (Z, y, mins, grp) -> predict(Zn) per fixture row ----
def fit_mse(Z, y, mins, grp):
    w = ridge_w(Z, y); return lambda Zn: Zn @ w

def fit_hurdle(Z, y, mins, grp):
    cls = np.where(mins == 0, 0, np.where(mins < 60, 1, 2))
    pc = softmax_reg(Z, cls, 3)
    w1, w2 = ridge_w(Z[cls == 1], y[cls == 1]), ridge_w(Z[cls == 2], y[cls == 2])
    return lambda Zn: (pc(Zn) * np.c_[np.zeros(len(Zn)), Zn @ w1, Zn @ w2]).sum(1)

def fit_cat(Z, y, mins, grp):
    yc = np.clip(y, -2, 15).astype(int) + 2
    vals = np.array([y[yc == k].mean() if (yc == k).any() else k - 2 for k in range(18)])
    pc = softmax_reg(Z, yc, 18); return lambda Zn: pc(Zn) @ vals

def make_listnet(lam, tau=2.0):
    def fit(Z, y, mins, grp):
        o = np.argsort(grp, kind="stable"); Zs, ys, gs = Z[o], y[o], grp[o]
        starts = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]; G = len(starts); n = len(ys)
        gid = np.repeat(np.arange(G), np.diff(np.r_[starts, n]))
        def gsoft(a):
            a = a - np.maximum.reduceat(a, starts)[gid]; e = np.exp(a); return e / np.add.reduceat(e, starts)[gid]
        p = gsoft(ys / tau)
        def g(w):
            s = Zs @ w
            return Zs.T @ (2 * (s - ys) / n + lam * (gsoft(s / tau) - p) / tau / G)
        w = adam(g, ridge_w(Zs, ys), 400, 0.01); return lambda Zn: Zn @ w
    return fit

def fit_mlp(Z, y, mins, grp, hidden=32, iters=1500, seeds=3):
    preds = []
    n, d = Z.shape
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        shapes = [(d, hidden), (hidden,), (hidden,), (1,)]
        sizes = [np.prod(s) for s in shapes]
        def unpack(w):
            out, k = [], 0
            for s, z in zip(shapes, sizes): out.append(w[k:k + z].reshape(s)); k += z
            return out
        def g(w):
            W1, b1, w2, b2 = unpack(w)
            a = Z @ W1 + b1; h = np.maximum(a, 0); r = (h @ w2 + b2 - y) * 2 / n
            dh = np.outer(r, w2) * (a > 0)
            return np.concatenate([(Z.T @ dh + 1e-4 * W1).ravel(), dh.sum(0), h.T @ r + 1e-4 * w2, [r.sum()]])
        w0 = np.concatenate([rng.normal(0, 1 / np.sqrt(d), d * hidden), np.zeros(hidden), rng.normal(0, 1 / np.sqrt(hidden), hidden), [y.mean()]])
        W1, b1, w2, b2 = unpack(adam(g, w0, iters, 0.01))
        preds.append((W1.copy(), b1.copy(), w2.copy(), b2.copy()))
    return lambda Zn: np.mean([np.maximum(Zn @ W1 + b1, 0) @ w2 + b2 for W1, b1, w2, b2 in preds], 0)

def run(hist_cols, fitter):
    H = np.column_stack(hist_cols)
    preds, acts, cuts, poss = [], [], [], []
    for cgw, cut in CUTS.items():
        tr = (KO < cut) & (MTM >= MIN_MTM)
        X = np.c_[H[tr], FIX[tr]]; mu, sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - mu) / sd]
        predict = fitter(Z, Y[tr], MIN_T[tr], GRP[tr])
        for _, _, r0, rows, act, pos in (e for e in EVAL if e[0] == cgw):
            Xe = np.c_[np.repeat(H[[r0]], len(rows), 0), FIX[rows]]
            preds.append(predict(np.c_[np.ones(len(rows)), (Xe - mu) / sd]).sum())
            acts.append(act); cuts.append(cgw); poss.append(pos)
    p, a, c, ps = map(np.array, (preds, acts, cuts, poss))
    sp, pr, pick, orc, bas = [], [], [], [], []
    for cg in sorted(set(c)):
        i = c == cg; sp.append(np.corrcoef(rank(p[i]), rank(a[i]))[0, 1]); pr.append(np.corrcoef(p[i], a[i])[0, 1])
        for pos, k in SQUAD.items():
            j = np.where(i & (ps == pos))[0]
            if len(j) < k: continue
            pick.append(a[j[np.argsort(-p[j])[:k]]].mean()); orc.append(np.sort(a[j])[-k:].mean()); bas.append(a[j].mean())
    pick, orc, bas = map(np.array, (pick, orc, bas))
    return dict(rmse=float(np.sqrt(((p - a) ** 2).mean())), bias=float((p - a).mean()), sp=float(np.mean(sp)), pr=float(np.mean(pr)),
                ppp=float(pick.mean()), cap=float((pick - bas).sum() / (orc - bas).sum() * 100),
                se=(p - a) ** 2, sps=np.array(sp), picks=pick, cuts=c)

def paired(a, b):
    per = np.array([(a["se"] - b["se"])[a["cuts"] == c].mean() for c in sorted(set(a["cuts"]))])
    dsp, dp = a["sps"] - b["sps"], a["picks"] - b["picks"]
    return f"dMSE3 {per.mean():+.2f} (SE {per.std(ddof=1)/np.sqrt(len(per)):.2f})  dSpear {dsp.mean():+.3f} (SE {dsp.std(ddof=1)/np.sqrt(len(dsp)):.3f})  dpts/pick {dp.mean():+.2f} (SE {dp.std(ddof=1)/np.sqrt(len(dp)):.2f})"

# ---- ceiling: split-half reliability of a regular's per-game points within a season ----
print("== ceiling: how much of next-3-fixture points is predictable ==")
for season in ["2022-23", "2023-24", "2024-25"]:
    odd, even, ns = [], [], []
    for pid, gs in by_player.items():
        s = [g for g in gs if g["session"] == season]
        if len(s) < 20 or np.mean([(g["minutes"] or 0) for g in s]) < 60: continue
        pts = np.array([g["points"] or 0 for g in s], float)
        odd.append(pts[0::2].mean()); even.append(pts[1::2].mean()); ns.append(len(s) / 2)
    r = np.corrcoef(odd, even)[0, 1]; n = np.mean(ns)
    rho1 = r / (n - (n - 1) * r); rho3 = 3 * rho1 / (1 + 2 * rho1)
    print(f"{season}: {len(odd)} regulars, split-half r {r:.3f}, games/half {n:.1f}, per-game reliability {rho1:.3f}, 3-fixture reliability {rho3:.3f}, max Pearson r with 3-fixture pts ~ {np.sqrt(rho3):.3f}")

F = [EW_PTS[12], EW_MIN[1]]
print("\n== losses / models (features: pts EWMA h=12, minutes EWMA h=1, fixture, position) ==")
res = {}
for name, cols, fitter in [
    ("mse (ridge)", F, fit_mse),
    ("hurdle: P(0/sub/60+) x pts|class", F, fit_hurdle),
    ("categorical CE over points", F, fit_cat),
    ("mse + listnet lam=1", F, make_listnet(1.0)),
    ("mse + listnet lam=10", F, make_listnet(10.0)),
    ("pooled MLP 32 (mse, 3 seeds)", F, fit_mlp),
    ("mse + log ownership", F + [SEL], fit_mse),
    ("hurdle + log ownership", F + [SEL], fit_hurdle),
    ("MLP + log ownership", F + [SEL], fit_mlp),
]:
    r = res[name] = run(cols, fitter)
    print(f"{name:34s} rmse3 {r['rmse']:.3f} bias {r['bias']:+.2f}  pearson {r['pr']:.3f}  spearman {r['sp']:.3f}  pts/pick {r['ppp']:.2f}  capture {r['cap']:.1f}%", flush=True)
print("\n== paired vs mse (ridge) ==")
for name in list(res)[1:]: print(f"{name:34s} {paired(res[name], res['mse (ridge)'])}")
