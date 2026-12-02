
"""How fast does form decay? Sweep EWMA half-lives and training-row recency weights. Scratch."""
from __future__ import annotations
import collections, datetime, json, pathlib, sys
import numpy as np

LOOKAHEAD, MIN_MTM, SEASON = 3, 60.0, "2024-25"
POS = ["GKP", "DEF", "MID", "FWD"]
SQUAD = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
CUTOFF_GWS = range(8, 36)
HALF = [0.5, 1, 2, 3, 5, 8, 12, 20, 40, 1e9]  # in games; 1e9 = plain career mean

raw = json.loads((pathlib.Path.home() / ".cache/lazyfpl/games.json").read_text())
played = [g for g in raw["games"] if not g["upcoming"]]
by_player = collections.defaultdict(list)
for g in played: by_player[g["player_id"]].append(g)

# Per (player, i): features from games[:i] (history) + fixture features of games[i].
P, I, KO, Y, POSN, MTM, FIX = [], [], [], [], [], [], []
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
        MTM.append(mins[i-3:i].mean() * 90)
        FIX.append([float(t["is_home"]), t["opponent_strength"], t["team_strength"],
                    t["team_strength"] - t["opponent_strength"], *[float(t["position"] == p) for p in POS]])
P, I, Y, MTM, FIX = map(np.array, (P, I, Y, MTM, FIX)); KO = np.array(KO); POSN = np.array(POSN)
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

def run(hist_cols, sample_halflife_days=None, lam=1.0):
    """hist_cols: list of arrays (one value per row) taken from history; fixture features added."""
    H = np.column_stack(hist_cols)
    preds, acts, cuts, poss = [], [], [], []
    for cgw, cut in CUTS.items():
        tr = (KO < cut) & (MTM >= MIN_MTM)
        X = np.c_[H[tr], FIX[tr]]; y = Y[tr]
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - mu) / sd]
        if sample_halflife_days:
            age = (datetime.datetime.fromisoformat(cut.replace("Z", "+00:00")).timestamp() - KO_DT[tr]) / 86400
            sw = 0.5 ** (age / sample_halflife_days)
        else:
            sw = np.ones(len(y))
        w = np.linalg.solve((Z * sw[:, None]).T @ Z + lam * np.eye(Z.shape[1]), (Z * sw[:, None]).T @ y)
        for c2, _, r0, rows, act, pos in (e for e in EVAL if e[0] == cgw):
            Xe = np.c_[np.repeat(H[[r0]], len(rows), 0), FIX[rows]]
            preds.append((np.c_[np.ones(len(rows)), (Xe - mu) / sd] @ w).sum())
            acts.append(act); cuts.append(cgw); poss.append(pos)
    p, a, c, ps = map(np.array, (preds, acts, cuts, poss))
    sp, pick, orc, bas = [], [], [], []
    for cg in sorted(set(c)):
        i = c == cg; sp.append(np.corrcoef(rank(p[i]), rank(a[i]))[0, 1])
        for pos, k in SQUAD.items():
            j = np.where(i & (ps == pos))[0]
            if len(j) < k: continue
            pick.append(a[j[np.argsort(-p[j])[:k]]].mean()); orc.append(np.sort(a[j])[-k:].mean()); bas.append(a[j].mean())
    pick, orc, bas = map(np.array, (pick, orc, bas))
    return dict(rmse=float(np.sqrt(((p - a) ** 2).mean())), sp=float(np.mean(sp)),
                ppp=float(pick.mean()), cap=float((pick - bas).sum() / (orc - bas).sum() * 100),
                se=(p - a) ** 2, sps=np.array(sp), picks=pick, cuts=c)

def fmt(name, r): return f"{name:34s} rmse3 {r['rmse']:.3f}  spearman {r['sp']:.3f}  pts/pick {r['ppp']:.2f}  capture {r['cap']:.1f}%"

print(f"{len(EVAL)} eval player-cutoffs, {len(Y)} rows")
print("\n== E1: one half-life h for both points and minutes ==")
e1 = {}
for h in HALF:
    e1[h] = run([EW_PTS[h], EW_MIN[h]]); print(fmt(f"h={h:g} games", e1[h]))

print("\n== E2: separate half-lives, points x minutes (RMSE3 / Spearman) ==")
grid = {}
for hp in HALF:
    line = []
    for hm in HALF:
        r = run([EW_PTS[hp], EW_MIN[hm]]); grid[(hp, hm)] = r
        line.append(f"{r['rmse']:.3f}/{r['sp']:.3f}")
    print(f"pts h={hp:<6g} " + "  ".join(line))
print("cols: minutes h =", HALF)
best = min(grid, key=lambda k: grid[k]["rmse"]); bests = max(grid, key=lambda k: grid[k]["sp"])
print("best by RMSE:", best, fmt("", grid[best])); print("best by Spearman:", bests, fmt("", grid[bests]))

print("\n== E3: two timescales for points (short + long) plus best minutes ==")
hm = best[1]
e3 = {}
for hs in [1, 2, 3, 5]:
    for hl in [20, 40, 1e9]:
        e3[(hs, hl)] = run([EW_PTS[hs], EW_PTS[hl], EW_MIN[hm]]); print(fmt(f"pts {hs:g}+{hl:g}, min {hm:g}", e3[(hs, hl)]))

print("\n== E4: weight recent training rows (half-life in days), features = best E2 ==")
e4 = {}
for d in [None, 730, 365, 180, 90, 45]:
    e4[d] = run([EW_PTS[best[0]], EW_MIN[best[1]]], sample_halflife_days=d); print(fmt(f"row half-life {d} days", e4[d]))

def paired(a, b, label):
    per = np.array([(a["se"] - b["se"])[a["cuts"] == c].mean() for c in sorted(set(a["cuts"]))])
    dsp, dp = a["sps"] - b["sps"], a["picks"] - b["picks"]
    print(f"{label}: dMSE3 {per.mean():+.2f} (SE {per.std(ddof=1)/np.sqrt(len(per)):.2f}), d spearman {dsp.mean():+.3f} (SE {dsp.std(ddof=1)/np.sqrt(len(dsp)):.3f}), d pts/pick {dp.mean():+.2f} (SE {dp.std(ddof=1)/np.sqrt(len(dp)):.2f})")
print("\n== paired vs plain career mean (h=1e9 both) ==")
paired(grid[best], grid[(1e9, 1e9)], f"best E2 {best} - career mean")
paired(grid[(3, best[1])], grid[best], f"pts h=3 (hot form) - best E2")
paired(grid[best], grid[(best[0], 1e9)], f"best minutes h - career minutes")
