
"""Lineup-aware model: points ~ own form + fixture + who you play WITH + who you play AGAINST. Scratch."""
from __future__ import annotations
import bisect, collections, json, pathlib, sys
import numpy as np

LOOKAHEAD, MIN_MTM, SEASON = 3, 60.0, "2024-25"
POS = ["GKP", "DEF", "MID", "FWD"]
SQUAD = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}

raw = json.loads((pathlib.Path.home() / ".cache/lazyfpl/games.json").read_text())
played = [g for g in raw["games"] if not g["upcoming"]]
KEY = "player_code" if "player_code" in played[0] else "player_id"
print("player key:", KEY)
by_player = collections.defaultdict(list)
for g in played: by_player[g[KEY]].append(g)
codes = sorted(by_player); cidx = {c: k for k, c in enumerate(codes)}; NP = len(codes)

# expected minutes share (EWMA h=1 game) of any player as of time t
em_kos, em_after = {}, {}
for c, gs in by_player.items():
    gs.sort(key=lambda g: g["kickoff"])
    acc, wsum, out = 0.0, 0.0, [0.0]
    for g in gs:
        acc = acc * 0.5 + (g["minutes"] or 0) / 90; wsum = wsum * 0.5 + 1; out.append(acc / wsum)
    em_kos[c] = [g["kickoff"] for g in gs]; em_after[c] = out
def expected_min(c, t): return em_after[c][bisect.bisect_left(em_kos[c], t)]

lineup = collections.defaultdict(list)  # (kickoff, team) -> [(code, minutes share)]
for g in played: lineup[(g["kickoff"], g["team"])].append((g[KEY], (g["minutes"] or 0) / 90))

# target rows (same construction as eval_recency, h=12 points, h=1 minutes)
rows = []
for c, gs in by_player.items():
    pts = np.array([g["points"] or 0 for g in gs], float); mins = np.array([(g["minutes"] or 0) / 90 for g in gs])
    for i in range(3, len(gs)):
        lag = np.arange(i)[::-1]; w12 = 0.5 ** (lag / 12); w1 = 0.5 ** lag
        t = gs[i]
        rows.append(dict(code=c, i=i, ko=t["kickoff"], y=pts[i], mtm=mins[i-3:i].mean() * 90, pos=t["position"],
                         team=t["team"], opp=t["opponent"],
                         base=[1.0, w12 @ pts[:i] / w12.sum(), w1 @ mins[:i] / w1.sum(), float(t["is_home"]), t["opponent_strength"],
                               t["team_strength"], t["team_strength"] - t["opponent_strength"], *[float(t["position"] == p) for p in POS]]))
row_of = {(r["code"], r["i"]): k for k, r in enumerate(rows)}
B = np.array([r["base"] for r in rows]); scale = B.std(0); scale[0] = 1; scale[scale == 0] = 1; B = B / scale
D0 = B.shape[1]; L = 4 * NP  # blocks: [def-with, def-against, att-with, att-against]

def sparse(r, minutes_of):
    """lineup columns and values for row r; minutes_of(code, kickoff) gives the share used."""
    g = 0 if r["pos"] in ("GKP", "DEF") else 1
    cols, vals = [], []
    for c, _ in lineup[(r["ko"], r["team"])]:
        if c != r["code"]:
            v = minutes_of(c, r["ko"])
            if v > 0: cols.append(D0 + (2 * g) * NP + cidx[c]); vals.append(v)
    for c, _ in lineup[(r["ko"], r["opp"])]:
        v = minutes_of(c, r["ko"])
        if v > 0: cols.append(D0 + (2 * g + 1) * NP + cidx[c]); vals.append(v)
    return np.array(cols, int), np.array(vals, float)

actual_share = {(c, ko): m for (ko, team), ps in lineup.items() for c, m in ps}
def actual_min(c, ko): return actual_share.get((c, ko), 0.0)

season_ko = collections.defaultdict(list)
for g in played:
    if g["session"] == SEASON: season_ko[g["gw"]].append(g["kickoff"])
CUTS = [(gw, min(season_ko[gw])) for gw in range(8, 36)]

order = np.argsort([r["ko"] for r in rows], kind="stable")
XtX = np.zeros((D0 + L, D0 + L)); Xty = np.zeros(D0 + L); ptr = 0
lams = [3, 10, 30, 100]
res = {k: [] for k in ["base"] + [f"lineup lam={l}" for l in lams] + [f"lineup lam={l}, real lineups" for l in lams]}
for cgw, cut in CUTS:
    while ptr < len(order) and rows[order[ptr]]["ko"] < cut:  # add training rows before the cutoff
        k = order[ptr]; ptr += 1; r = rows[k]
        if r["mtm"] < MIN_MTM: continue
        b = B[k]; cols, vals = sparse(r, actual_min)  # training: real lineups of past matches
        XtX[:D0, :D0] += np.outer(b, b); Xty[:D0] += b * r["y"]
        if len(cols):
            XtX[np.ix_(range(D0), cols)] += np.outer(b, vals); XtX[np.ix_(cols, range(D0))] += np.outer(vals, b)
            XtX[np.ix_(cols, cols)] += np.outer(vals, vals); Xty[cols] += vals * r["y"]
    sol = {}
    pen = np.r_[0, np.full(D0 - 1, 1e-2)]
    sol["base"] = np.r_[np.linalg.solve(XtX[:D0, :D0] + np.diag(pen), Xty[:D0]), np.zeros(L)]
    for l in lams:
        sol[l] = np.linalg.solve(XtX + np.diag(np.r_[pen, np.full(L, float(l))]), Xty)
    # eval: players with 3 future fixtures, regulars as of the cutoff
    for c, gs in by_player.items():
        i0 = bisect.bisect_left(em_kos[c], cut)
        if i0 < 3 or len(gs) - i0 < LOOKAHEAD: continue
        r0 = row_of[(c, i0)]
        if rows[r0]["mtm"] < MIN_MTM: continue
        fx = [row_of[(c, i0 + j)] for j in range(LOOKAHEAD)]
        act = sum(rows[k]["y"] for k in fx)
        hist = B[r0][[1, 2]]
        preds = collections.defaultdict(float)
        for k in fx:
            b = B[k].copy(); b[[1, 2]] = hist  # form as of the cutoff, fixture features of each fixture
            ce, ve = sparse(rows[k], lambda cc, ko: expected_min(cc, cut))
            ca, va = sparse(rows[k], actual_min)
            preds["base"] += b @ sol["base"][:D0]
            for l in lams:
                preds[f"lineup lam={l}"] += b @ sol[l][:D0] + (sol[l][ce] @ ve if len(ce) else 0)
                preds[f"lineup lam={l}, real lineups"] += b @ sol[l][:D0] + (sol[l][ca] @ va if len(ca) else 0)
        for m, p in preds.items(): res[m].append((cgw, rows[r0]["pos"], p, act))
    print(f"GW{cgw}: {ptr} rows seen", file=sys.stderr, flush=True)

def rank(x): return np.argsort(np.argsort(x))
def score(lst):
    c = np.array([x[0] for x in lst]); ps = np.array([x[1] for x in lst]); p = np.array([x[2] for x in lst]); a = np.array([x[3] for x in lst])
    sp, pr, pick, orc, bas = [], [], [], [], []
    for cg in sorted(set(c)):
        i = c == cg; sp.append(np.corrcoef(rank(p[i]), rank(a[i]))[0, 1]); pr.append(np.corrcoef(p[i], a[i])[0, 1])
        for pos, k in SQUAD.items():
            j = np.where(i & (ps == pos))[0]
            if len(j) < k: continue
            pick.append(a[j[np.argsort(-p[j])[:k]]].mean()); orc.append(np.sort(a[j])[-k:].mean()); bas.append(a[j].mean())
    pick, orc, bas = map(np.array, (pick, orc, bas))
    return dict(rmse=np.sqrt(((p - a) ** 2).mean()), pr=np.mean(pr), sp=np.mean(sp), ppp=pick.mean(),
                cap=(pick - bas).sum() / (orc - bas).sum() * 100, se=(p - a) ** 2, sps=np.array(sp), picks=pick, cuts=c)
S = {m: score(v) for m, v in res.items()}
print(f"{len(res['base'])} player-cutoffs")
for m, s in S.items():
    print(f"{m:32s} rmse3 {s['rmse']:.3f}  pearson {s['pr']:.3f}  spearman {s['sp']:.3f}  pts/pick {s['ppp']:.2f}  capture {s['cap']:.1f}%")
b = S["base"]
for m, s in S.items():
    if m == "base": continue
    per = np.array([(s["se"] - b["se"])[s["cuts"] == c].mean() for c in sorted(set(s["cuts"]))])
    dsp, dp = s["sps"] - b["sps"], s["picks"] - b["picks"]
    print(f"{m:32s} vs base: dMSE3 {per.mean():+.2f} (SE {per.std(ddof=1)/np.sqrt(len(per)):.2f})  dSpear {dsp.mean():+.3f} (SE {dsp.std(ddof=1)/np.sqrt(len(dsp)):.3f})  dpts/pick {dp.mean():+.2f} (SE {dp.std(ddof=1)/np.sqrt(len(dp)):.2f})")
