
"""Does team context help? Pooled ridge with and without teammate/opponent features. Scratch."""
from __future__ import annotations
import bisect, collections, json, pathlib, statistics, sys, types
import numpy as np

BACKTRACE, LOOKAHEAD, MIN_MTM, SEASON = 3, 3, 60.0, "2024-25"
POS = ["GKP", "DEF", "MID", "FWD"]
SQUAD = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
CUTOFF_GWS = range(8, 36)

raw = json.loads((pathlib.Path.home() / ".cache/lazyfpl/games.json").read_text())
# raw rows: the Game model is mid-change in the working tree; ISO kickoffs sort as strings
games = [types.SimpleNamespace(**g) for g in raw["games"] if not g["upcoming"]]
by_player = collections.defaultdict(list)
for g in games: by_player[g.player_id].append(g)
for v in by_player.values(): v.sort(key=lambda g: g.kickoff)

# team-game aggregates, keyed by kickoff (one match per team per kickoff)
scored = collections.defaultdict(lambda: collections.defaultdict(float))    # team -> ko -> pts of its players
conceded = collections.defaultdict(lambda: collections.defaultdict(float))  # team -> ko -> pts of players facing it
lineup = collections.defaultdict(lambda: collections.defaultdict(dict))     # team -> ko -> {pid: (minutes, points)}
for g in games:
    scored[g.team][g.kickoff] += g.points or 0
    conceded[g.opponent][g.kickoff] += g.points or 0
    lineup[g.team][g.kickoff][g.player_id] = (g.minutes or 0, g.points or 0)
kos = {t: sorted(v) for t, v in scored.items()}
kos_c = {t: sorted(v) for t, v in conceded.items()}

def last(series, keys, asof, n):
    i = bisect.bisect_left(keys, asof)
    return [series[k] for k in keys[max(0, i - n):i]]

def core_available(team, asof, exclude):
    """Minutes share, in the team's last game, of its 5 top scorers over its last 10 games (excluding the player)."""
    ks = kos.get(team, []); i = bisect.bisect_left(ks, asof)
    window = ks[max(0, i - 10):i]
    if not window: return 0.5
    tot = collections.Counter()
    for k in window:
        for pid, (m, p) in lineup[team][k].items():
            if pid != exclude: tot[pid] += p
    core = [pid for pid, _ in tot.most_common(5)]
    lastg = lineup[team][window[-1]]
    return float(np.mean([lastg.get(pid, (0, 0))[0] / 90 for pid in core]))

def mean0(x): return float(np.mean(x)) if x else 0.0

def feats(hist, target, asof, context: bool):
    pts = [g.points or 0 for g in hist]; mins = [g.minutes or 0 for g in hist]
    acc = wsum = 0.0
    for k, p in enumerate(reversed(pts[-20:])):
        w = 0.85 ** k; acc += w * p; wsum += w
    same = [g.points or 0 for g in hist if g.session == target.session]
    posv = [float(target.position == p) for p in POS]
    base = [np.mean(pts[-3:]), np.mean(pts[-10:]), np.mean(pts[-38:]), acc / wsum,
            np.mean(same) if same else np.mean(pts[-38:]),
            np.mean(mins[-3:]) / 90, np.mean(mins[-10:]) / 90,
            float(target.is_home), target.opponent_strength, target.team_strength,
            target.team_strength - target.opponent_strength, *posv]
    if not context: return base
    T, O = target.team, target.opponent
    team_att = mean0(last(scored[T], kos.get(T, []), asof, 6))
    team_conc = mean0(last(conceded[T], kos_c.get(T, []), asof, 6))
    opp_att = mean0(last(scored[O], kos.get(O, []), asof, 6))
    opp_conc = mean0(last(conceded[O], kos_c.get(O, []), asof, 6))
    team_core = core_available(T, asof, hist[-1].player_id)
    opp_core = core_available(O, asof, None)
    ctx = [team_att, team_conc, opp_att, opp_conc, team_core, opp_core]
    # position interactions: clean sheets matter to GKP/DEF, goals to MID/FWD
    inter = [c * pv for c in (team_att, opp_att, opp_conc, opp_core) for pv in posv]
    return base + ctx + inter

def mtm(hist): return statistics.mean((g.minutes or 0) for g in hist[-BACKTRACE:])

def ridge(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ y)
    return lambda Xn: np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ w

season_games = [g for g in games if g.session == SEASON]
rows = []
for cgw in CUTOFF_GWS:
    cut = min(g.kickoff for g in season_games if g.gw == cgw)
    preds = {}
    for name, ctx in [("base", False), ("context", True)]:
        Xtr, ytr = [], []
        for pid, gs in by_player.items():
            past = [g for g in gs if g.kickoff < cut]
            for i in range(BACKTRACE, len(past)):
                if mtm(past[:i]) >= MIN_MTM:
                    Xtr.append(feats(past[:i], past[i], past[i].kickoff, ctx)); ytr.append(past[i].points or 0)
        preds[name] = ridge(np.array(Xtr, float), np.array(ytr, float))
    for pid, gs in by_player.items():
        past = [g for g in gs if g.kickoff < cut]
        fut = [g for g in gs if g.kickoff >= cut][:LOOKAHEAD]
        if len(past) < BACKTRACE + 1 or len(fut) < LOOKAHEAD or mtm(past) < MIN_MTM: continue
        r = dict(cutoff=cgw, pos=past[-1].position, actual=sum(g.points or 0 for g in fut))
        for name, ctx in [("base", False), ("context", True)]:
            r[name] = float(preds[name](np.array([feats(past, f, cut, ctx) for f in fut], float)).sum())
        rows.append(r)
    print(f"GW{cgw}: {sum(r['cutoff']==cgw for r in rows)} players", file=sys.stderr, flush=True)

A = np.array([r["actual"] for r in rows]); cut = np.array([r["cutoff"] for r in rows])
pos = np.array([r["pos"] for r in rows])
def rank(x): return np.argsort(np.argsort(x))
stats = {}
for m in ["base", "context"]:
    P = np.array([r[m] for r in rows]); sp, pick, orc, bas = [], [], [], []
    for c in sorted(set(cut)):
        i = cut == c; sp.append(np.corrcoef(rank(P[i]), rank(A[i]))[0, 1])
        for p, k in SQUAD.items():
            j = np.where(i & (pos == p))[0]
            if len(j) < k: continue
            pick.append(A[j[np.argsort(-P[j])[:k]]].mean()); orc.append(np.sort(A[j])[-k:].mean()); bas.append(A[j].mean())
    pick, orc, bas = map(np.array, (pick, orc, bas))
    stats[m] = dict(se=(P - A) ** 2, sp=np.array(sp), pick=pick)
    print(f"{m:8s} rmse3 {np.sqrt(((P-A)**2).mean()):.2f}  spearman3 {np.mean(sp):.3f}  pts/pick {pick.mean():.2f}  capture {(pick-bas).sum()/(orc-bas).sum()*100:.1f}%")
d = stats["context"]; b = stats["base"]
per = np.array([(d["se"] - b["se"])[cut == c].mean() for c in sorted(set(cut))])
dsp, dp = d["sp"] - b["sp"], d["pick"] - b["pick"]
print(f"context - base: dMSE3 {per.mean():+.2f} (SE {per.std(ddof=1)/np.sqrt(len(per)):.2f}), d spearman {dsp.mean():+.3f} (SE {dsp.std(ddof=1)/np.sqrt(len(dsp)):.3f}), d pts/pick {dp.mean():+.2f} (SE {dp.std(ddof=1)/np.sqrt(len(dp)):.2f})")
for p in POS:
    i = pos == p
    print(f"  {p}: rmse3 base {np.sqrt(b['se'][i].mean()):.2f} context {np.sqrt(d['se'][i].mean()):.2f}")
