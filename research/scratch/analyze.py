
import json, pathlib, collections, numpy as np
d = json.loads(pathlib.Path(__file__).with_name("rows.json").read_text())
rows = d["rows"]
SQUAD = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
models = ["current", "last3", "last10", "pooled_mse", "pooled_huber", "pooled_mae", "pooled_poisson"]
A1 = np.array([r["actual"][0] for r in rows]); A3 = np.array([sum(r["actual"]) for r in rows])
cut = np.array([r["cutoff"] for r in rows])
print(f"{len(rows)} player-cutoffs, {len(set(cut))} cutoffs, mean actual 3-fixture pts {A3.mean():.2f}")
print("model           rmse1  mae1  bias1 | rmse3  bias3 | spearman3 | squad pts/pick  capture%")
def rank(x): return np.argsort(np.argsort(x))
res = {}
for m in models:
    P1 = np.array([r[m][0] for r in rows]); P3 = np.array([sum(r[m]) for r in rows])
    sp, pick, orc, base = [], [], [], []
    for c in sorted(set(cut)):
        i = cut == c
        sp.append(np.corrcoef(rank(P3[i]), rank(A3[i]))[0, 1])
        for pos, k in SQUAD.items():
            j = np.where(i & np.array([r["pos"] == pos for r in rows]))[0]
            if len(j) < k: continue
            pick.append(A3[j[np.argsort(-P3[j])[:k]]].mean())
            orc.append(np.sort(A3[j])[-k:].mean()); base.append(A3[j].mean())
    pick, orc, base = map(np.array, (pick, orc, base))
    cap = (pick - base).sum() / (orc - base).sum() * 100
    res[m] = dict(se3=(P3 - A3) ** 2, pick=pick, sp=np.array(sp))
    print(f"{m:15s} {np.sqrt(((P1-A1)**2).mean()):5.2f} {np.abs(P1-A1).mean():5.2f} {(P1-A1).mean():+5.2f} | "
          f"{np.sqrt(((P3-A3)**2).mean()):5.2f} {(P3-A3).mean():+5.2f} | {np.mean(sp):9.3f} | {pick.mean():14.2f} {cap:8.1f}")
# paired, clustered by cutoff: pooled_mse minus current
for a, b in [("pooled_mse", "current"), ("last10", "current"), ("pooled_mse", "last10"), ("pooled_huber", "pooled_mse"), ("pooled_mae", "pooled_mse")]:
    dse = res[a]["se3"] - res[b]["se3"]
    per = np.array([dse[cut == c].mean() for c in sorted(set(cut))])
    dp = res[a]["pick"] - res[b]["pick"]; dsp = res[a]["sp"] - res[b]["sp"]
    print(f"{a} - {b}: dMSE3 {per.mean():+.2f} (cluster SE {per.std(ddof=1)/np.sqrt(len(per)):.2f}), "
          f"d spearman {dsp.mean():+.3f} (SE {dsp.std(ddof=1)/np.sqrt(len(dsp)):.3f}), d pts/pick {dp.mean():+.2f} (SE {dp.std(ddof=1)/np.sqrt(len(dp)):.2f})")
e = np.array(d["insample_err"])
cur1 = np.array([r["current"][0] for r in rows])
print(f"current model: in-sample RMSE (what backeval shows) {np.sqrt((e**2).mean()):.2f} vs out-of-sample next-fixture RMSE {np.sqrt(((cur1-A1)**2).mean()):.2f}")
print(f"current model prediction spread: sd of 1-fixture xP {cur1.std():.2f} vs pooled_mse {np.std([r['pooled_mse'][0] for r in rows]):.2f}, actual sd {A1.std():.2f}")
print("pooled_mse standardized weights:", {n: round(w, 2) for n, w in zip(["bias"] + d["feat_names"], d["pooled_w"]["mse"])})
