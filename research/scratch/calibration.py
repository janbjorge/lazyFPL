
import json, pathlib, numpy as np
rows = json.loads((pathlib.Path(__file__).parent / "rows.json").read_text())["rows"]
a = np.array([r["actual"][0] for r in rows], float)
for m in ["pooled_mse", "current"]:
    p = np.array([r[m][0] for r in rows], float)
    edges = np.quantile(p, np.linspace(0, 1, 11)); idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
    print(f"{m}: next-fixture calibration by xP decile (mean xP -> mean actual, n)")
    for d in range(10):
        i = idx == d; print(f"  d{d+1}: {p[i].mean():5.2f} -> {a[i].mean():5.2f}  (n={i.sum()}, SE {a[i].std(ddof=1)/np.sqrt(i.sum()):.2f})")
    cuts = sorted({r["cutoff"] for r in rows})
    top = [max((r for r in rows if r["cutoff"] == c), key=lambda r: r[m][0]) for c in cuts]
    tp, ta = np.array([t[m][0] for t in top]), np.array([t["actual"][0] for t in top])
    print(f"  top-1 xP per GW (captain pick): mean xP {tp.mean():.2f} -> mean actual {ta.mean():.2f} (SE {ta.std(ddof=1)/np.sqrt(len(ta)):.2f}, n={len(ta)})")
