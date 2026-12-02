
import csv, collections, pathlib
import numpy as np
root = pathlib.Path(__file__).parent / "vaastav"
for season in ["2022-23", "2023-24", "2024-25", "2025-26"]:
    with open(root / season / "merged_gw.csv", encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by = collections.defaultdict(list)
    for r in rows: by[r["element"]].append((r["kickoff_time"], float(r["xP"]), float(r["total_points"]), int(r["minutes"])))
    xp, now, prev4 = [], [], []
    for v in by.values():
        v.sort()
        for i in range(4, len(v)):
            if v[i][3] > 0 and all(x[3] > 0 for x in v[i-4:i]):  # played this and the previous 4
                xp.append(v[i][1]); now.append(v[i][2]); prev4.append(np.mean([x[2] for x in v[i-4:i]]))
    xp, now, prev4 = map(np.array, (xp, now, prev4))
    c = lambda a, b: np.corrcoef(a, b)[0, 1]
    q = np.quantile(prev4, np.linspace(0, 1, 6)); b = np.clip(np.searchsorted(q, prev4, side="right") - 1, 0, 4)
    gaps = []
    for k in range(5):
        i = b == k; hi, lo = i & (now >= 10), i & (now <= 2)
        if hi.sum() >= 10 and lo.sum() >= 10: gaps.append((k, xp[hi].mean() - xp[lo].mean(), prev4[hi].mean() - prev4[lo].mean(), hi.sum()))
    print(f"{season} (played rows, n={len(now)}): corr(xP, this) {c(xp, now):.3f} vs corr(prev4, this) {c(prev4, now):.3f}; RMSE xP {np.sqrt(((xp-now)**2).mean()):.2f} vs prev4 {np.sqrt(((prev4-now)**2).mean()):.2f}")
    for k, g, gp, n in gaps:
        print(f"   form quintile {k+1}: xP of haulers (>=10) minus blankers (<=2) = {g:+.2f} (form gap {gp:+.2f}, haulers n={n})")
