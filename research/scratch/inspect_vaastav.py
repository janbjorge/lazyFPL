
"""Columns per season, and whether vaastav's xP is a pre-match forecast. Reads untrusted CSVs as data only."""
import csv, collections, pathlib, sys
import numpy as np
root = pathlib.Path(__file__).parent / "vaastav"
cols_by = {}
for sdir in sorted(p for p in root.iterdir() if p.is_dir()):
    with open(sdir / "merged_gw.csv", encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))
    cols = list(rows[0].keys()); cols_by[sdir.name] = set(cols)
    gws = sorted({int(r.get("GW") or r.get("round") or 0) for r in rows})
    print(f"{sdir.name}: {len(rows)} rows, GW {gws[0]}-{gws[-1]}, {len(cols)} cols")
    if "xP" not in cols: print("   no xP column"); continue
    # per player, by kickoff: xP vs this match's points, previous match's points, and mean of previous 4
    by = collections.defaultdict(list)
    for r in rows:
        try: by[r["element"]].append((r["kickoff_time"], float(r["xP"]), float(r["total_points"]), int(r["minutes"])))
        except (ValueError, KeyError): pass
    xp, now, prev, prev4, mins = [], [], [], [], []
    for v in by.values():
        v.sort()
        for i in range(4, len(v)):
            xp.append(v[i][1]); now.append(v[i][2]); prev.append(v[i-1][2]); prev4.append(np.mean([x[2] for x in v[i-4:i]])); mins.append(v[i][3])
    xp, now, prev, prev4, mins = map(np.array, (xp, now, prev, prev4, mins))
    c = lambda a, b: np.corrcoef(a, b)[0, 1]
    played = mins > 0
    print(f"   corr(xP, this match pts) {c(xp, now):.3f} | corr(xP, prev match pts) {c(xp, prev):.3f} | corr(xP, mean prev 4) {c(xp, prev4):.3f} | corr(mean prev 4, this match) {c(prev4, now):.3f}")
    print(f"   0-minute rows: mean xP {xp[~played].mean():.2f}, share with xP>0 {(xp[~played] > 0).mean():.2f} (n={(~played).sum()}); played rows mean xP {xp[played].mean():.2f}, mean pts {now[played].mean():.2f}")
    print(f"   RMSE this match: xP {np.sqrt(((xp-now)**2).mean()):.3f} vs mean-prev-4 {np.sqrt(((prev4-now)**2).mean()):.3f}")
common = set.intersection(*cols_by.values())
print("\ncolumns in every season:", sorted(common))
for s, cs in cols_by.items():
    extra = sorted(cs - common)
    if extra: print(f"only some seasons ({s}):", extra)
