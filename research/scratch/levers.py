
import json, pathlib, collections, numpy as np
here = pathlib.Path(__file__).parent
rows = json.loads((here / "rows.json").read_text())["rows"]

# 1) luck vs skill over a season: XI + captain = 12 effective player-games per GW, captain variance x4
a1 = np.array([r["actual"][0] for r in rows], float)
sigma = a1.std()
var_gw = 10 * sigma**2 + 4 * sigma**2  # 10 non-captains + captain counted 2x (variance 4x); independence assumed
luck_sd = np.sqrt(38 * var_gw)
e = 1.33 / 3  # measured pts/pick per 3 fixtures, ridge vs current model -> per player-game
edge = 38 * 12 * e
print(f"per player-game sd {sigma:.2f}; season luck sd {luck_sd:.0f} pts; edge of +{e:.3f} pts/player-game = {edge:.0f} pts/season = {edge/luck_sd:.1f} luck-sd")
print(f"edge per player-game for 2 luck-sd over a season: {2*luck_sd/(38*12):.3f} pts ({2*luck_sd/(38*12)/sigma*100:.1f}% of one game's sd)")
r1 = np.corrcoef([r["pooled_mse"][0] for r in rows], a1)[0, 1]
print(f"per-game Pearson of ridge model {r1:.3f} -> explains {r1**2*100:.1f}% of one game's variance")

# 2) captaincy: among the model's top-11 by next-fixture xP, captain = its top pick
by_cut = collections.defaultdict(list)
for r in rows: by_cut[r["cutoff"]].append(r)
for model in ["pooled_mse", "current"]:
    cap, orc = [], []
    for c, rs in by_cut.items():
        xi = sorted(rs, key=lambda r: -r[model][0])[:11]
        pts = np.array([r["actual"][0] for r in xi], float)
        cap.append(pts[0] - pts.mean()); orc.append(pts.max() - pts.mean())
    cap, orc = np.array(cap), np.array(orc)
    print(f"captain ({model}): +{cap.mean():.2f} pts/GW vs random XI captain (SE {cap.std(ddof=1)/np.sqrt(len(cap)):.2f}) = {cap.mean()*38:.0f} pts/season; hindsight-best captain +{orc.mean():.2f}/GW = {orc.mean()*38:.0f}/season")

# 3) doubles and blanks: fixtures per team per GW
games = json.loads((pathlib.Path.home() / ".cache/lazyfpl/games.json").read_text())["games"]
for season, upcoming in [("2023-24", False), ("2024-25", False), ("2024-25", True)]:
    tg = collections.defaultdict(set)
    teams = set()
    for g in games:
        if g["session"] == season and g["upcoming"] == upcoming:
            tg[(g["team"], g["gw"])].add(g["kickoff"]); teams.add(g["team"])
    gws = sorted({gw for _, gw in tg})
    dbl = sum(1 for k, v in tg.items() if len(v) >= 2)
    blank = sum(1 for t in teams for gw in gws if (t, gw) not in tg)
    gw_dbl = len({gw for (t, gw), v in tg.items() if len(v) >= 2})
    gw_blank = len({gw for t in teams for gw in gws if (t, gw) not in tg})
    label = "live upcoming" if upcoming else season
    print(f"{label}: GW {gws[0]}-{gws[-1]}, {len(teams)} teams: {dbl} team-doubles in {gw_dbl} GWs, {blank} team-blanks in {gw_blank} GWs")

# 4) 'next 3 fixtures' vs 'next 3 GWs' in the live upcoming data
per = collections.defaultdict(list)
for g in games:
    if g["upcoming"]: per[g["player_id"]].append((g["kickoff"], g["gw"]))
span = collections.Counter()
for pid, fx in per.items():
    fx.sort(); first = fx[0][1]
    n3gw = sum(1 for _, gw in fx if gw < first + 3)
    span[n3gw] += 1
print("live: fixtures inside the next 3 GWs per player:", dict(sorted(span.items())))
