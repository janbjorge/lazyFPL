
"""How correlated are players' points within a match? Residual = points - player's season mean. Scratch."""
import json, pathlib, collections, itertools, numpy as np
games = [g for g in json.loads((pathlib.Path.home() / ".cache/lazyfpl/games.json").read_text())["games"] if not g["upcoming"]]
season_mean = collections.defaultdict(list)
for g in games: season_mean[(g["player_id"], g["session"])].append(g["points"] or 0)
season_mean = {k: np.mean(v) for k, v in season_mean.items()}
match = collections.defaultdict(list)  # (kickoff, team) -> [(pos, resid)]
for g in games:
    if (g["minutes"] or 0) >= 60:
        match[(g["kickoff"], g["team"], g["opponent"])].append((g["position"], (g["points"] or 0) - season_mean[(g["player_id"], g["session"])]))
order = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}
same, opp = collections.defaultdict(list), collections.defaultdict(list)
for (ko, team, oppo), ps in match.items():
    for (pa, ra), (pb, rb) in itertools.combinations(ps, 2):
        key = tuple(sorted((pa, pb), key=order.get)); same[key].append((ra, rb))
    for (pa, ra) in ps:
        for (pb, rb) in match.get((ko, oppo, team), []):
            opp[(pa, pb)].append((ra, rb))
def corr(pairs):
    x = np.array(pairs); r = np.corrcoef(x[:, 0], x[:, 1])[0, 1]; return r, len(x)
print("same team, same match (60+ min both):")
for k in sorted(same, key=lambda k: (order[k[0]], order[k[1]])):
    r, n = corr(same[k]); print(f"  {k[0]}-{k[1]}: r {r:+.3f} (n={n})")
print("attacker vs opposing defence:")
for k in [("MID", "DEF"), ("FWD", "DEF"), ("FWD", "GKP"), ("MID", "GKP")]:
    r, n = corr(opp[k]); print(f"  {k[0]} vs opp {k[1]}: r {r:+.3f} (n={n})")
# variance effect: two same-team attackers vs two from different teams, per-game sd of the pair sum
x = np.array(same[("MID", "FWD")]); s = x.std(0)
r_mf = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
print(f"MID+FWD same team: sd of pair sum {np.sqrt(s[0]**2 + s[1]**2 + 2*r_mf*s[0]*s[1]):.2f} vs {np.sqrt(s[0]**2 + s[1]**2):.2f} if independent")
