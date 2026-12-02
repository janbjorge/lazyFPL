
"""Walk-forward evaluation of the xP model against baselines. Scratch, not shipped.
Must run at commit 10a98a4 (parent of 318a375): it imports the deleted adapters.tinygrad_regressor."""
from __future__ import annotations
import collections, dataclasses, json, math, pathlib, statistics, sys, time
import numpy as np
from lazyfpl.domain import prediction
from lazyfpl.domain.models import Game, Player
from lazyfpl.adapters.tinygrad_regressor import TinygradRegressor

BACKTRACE, LOOKAHEAD, MIN_MTM = 3, 3, 60.0
CUTOFF_GWS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [14, 18, 22, 26, 30, 34]
SEASON = "2024-25"
POS = ["GKP", "DEF", "MID", "FWD"]
SQUAD = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}

raw = json.loads((pathlib.Path.home() / ".cache/lazyfpl/games.json").read_text())
games = [Game.model_validate(g) for g in raw["games"] if not g["upcoming"]]
by_player = collections.defaultdict(list)
for g in games:
    by_player[g.player_id].append(g)
for v in by_player.values():
    v.sort(key=lambda g: g.kickoff)

# ---------- pooled feature rows: features from a player's games before the target ----------
def feats(hist: list[Game], target: Game) -> list[float]:
    pts = [g.points or 0 for g in hist]
    mins = [g.minutes or 0 for g in hist]
    same = [g.points or 0 for g in hist if g.session == target.session]
    ew, wsum, acc = 0.0, 0.0, 0.0
    for k, p in enumerate(reversed(pts[-20:])):
        w = 0.85 ** k; acc += w * p; wsum += w
    return [
        np.mean(pts[-3:]), np.mean(pts[-10:]), np.mean(pts[-38:]), acc / wsum,
        np.mean(same) if same else np.mean(pts[-38:]),
        np.mean(mins[-3:]) / 90, np.mean(mins[-10:]) / 90,
        float(target.is_home), target.opponent_strength, target.team_strength,
        target.team_strength - target.opponent_strength,
        *[float(target.position == p) for p in POS],
    ]
FEAT_NAMES = ["pts3","pts10","pts38","ewma","season","min3","min10","home","opp_str","team_str","str_diff",*POS]

def mtm(hist): return statistics.mean((g.minutes or 0) for g in hist[-BACKTRACE:])

# ---------- pooled models ----------
def fit_linear(X, y, loss: str, iters=4000):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    if loss == "mse":
        w = np.linalg.solve(Z.T @ Z + 1.0 * np.eye(Z.shape[1]), Z.T @ y)
    else:  # Adam on mean loss
        w = np.zeros(Z.shape[1]); w[0] = np.median(y) if loss == "mae" else y.mean()
        m = v = np.zeros_like(w); lr = 0.05
        for t in range(1, iters + 1):
            r = Z @ w - y
            if loss == "mae": g = np.sign(r)
            elif loss == "huber": g = np.clip(r, -2.0, 2.0)
            elif loss == "poisson":  # log link on y shifted >= 0
                mu_ = np.exp(np.clip(Z @ w, -10, 10)); g = mu_ - (y + 4)
            grad = Z.T @ g / len(y)
            m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad**2
            w = w - lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    def pred(Xn):
        Zn = np.c_[np.ones(len(Xn)), (Xn - mu) / sd]
        return np.exp(np.clip(Zn @ w, -10, 10)) - 4 if loss == "poisson" else Zn @ w
    pred.w = w
    return pred

# ---------- evaluation ----------
rows = []  # one per (cutoff, player): predictions and realized
insample = []
reg = TinygradRegressor()
season_games = [g for g in games if g.session == SEASON]
for cgw in CUTOFF_GWS:
    t0 = time.time()
    cut = min(g.kickoff for g in season_games if g.gw == cgw)
    hist_all = [g for g in games if g.kickoff < cut]
    featurize = prediction.Featurizer.from_games(hist_all)
    # pooled training rows: every past (player, game) with >= BACKTRACE prior games
    Xtr, ytr = [], []
    for pid, gs in by_player.items():
        past = [g for g in gs if g.kickoff < cut]
        for i in range(BACKTRACE, len(past)):
            if mtm(past[:i]) >= MIN_MTM:  # same population the decision uses
                Xtr.append(feats(past[:i], past[i])); ytr.append(past[i].points or 0)
    Xtr, ytr = np.array(Xtr, float), np.array(ytr, float)
    pooled = {l: fit_linear(Xtr, ytr, l) for l in ["mse", "mae", "huber", "poisson"]}
    n = 0
    for pid, gs in by_player.items():
        past = [g for g in gs if g.kickoff < cut]
        fut = [g for g in gs if g.kickoff >= cut][:LOOKAHEAD]
        if len(past) < BACKTRACE + 1 or len(fut) < LOOKAHEAD or mtm(past) < MIN_MTM:
            continue
        actual = [float(g.points or 0) for g in fut]
        upcoming = [g.model_copy(update={"upcoming": True, "points": None, "minutes": None}) for g in fut]
        player = Player(id=pid, fixtures=past + upcoming, name=gs[-1].player, news="",
                        position=gs[-1].position, price=0, selected=0, team=fut[0].team,
                        team_short=fut[0].team_short, webname=gs[-1].webname, xP=None)
        # current model, exactly as usecases.train / with_xp
        try:
            x, y = zip(*prediction.samples(player.fixtures, featurize, 16, BACKTRACE))
            model = reg.fit(x, y, epochs=5, lr=0.01, batch_size=16)
        except (IndexError, ValueError):
            continue
        predict = reg.predictor(model)
        cur = prediction.expected_points(player, predict, featurize, LOOKAHEAD, BACKTRACE)
        # what fpl update's backeval reports: last 10 played games, in-sample
        bt = prediction.backtest(player, predict, featurize, BACKTRACE)
        insample += [(o.predicted - o.target) for o in bt]
        pts = [g.points or 0 for g in past]
        Xf = np.array([feats(past, f) for f in fut])
        r = dict(cutoff=cgw, pid=pid, pos=player.position, actual=actual,
                 current=cur,
                 last3=[np.mean(pts[-3:])] * 3, last10=[np.mean(pts[-10:])] * 3,
                 **{f"pooled_{l}": list(p(Xf)) for l, p in pooled.items()})
        rows.append(r); n += 1
    print(f"cutoff GW{cgw}: {n} players, {len(ytr)} pooled rows, {time.time()-t0:.0f}s", flush=True)

out = pathlib.Path(__file__).with_name("rows.json")
out.write_text(json.dumps({"rows": rows, "insample_err": insample,
    "pooled_w": {l: list(map(float, p.w)) for l, p in pooled.items()}, "feat_names": FEAT_NAMES}, default=float))
print("wrote", out)
