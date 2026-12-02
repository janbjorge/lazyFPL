"""
Reference, not a rung (no adoption decision, no spec freeze needed): lazyFPL's production per-player tinygrad MLP,
scored on the ladder's population and metrics. Written 2026-12-01 by the reference builder for the headline comparison.

Must run at commit 10a98a4 (parent of 318a375): it imports the deleted adapters.tinygrad_regressor.

Production code is imported and called, not reimplemented:
  lazyfpl.application.usecases.train (MIN_MTM filter, epochs 5, lr 0.01, upsample 16, batch_size 16, its own error
  handling), usecases._predictor, adapters.tinygrad_regressor.TinygradRegressor, domain.prediction.Featurizer.from_games
  and domain.prediction.expected_points; backtrace 3 (lazyfpl/conf.py default).
Data as production would hold it at each cutoff (lazyfpl/application/populate.py):
  - played Games: rows that kicked off before the deadline, seasons in lazyfpl's SESSIONS (2021-22 on), players whose code
    is registered in the cutoff season (players_raw, as populate keeps only bootstrap elements); opponent_strength is
    teams.csv strength of that season, as populate stores it (a feature the ladder bans as an end-of-season snapshot).
  - upcoming Games: the player's fixtures in the target GWs of the harness rows (team of the last row before the
    deadline), points and minutes None.
  - the Featurizer is fitted on every such played Game plus the upcoming ones, as load_players does on repo.games().
Mapping: expected_points rolls out over every upcoming fixture given (lookahead = their count); the per-fixture outputs are
  summed within each GW. Players with no model (MIN_MTM filter, too few rows, not registered, no 2021-22+ row) get no xP,
  as in production: scored as 0, and the metrics are also reported on the rows production predicts.
Cutoffs: every 3rd dev cutoff (cuts[::3]); B0 and the ladder best (results/r2.json "winner", R2 V1) run through
  Harness.run on exactly those cutoffs and rows. DM: R2-V1 vs MLP (small p: V1 better), and MLP vs B0.
Run: uv run --no-project --python 3.13 --with numpy --with tinygrad --with pydantic --with pydantic-settings \\
       python -I research/harness/ref_mlp.py [workers] [n_cutoffs]   (n_cutoffs: smoke test, writes no results)
"""

from __future__ import annotations

import collections
import concurrent.futures
import datetime
import json
import logging
import multiprocessing
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import numpy as np  # noqa: E402

import minutes  # noqa: E402,F401  registers mn_* (R2 V1 features)
from data import POSITIONS, SEASONS, Data  # noqa: E402
from evaluate import (RESULTS, YARDSTICKS, Harness, cutoffs, dm, metrics, print_table, report_metrics,  # noqa: E402
                      write_results)

BACKTRACE = 3  # lazyfpl/conf.py default (FPL_BACKTRACE)
FIRST_SEASON = SEASONS.index("2021-22")  # lazyfpl SESSIONS: populate cannot store older games
_W: dict = {}  # per worker process: data, regressor, Game cache, log counts


class _Count(logging.Handler):
    def emit(self, record):
        _W["log"][record.msg] += 1


class _Repo:
    """The two Repository methods train and _predictor use; models kept in memory."""

    def __init__(self) -> None:
        self.models: dict[int, bytes] = {}

    def save_model(self, player_id: int, model: bytes) -> None:
        self.models[player_id] = model

    def load_model(self, player_id: int) -> bytes | None:
        return self.models.get(player_id)


def _init() -> None:
    from lazyfpl.adapters.tinygrad_regressor import TinygradRegressor

    _W.update(d=Data(), reg=TinygradRegressor(), games={}, log=collections.Counter())
    lg = logging.getLogger("lazyfpl.application.usecases")
    lg.setLevel(logging.DEBUG)
    lg.addHandler(_Count())
    lg.propagate = False


def _game(i: int):
    """Row i of Data.r as the played Game populate would store."""
    from lazyfpl.domain.models import Game

    g = _W["games"].get(i)
    if g is None:
        d, r = _W["d"], _W["d"].r
        s, team, opp, code = int(r["season"][i]), int(r["team"][i]), int(r["opp"][i]), int(r["code"][i])
        g = _W["games"][i] = Game(
            gw=int(r["gw"][i]), is_home=bool(r["home"][i]),
            kickoff=datetime.datetime.fromtimestamp(float(r["kickoff"][i]), datetime.UTC),
            minutes=int(r["minutes"][i]), news="", opponent=str(opp), opponent_short=str(opp),
            opponent_strength=int(d.strength[(s, opp)]), player_id=code, player_code=code, player=str(code),
            points=int(r["total_points"][i]), position=POSITIONS[int(r["pos"][i])], selected=int(r["selected"][i]),
            session=SEASONS[s], team=str(team), team_short=str(team), team_strength=int(d.strength[(s, team)]),
            upcoming=False, webname=str(code))
    return g


def predict_cut(task):
    """One cutoff: production's train and expected_points for the eval players. Returns {E row: xP} and counts."""
    from tinygrad import Device, Tensor

    from lazyfpl.application import usecases
    from lazyfpl.domain import prediction
    from lazyfpl.domain.models import Game, Player

    ci, (si, _, T, _), rows = task
    t0 = time.time()
    Tensor.manual_seed(ci)  # weight init; batch order is production's unseeded np.random.default_rng()
    d, r = _W["d"], _W["d"].r
    _W["log"].clear()
    live = np.array(sorted(c for s, c in d.pos_of if s == si))  # registered in the cutoff season
    hist = (r["kickoff"] < T) & (r["season"] >= FIRST_SEASON) & np.isin(r["code"], live)
    kick = {(int(s), int(f)): float(k) for s, f, k in zip(d.m["season"], d.m["fixture"], d.m["kickoff"])}
    by_p = collections.defaultdict(list)
    for erow, p, gw, team in rows:
        by_p[p].append((erow, gw, team))
    players, upcoming_all, erow_of, counts = [], [], {}, collections.Counter()
    for p, prow in by_p.items():
        idx = [i for i in range(d.start[p], d.end[p]) if hist[i]]
        if not idx:
            counts["no_played_game_2021_22_on_or_not_registered"] += 1
            continue
        code = int(d.codes[p])
        played = [_game(i) for i in idx]
        assert all(g.kickoff.timestamp() < T for g in played)
        upcoming = []
        for erow, gw, team in prow:
            erow_of[(code, gw)] = erow
            for opp, home, fid in d.team_gw[(si, gw, team)]:
                upcoming.append(Game(
                    gw=gw, is_home=bool(home), kickoff=datetime.datetime.fromtimestamp(kick[(si, fid)], datetime.UTC),
                    minutes=None, news="", opponent=str(opp), opponent_short=str(opp),
                    opponent_strength=int(d.strength[(si, opp)]), player_id=code, player_code=code, player=str(code),
                    points=None, position=POSITIONS[d.pos_of[(si, code)]], selected=-1, session=SEASONS[si],
                    team=str(team), team_short=str(team), team_strength=int(d.strength[(si, team)]), upcoming=True,
                    webname=str(code)))
        upcoming_all += upcoming
        players.append(Player(id=code, code=code, fixtures=played + upcoming, name=str(code), news="",
                              position=upcoming[0].position, price=0, selected=played[-1].selected,
                              team=upcoming[0].team, team_short=upcoming[0].team_short, webname=str(code), xP=None))
    featurize = prediction.Featurizer.from_games([_game(i) for i in np.flatnonzero(hist)] + upcoming_all)
    repo = _Repo()
    t1 = time.time()
    usecases.train(players, repo, _W["reg"], featurize, backtrace=BACKTRACE)
    t2 = time.time()
    out = {}
    for player in players:
        up = sorted((f for f in player.fixtures if f.upcoming), key=lambda x: x.kickoff)
        try:  # usecases.with_xp, keeping the per-fixture outputs
            expected = prediction.expected_points(player, usecases._predictor(repo, _W["reg"], player), featurize,
                                                  len(up), BACKTRACE)
        except ValueError:
            continue
        counts["predicted_players"] += 1
        for g, x in zip(up, expected, strict=True):
            e = erow_of[(player.id, g.gw)]
            out[e] = out.get(e, 0.0) + x
    counts.update(players=len(players), mtm_ge_60=sum(p.mtm(BACKTRACE) >= usecases.MIN_MTM for p in players),
                  trained=len(repo.models), **{f"log: {k}": v for k, v in _W["log"].items()})
    return ci, out, dict(counts), {"build_s": t1 - t0, "train_s": t2 - t1, "predict_s": time.time() - t2,
                                   "device": Device.DEFAULT, "teams": len(featurize.teams), "featurizer_points": [featurize.points.mean,
                                                                                         featurize.points.std]}


def main() -> None:
    t0 = time.time()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    h = Harness()
    cuts = cutoffs(h.d, "dev")[::3]
    smoke = len(sys.argv) > 2
    if smoke:
        cuts = cuts[: int(sys.argv[2])]
    E = h.eval_rows(cuts)
    tasks = [(ci, c, [(int(e), int(E["p"][e]), int(E["gw"][e]), int(E["team"][e])) for e in np.flatnonzero(E["cut"] == ci)])
             for ci, c in enumerate(cuts)]
    pred = np.zeros(len(E["y"]))
    has = np.zeros(len(E["y"]), bool)
    per_cut, counts = {}, collections.Counter()
    t1 = time.time()
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init) as ex:
        for ci, out, cnt, info in ex.map(predict_cut, tasks):
            e = np.fromiter(out, int, len(out))
            pred[e] = np.fromiter(out.values(), float, len(out))
            has[e] = True
            counts.update(cnt)
            per_cut[ci] = {"cutoff": [SEASONS[cuts[ci][0]], cuts[ci][1]], **cnt, **info,
                           "rows": int((E["cut"] == ci).sum()), "rows_predicted": len(out)}
            print(f"cut {ci} {per_cut[ci]['cutoff']} players {cnt['players']} trained {cnt['trained']} "
                  f"rows {per_cut[ci]['rows']}/{len(out)} build {info['build_s']:.1f}s train {info['train_s']:.1f}s "
                  f"pred {info['predict_s']:.1f}s", flush=True)
    mlp_s = time.time() - t1
    v1 = json.loads((RESULTS / "r2.json").read_text())["winner"]
    specs = {"B0": {"features": ["pts_last10"], "learner": "last10"}, f"R2-{v1['name']}": v1["spec"]}
    P = {"MLP": pred, **{name: h.run(spec, E)["pred"] for name, spec in specs.items()}}
    M = {name: report_metrics(E, p) for name, p in P.items()}
    sub = {}
    for name, p in P.items():
        m = metrics(E, p, has)
        reg = metrics(E, p, has & E["regular"])
        m["regulars"] = {"rows": reg["rows"], "mse": reg["mse"], "spearman3": reg["spearman3"]}
        sub[name] = m
    v1n = f"R2-{v1['name']}"
    tests = {f"{v1n}_vs_MLP": dm(E, P["MLP"], P[v1n]), f"{v1n}_vs_MLP_predicted_subset": dm(E, P["MLP"], P[v1n], has),
             "MLP_vs_B0": dm(E, P["B0"], P["MLP"]), "MLP_vs_B0_predicted_subset": dm(E, P["B0"], P["MLP"], has)}
    share = {"rows": int(len(has)), "rows_predicted": int(has.sum()), "share": float(has.mean()),
             "share_regulars": float(has[E["regular"]].mean()), "share_h1": float(has[E["h"] == 1].mean())}
    runtime = time.time() - t0
    payload = {"reference": "production per-player tinygrad MLP (not a rung)", "runtime_s": runtime,
               "mlp_wall_s": mlp_s, "workers": workers, "cutoffs": [[SEASONS[c[0]], c[1]] for c in cuts],
               "n_cutoffs": len(cuts), "eval_rows": int(len(E["y"])), "specs": specs, "predicted_share": share,
               "counts": dict(counts), "per_cutoff": per_cut, "metrics_all_rows_unpredicted_as_0": M,
               "metrics_predicted_subset": sub, "dm": tests, "yardsticks": YARDSTICKS}
    print(f"cutoffs {len(cuts)}, eval rows {len(E['y'])}, predicted {share}")
    print(f"counts {dict(counts)}")
    print("all rows (no xP scored as 0):")
    print_table(M)
    print("rows production predicts:")
    print_table(sub)
    for name, m in [*M.items(), *(("sub " + k, v) for k, v in sub.items())]:
        print(f"{name}: rows {m['rows']} pearson_h1 {m['pearson_h1']:.4f} mean_pred {m['mean_pred']:.3f} mean_actual "
              f"{m['mean_actual']:.3f} slope {m['calibration_slope_h1']} rmse_cat {m['rmse_category_h1']}")
    for k, r in tests.items():
        print(f"DM {k}: dMSE {r['mean_diff']:+.4f} SE {r['se']:.4f} stat {r['stat']:.2f} p {r['p_one_sided']:.3g} "
              f"cutoffs {r['n_cutoffs']}")
    if not smoke:
        print(f"-> {write_results('ref_mlp', payload)}")
    print(f"runtime {runtime:.1f}s (MLP {mlp_s:.1f}s, {workers} workers)")


if __name__ == "__main__":
    main()
