"""Napkin: how reachable is the 'max score' of a gameweek? Exploratory, dev cutoffs only (2022-23 to 2024-25).

Per gameweek (h = 1): the hindsight-best XI against the frozen model's XI by xP. Legal formations only
(1 GKP, 3-5 DEF, 2-5 MID, 1-3 FWD); captain doubled (hindsight: the best scorer; model: the top xP).
shortcut: no budget, no 3-per-team rule and no bench, so both XIs are upper bounds; add them for a real squad.
Run: uv run --no-project --with numpy python -I research/scratch/max_score.py
"""

from __future__ import annotations

import json
import pathlib
import sys
from statistics import NormalDist

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import reeval as R  # noqa: E402

FORMATIONS = [(d, m, f) for d in range(3, 6) for m in range(2, 6) for f in range(1, 4) if d + m + f == 10]


def xi(score: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Indices of the legal XI with the highest total of score."""
    by = [np.flatnonzero(pos == k)[np.argsort(-score[pos == k], kind="stable")] for k in range(4)]
    best = max(FORMATIONS, key=lambda s: sum(score[by[k + 1][:n]].sum() for k, n in enumerate(s)))
    return np.concatenate([by[0][:1], *[by[k + 1][:n] for k, n in enumerate(best)]])


def main() -> None:
    L = R.Lab()
    E = L.E
    y, h1 = E["y"], E["h"] == 1
    P = L.run(R.BASE, L.std(R.BASE))
    rows = []
    for c in np.unique(E["cut"][h1]):
        j = np.flatnonzero(h1 & (E["cut"] == c))
        best, mine = j[xi(y[j], E["pos"][j])], j[xi(P[j], E["pos"][j])]
        cap = mine[np.argmax(P[mine])]
        rows.append((y[best].sum() + y[best].max(), y[mine].sum() + y[cap], P[mine].sum() + P[cap],
                     len(np.intersect1d(best, mine)), float(y[cap] == y[j].max())))
    mx, got, exp, shared, cap_hit = map(np.array, zip(*rows))
    err = got - exp
    out = {"gameweeks": len(mx), "max_mean": mx.mean(), "max_min": mx.min(), "max_max": mx.max(),
           "model_mean": got.mean(), "model_sd": got.std(), "model_best": got.max(), "predicted_mean": exp.mean(),
           "error_sd": err.std(), "share_of_max_mean": (got / mx).mean(), "share_of_max_best": (got / mx).max(),
           "players_shared_with_max_mean": shared.mean(), "players_shared_with_max_most": int(shared.max()),
           "captain_is_top_scorer": cap_hit.mean(),
           "gw_at_or_above_share": {str(s): float((got / mx >= s).mean()) for s in (0.4, 0.5, 0.6, 0.7)}}
    # P(model XI >= T): empirical, and a normal with the model's own mean and the error sd
    mu, sd = exp.mean() + err.mean(), err.std()
    out["p_at_least"] = {str(t): {"empirical": float((got >= t).mean()), "normal": 1 - NormalDist(mu, sd).cdf(t)}
                         for t in (80, 100, 120, 140, int(round(mx.mean())))}
    # what moves P(score >= T) more: +1 point of mean or +1 point of sd
    for t in (100, 120):
        z = (t - mu) / sd
        out[f"sd_vs_mean_leverage_T{t}"] = z  # dP/dsd = z * dP/dmu for a normal
    # Season view: the total of n weeks is near normal, mean n * mu and sd sd * sqrt(n) if weeks are independent.
    lag1 = float(np.corrcoef(err[1:], err[:-1])[0, 1])
    n = 38
    target = n * mu + 100  # "a high score": 100 points above what the plain XI expects
    p = lambda m, s, k=n: 1 - NormalDist(k * m, s * k ** 0.5).cdf(target)  # noqa: E731
    out["season"] = {
        "weekly_mean": mu, "weekly_error_sd": sd, "lag1_autocorrelation_of_weekly_error": lag1,
        "season_mean": n * mu, "season_luck_sd": sd * n ** 0.5,
        "p_reach_expected_plus_100": {"as is": p(mu, sd), "mean +1 per GW": p(mu + 1, sd), "mean +2 per GW": p(mu + 2, sd),
                                      "mean +3 per GW": p(mu + 3, sd), "sd +1 per GW": p(mu, sd + 1),
                                      "sd +3 per GW": p(mu, sd + 3), "mean -1 and sd +3 per GW": p(mu - 1, sd + 3)},
        # worth of one point of weekly sd in points of weekly mean, when d points short with k weeks left: d / (sd * k)
        "sd_worth_in_mean_points": {f"{d} short": {str(k): d / (sd * k) for k in (38, 19, 10, 5, 2, 1)} for d in (50, 100)},
    }
    print(json.dumps(out["season"], indent=1, default=float))
    pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
