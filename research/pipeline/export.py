"""Phase 2 replay data, from the frozen harness to weeks.OUT.

Run from the repo root (reads .cache/model_eval/, about a minute):

    uv run python -m research.pipeline.export
"""

from __future__ import annotations

import collections
import lzma
import statistics
import sys

import numpy as np
import pydantic

from research.pipeline import weeks
from research.pipeline.weeks import Player, Week
from research.scratch import reeval

AV = [*reeval.BASE, "av_cop", "av_x_ts_xp", "av_x_pts_ew12", "av_x_min_ew1"]
LAST = 38  # last target gameweek of a dev season, as CUTOFF_KINDS["dev"]


class _Element(pydantic.BaseModel, frozen=True):
    code: int  # the FPL player code, as d.codes
    now_cost: int  # tenths of a million


class _Snapshot(pydantic.BaseModel, frozen=True):
    """The part of an fplcache bootstrap-static snapshot that export() reads."""

    elements: tuple[_Element, ...]


def _costs(season: str, gameweek: int) -> dict[int, float]:
    """Player code -> now_cost in the snapshot of the gameweek, see export()."""
    path = reeval.SNAP_DIR / season / f"gw{gameweek:02d}.json.xz"
    snapshot = _Snapshot.model_validate_json(lzma.decompress(path.read_bytes()))
    return {element.code: float(element.now_cost) for element in snapshot.elements}


def export() -> list[Week]:
    """Every replay gameweek as a Week, in time order.

    Gameweeks: GW1-38 of weeks.DEV, built as evaluate.cutoffs builds them
    (evaluate.py:54, last target gameweek 38), plus cutoffs(d, "rulechange")
    (2025-26 GW1-19). Snapshots: reeval.load_snaps({"2025-26": 19}), so no
    holdout snapshot is read. One reeval.Lab over all of these cutoffs.

    Forecasts (weeks.FORECASTS), as research/scratch/season_sim.py makes them:
    "base" = lab.run(BASE, lab.std(BASE)); "flags" = lab.run(AV, lab.matched(AV))
    with AV = [*BASE, "av_cop", "av_x_ts_xp", "av_x_pts_ew12", "av_x_min_ew1"].
    "rule" = weeks.rule(the player's "base", chance) (PROTOCOL.md A9), chance
    being the "av_cop" column of the cutoff that "flags" reads:
    chance_of_playing_next_round / 100 in the cutoff's snapshot, else
    reeval.STATUS_COP of his status (0 for one not in it); 1 when the
    snapshot does not list him or he has no query at the cutoff.

    Per cutoff, as Sim.play reads it (season_sim.py:115-135): the players are
    those with an eval row; xp[h - 1] is the forecast of the row with horizon
    h, 0 without one; position, team and price come from the player's last
    row of the cutoff, price being Sim.price (his last `value` before the
    deadline); points and minutes are d.target[(player, season, gameweek)],
    (0, 0) without one. Player.id is d.codes[player]. `others` holds every
    other player of d.target for that gameweek whose points or minutes are
    not 0.

    Player.cost is now_cost of the player's code in the fplcache snapshot of
    the cutoff's gameweek (reeval.SNAP_DIR / season / gwNN.json.xz, the last
    one before the deadline), None when that snapshot does not list his code.
    Only the snapshots of the exported cutoffs are opened, each validated by
    a private pydantic model.
    """
    reeval.SNAPS.update(reeval.load_snaps(dict([weeks.RULECHANGE])))
    harness = reeval.Harness()
    d = harness.d
    dev = [
        (si, gameweek, d.deadline[si, gameweek], LAST)
        for si in (reeval.SEASONS.index(season) for season in weeks.DEV)
        for gameweek in range(1, LAST + 1)
        if (si, gameweek) in d.deadline
    ]
    cuts = sorted([*dev, *reeval.cutoffs(d, "rulechange")], key=lambda cut: cut[2])
    lab = reeval.Lab(harness, cuts)
    E = lab.E
    runs = lab.run(reeval.BASE, lab.std(reeval.BASE)), lab.run(AV, lab.matched(AV))
    forecasts = dict(zip(("base", "flags"), runs, strict=True))
    chance = harness.X(["av_cop"], E)[:, 0]  # per query of E["q"]
    price = d.r["value"][d.start[E["p"]] + E["n"] - 1]
    wanted = {(si, gameweek) for si, gameweek, _, _ in cuts}
    played = collections.defaultdict(dict)  # (season, gameweek) -> player -> target
    for (player, si, gameweek), (points, minutes) in d.target.items():
        if (si, gameweek) in wanted and (points or minutes):
            played[si, gameweek][player] = float(points), float(minutes)
    out = []
    for ci, (si, gameweek, _, _) in enumerate(cuts):
        costs = _costs(reeval.SEASONS[si], gameweek)
        rows = np.flatnonzero(E["cut"] == ci)
        ids, inv = np.unique(E["p"][rows], return_inverse=True)
        last = dict(zip(E["p"][rows].tolist(), rows.tolist(), strict=True))
        queries = np.flatnonzero(E["q"]["cut"] == ci)
        chances = dict(
            zip(E["q"]["p"][queries].tolist(), chance[queries].tolist(), strict=True)
        )
        xp = {}
        for name, pred in forecasts.items():
            xp[name] = np.zeros((len(ids), 3))  # horizons 1-3; 0 without a row
            xp[name][inv, E["h"][rows] - 1] = pred[rows]
        players = []
        for i, p in enumerate(ids.tolist()):
            points, minutes = d.target.get((p, si, gameweek), (0.0, 0.0))
            row, code = last[p], int(d.codes[p])
            xps = {name: tuple(x[i].tolist()) for name, x in xp.items()}
            xps["rule"] = weeks.rule(xps["base"], chances.get(p, 1.0))
            players.append(
                Player.model_validate(
                    {
                        "id": code,
                        "position": int(E["pos"][row]),
                        "team": int(E["team"][row]),
                        "price": float(price[row]),
                        "cost": costs.get(code),
                        "xp": xps,
                        "points": float(points),
                        "minutes": float(minutes),
                    }
                )
            )
        others = {
            int(d.codes[p]): target
            for p, target in played[si, gameweek].items()
            if p not in last
        }
        out.append(
            Week(
                season=reeval.SEASONS[si],
                gameweek=gameweek,
                players=tuple(players),
                others=others,
            )
        )
    return out


def main() -> None:
    """Store export() at weeks.OUT, print one line per season and the checks.

    The line: season, weeks, the smallest and the median player count.
    Then weeks.checks(), one "pass" or "fail" line each. Exits with status 1
    when a check fails; the file is written first.
    """
    result = export()
    weeks.store(result, weeks.OUT)
    for season in dict.fromkeys(week.season for week in result):
        counts = [len(week.players) for week in result if week.season == season]
        sys.stdout.write(
            f"{season}: {len(counts)} weeks, players min {min(counts)}"
            f" median {statistics.median(counts)}\n"
        )
    checks = weeks.checks(result)
    for label, holds in checks.items():
        sys.stdout.write(f"{'pass' if holds else 'fail'}: {label}\n")
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
