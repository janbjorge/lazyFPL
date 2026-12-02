"""vaastav CSVs -> player-fixture rows and team-match rows (columnar numpy).

The CSVs are downloaded, untrusted data: read as text only. Run scripts with python -I.
"""

from __future__ import annotations

import collections
import csv
import datetime
import math
import pathlib

import numpy as np

# Data never goes in git: research/harness/fetch.sh downloads it here.
VAASTAV = pathlib.Path(__file__).resolve().parents[2] / ".cache" / "model_eval" / "vaastav"
SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
POSITIONS = ["GKP", "DEF", "MID", "FWD"]
_POS = {"GK": "GKP", "GKP": "GKP", "DEF": "DEF", "MID": "MID", "FWD": "FWD"}  # AM rows dropped
STATS = [
    "minutes", "total_points", "goals_scored", "assists", "clean_sheets", "goals_conceded",
    "bonus", "bps", "saves", "influence", "creativity", "threat", "starts", "expected_goals",
    "expected_assists", "expected_goals_conceded", "defensive_contribution", "value", "selected",
]
# Columns that start mid-history. vaastav zero-fills some of them (2022-23 GW1-15): a gameweek where every row with
# minutes > 0 has 0 is missing data, so the column becomes NaN for every row of that gameweek (Data.zero_filled).
LATE_COLS = [c for c in ("starts", "expected_goals", "expected_assists", "expected_goal_involvements",
                         "expected_goals_conceded", "defensive_contribution", "tackles", "recoveries",
                         "clearances_blocks_interceptions") if c in STATS]
BIG = 1e10  # composite sort key: group index * BIG + unix time


def _read(path: pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        return list(csv.DictReader(fh))


def _num(x: str | None) -> float:
    try:
        return float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan


def ts(s: str) -> float:
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


class Data:
    """r: player-fixture rows sorted by (player, kickoff). m: team-match rows sorted by (team, kickoff)."""

    def __init__(self) -> None:
        cols: dict[str, list] = collections.defaultdict(list)
        mcols: dict[str, list] = collections.defaultdict(list)
        self.deadline: dict[tuple[int, int], float] = {}
        self.unfinished: set[tuple[int, int]] = set()  # (season, gw) with a fixture not yet finished
        self.strength: dict[tuple[int, int], float] = {}  # teams.csv: end-of-season snapshot, leaky
        self.live_codes: set[int] = set()
        self.pos_of: dict[tuple[int, int], int] = {}  # (season, code) -> position index, players_raw element_type
        self.raw_rows: dict[str, int] = {}  # merged_gw rows per season, before any filtering
        self.dropped: collections.Counter = collections.Counter()  # "season reason" -> rows
        self.zero_filled: dict[tuple[str, int, str], int] = {}  # (season, gw, column) -> rows set to NaN
        seen: set[tuple[int, int, int]] = set()
        xg_for: dict[tuple[int, int, int], float] = collections.defaultdict(float)
        xg_seen: set[tuple[int, int, int]] = set()
        for si, season in enumerate(SEASONS):
            d = VAASTAV / season
            players = _read(d / "players_raw.csv")
            code_of = {int(p["id"]): int(p["code"]) for p in players}
            for p in players:
                if p.get("element_type") in ("1", "2", "3", "4"):  # 5 = assistant manager
                    self.pos_of[(si, int(p["code"]))] = int(p["element_type"]) - 1
            if season == SEASONS[-1]:
                self.live_codes = set(code_of.values())
            team_code = {}
            for t in _read(d / "teams.csv"):
                team_code[int(t["id"])] = int(t["code"])
                self.strength[(si, int(t["code"]))] = _num(t["strength"])
            fixtures = {}
            for f in _read(d / "fixtures.csv"):
                if not f["event"] or not f["kickoff_time"]:
                    continue  # postponed and not yet rescheduled
                gw, ko = int(float(f["event"])), ts(f["kickoff_time"])
                th, ta = team_code[int(f["team_h"])], team_code[int(f["team_a"])]
                fixtures[int(f["id"])] = (gw, ko, th, ta)
                self.deadline[(si, gw)] = min(self.deadline.get((si, gw), ko), ko)
                if f["finished"] != "True":
                    self.unfinished.add((si, gw))
                else:
                    hs, as_ = _num(f["team_h_score"]), _num(f["team_a_score"])
                    for team, opp, home, gf, ga in ((th, ta, 1, hs, as_), (ta, th, 0, as_, hs)):
                        for k, v in (("season", si), ("gw", gw), ("kickoff", ko), ("fixture", int(f["id"])),
                                     ("team", team), ("opp", opp), ("home", home), ("gf", gf), ("ga", ga)):
                            mcols[k].append(v)
            rows = _read(d / "merged_gw.csv")
            self.raw_rows[season] = len(rows)
            for r in rows:
                pos = _POS.get(r["position"])
                if pos is None:
                    self.dropped[f"{season} position {r['position']}"] += 1
                    continue
                code = code_of.get(int(r["element"]))
                fx = fixtures.get(int(_num(r["fixture"])))
                if code is None or fx is None:
                    self.dropped[f"{season} " + ("no code" if code is None else "no fixture")] += 1
                    continue
                if (code, si, int(_num(r["fixture"]))) in seen:  # 2025-26 merged_gw repeats some rows verbatim
                    self.dropped[f"{season} duplicate"] += 1
                    continue
                seen.add((code, si, int(_num(r["fixture"]))))
                gw, ko, th, ta = fx
                home = r["was_home"] == "True"
                team, opp = (th, ta) if home else (ta, th)
                for k, v in (("season", si), ("gw", gw), ("kickoff", ko), ("fixture", int(_num(r["fixture"]))),
                             ("code", code), ("pos", POSITIONS.index(pos)), ("team", team), ("opp", opp),
                             ("home", int(home))):
                    cols[k].append(v)
                for s in STATS:
                    cols[s].append(_num(r.get(s)))
        key = np.array(cols["season"]) * 100 + np.array(cols["gw"])
        played = np.array(cols["minutes"]) > 0
        rows_in = np.bincount(key)
        for c in LATE_COLS:
            v = np.array(cols[c])
            known = played & ~np.isnan(v)
            n_known = np.bincount(key[known], minlength=len(rows_in))
            n_nonzero = np.bincount(key[known], weights=(v[known] != 0).astype(float), minlength=len(rows_in))
            zero = np.flatnonzero((n_known > 0) & (n_nonzero == 0))
            for k in zero:
                self.zero_filled[(SEASONS[k // 100], int(k % 100), c)] = int(rows_in[k])
            v[np.isin(key, zero)] = math.nan
            cols[c] = v
        for s, f, t, xg in zip(cols["season"], cols["fixture"], cols["team"], cols["expected_goals"]):
            if not math.isnan(xg):
                xg_for[(s, f, t)] += xg
                xg_seen.add((s, f, t))
        order = np.lexsort((np.array(cols["kickoff"]), np.array(cols["code"])))
        self.r = {k: np.array(v)[order] for k, v in cols.items()}
        self.codes, self.start = np.unique(self.r["code"], return_index=True)
        self.end = np.r_[self.start[1:], len(self.r["code"])]
        self.pidx = np.repeat(np.arange(len(self.codes)), self.end - self.start)
        self.pkey = self.pidx * BIG + self.r["kickoff"]
        # team xG for/against per finished match (from 2022-23; NaN before)
        mcols["xgf"] = [xg_for[(s, f, t)] if (s, f, t) in xg_seen else math.nan
                        for s, f, t in zip(mcols["season"], mcols["fixture"], mcols["team"])]
        mcols["xga"] = [xg_for[(s, f, o)] if (s, f, o) in xg_seen else math.nan
                        for s, f, o in zip(mcols["season"], mcols["fixture"], mcols["opp"])]
        morder = np.lexsort((np.array(mcols["kickoff"]), np.array(mcols["team"])))
        self.m = {k: np.array(v)[morder] for k, v in mcols.items()}
        self.teams, self.mstart = np.unique(self.m["team"], return_index=True)
        self.mend = np.r_[self.mstart[1:], len(self.m["team"])]
        self.tidx_of = {int(t): i for i, t in enumerate(self.teams)}
        self.midx = np.array([self.tidx_of[int(t)] for t in self.m["team"]])
        self.mkey = self.midx * BIG + self.m["kickoff"]
        # (season, gw, team) -> list of (opp, home, fixture) finished matches; empty = blank
        self.team_gw: dict[tuple[int, int, int], list[tuple[int, int, int]]] = collections.defaultdict(list)
        for s, g, t, o, h, f in zip(self.m["season"], self.m["gw"], self.m["team"], self.m["opp"], self.m["home"],
                                    self.m["fixture"]):
            self.team_gw[(int(s), int(g), int(t))].append((int(o), int(h), int(f)))
        # (player index, season, gw) -> (points, minutes) summed over the gw's fixtures
        self.target: dict[tuple[int, int, int], tuple[float, float]] = {}
        acc: dict[tuple[int, int, int], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
        for p, s, g, pts, mins in zip(self.pidx, self.r["season"], self.r["gw"], self.r["total_points"], self.r["minutes"]):
            a = acc[(int(p), int(s), int(g))]
            a[0] += pts
            a[1] += mins
        self.target = {k: (v[0], v[1]) for k, v in acc.items()}

    def count_before(self, p: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Rows of player index p with kickoff < t."""
        return np.searchsorted(self.pkey, p * BIG + t, side="left") - self.start[p]

    def team_count_before(self, ti: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.mkey, ti * BIG + t, side="left") - self.mstart[ti]
