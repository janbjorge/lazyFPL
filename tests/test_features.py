from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from lazyfpl.domain.features import Features
from lazyfpl.domain.history import POSITION_NAMES, SEASONS, History
from tests.factories import league

if TYPE_CHECKING:
    from collections.abc import Sequence

    from lazyfpl.domain.models import Game

CODE = 301  # Arsenal MID
MINUTES = [0, 30, 90, 90, 0, 0, 60, 30, 90]
POINTS = [0, 1, 9, 2, 0, 0, 5, 1, 12]
STARTS = [None, 0, 1, None, None, 0, 1, None, 1]


def build() -> list[Game]:
    """league(9) with uneven scores, and a focal player with mixed rows."""
    games = []
    for g in league(9):
        fx = g.fixture or 0
        update: dict[str, object] = {
            "team_h_score": fx * 5 % 4,
            "team_a_score": fx * 3 % 5,
        }
        if g.gw <= 3:
            update["session"] = "2023-24"  # an earlier season, for the whole league
        if g.player_code == CODE:
            k = g.gw - 1
            update |= {"minutes": MINUTES[k], "points": POINTS[k], "starts": STARTS[k]}
        games.append(g.model_copy(update=update))
    return games


GAMES = build()
HIS = sorted((g for g in GAMES if g.player_code == CODE), key=lambda g: g.kickoff)
FEATURES = Features(History(GAMES))


def query(k: int, code: int = CODE) -> dict[str, np.ndarray]:
    """The query for a player's k-th game: k rows before it."""
    g = [g for g in GAMES if g.player_code == code][k]
    p = FEATURES.d.pidx_of[code]
    q = {"p": p, "n": k, "t": g.kickoff.timestamp(), "team": g.team_code}
    q |= {"opp": g.opponent_code, "home": int(g.is_home)}
    q |= {"season": SEASONS.index(g.session), "pos": POSITION_NAMES.index(g.position)}
    return {key: np.array([v]) for key, v in q.items()}


def ewma(xs: Sequence[float], half_life: float) -> float:
    """xs oldest first: sum(x * math.pow(d, a)ge) / sum(d**age)."""
    d = math.pow(0.5, 1 / half_life)
    ages = range(len(xs) - 1, -1, -1)
    return sum(x * math.pow(d, a) for x, a in zip(xs, ages, strict=False)) / sum(
        math.pow(d, a) for a in ages
    )


def rating(team: int, t: float, side: str) -> float:
    """Shrunk EWMA of goals for or against over a team's finished matches before t."""
    found = {}  # (fixture, team) -> team, goals for, goals against
    for g in GAMES:
        hs, as_ = g.team_h_score, g.team_a_score
        if g.upcoming or hs is None or as_ is None or g.kickoff.timestamp() >= t:
            continue
        found[g.fixture, g.team_code] = (
            g.team_code,
            *((hs, as_)[:: 1 if g.is_home else -1]),
        )
    matches = list(found.values())  # oldest first: GAMES is in kickoff order
    league = sum(m[1] for m in matches) / len(matches) if matches else 1.4
    xs = [m[1 if side == "gf" else 2] for m in matches if m[0] == team]
    d = math.pow(0.5, 1 / 10)
    ages = range(len(xs) - 1, -1, -1)
    s = sum(x * math.pow(d, a) for x, a in zip(xs, ages, strict=False))
    return (s + 3 * league) / (sum(math.pow(d, a) for a in ages) + 3)


@pytest.mark.parametrize("k", [1, 5, 8])
def test_player_features_match_a_plain_recomputation(k: int) -> None:
    q = query(k)
    rows = HIS[:k]  # his rows before t, oldest first
    last5 = rows[-5:]
    mins = [g.minutes or 0 for g in rows]
    started = [
        g.starts > 0 if g.starts is not None else m >= 60
        for g, m in zip(rows, mins, strict=False)
    ]
    since = next((i for i, m in enumerate(reversed(mins)) if m > 0), len(rows))
    season = [g for g in rows if g.session == HIS[k].session]
    want = {
        "mn_app5": np.mean([(g.minutes or 0) > 0 for g in last5]),
        "mn_long5": np.mean([(g.minutes or 0) >= 60 for g in last5]),
        "mn_start5": np.mean(started[-5:]),
        "mn_since": min(since, 10),
        "mn_seas": sum((g.minutes or 0) > 0 for g in season),
        "pts_ew12": ewma([g.points or 0 for g in rows], 12),
        "min_ew3": ewma(mins, 3) / 90,
        "pts_last10": np.mean([g.points or 0 for g in rows[-10:]]),
    }
    got = FEATURES.matrix(tuple(want), q)[0]
    assert got == pytest.approx(list(want.values()))


@pytest.mark.parametrize("k", [1, 5, 8])
def test_team_ratings_match_a_plain_recomputation(k: int) -> None:
    g, t = HIS[k], HIS[k].kickoff.timestamp()
    got = FEATURES.matrix(("team_gf_10", "opp_ga_10"), query(k))[0]
    want = [rating(g.team_code, t, "gf"), rating(g.opponent_code, t, "ga")]
    assert got == pytest.approx(want)


def test_the_team_then_share_estimate_is_pinned() -> None:
    # Pinned from the current code: a change in these numbers must be intended.
    pinned = [3.055557214396699, 1.5013861612591268, 2.019595717139812]
    qs = [query(8, 300), query(8, 301), query(6, 302)]  # DEF, MID, FWD
    got = np.array([FEATURES.matrix(("ts_xp",), q)[0, 0] for q in qs])
    np.testing.assert_allclose(got, pinned, rtol=1e-6)
