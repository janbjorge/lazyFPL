"""Phase 1 rank lines: sample FPL manager histories and store them without ids.

Run from the repo root (about 17 minutes; rerun to resume after a failure):

    uv run python -m research.pipeline.ranklines
"""

from __future__ import annotations

import http
import pathlib
import random
import sys
import time
from typing import TYPE_CHECKING

import pydantic
import requests

from lazyfpl.adapters.fpl_api import API, get

if TYPE_CHECKING:
    from collections.abc import Callable

OUT = (
    pathlib.Path(__file__).resolve().parents[2]
    / ".cache/model_eval/managers/history.jsonl"
)
TARGET = 5000
PAUSE = 0.2  # seconds between requests: 5 a second


# The models list every stored field: pydantic drops the rest of a response.
class Past(pydantic.BaseModel, frozen=True):
    season_name: str
    total_points: int
    rank: int
    rank_percentage: float  # sent as text: "37", and "0.5" near the top


class Week(pydantic.BaseModel, frozen=True):
    event: int
    points: int
    total_points: int
    overall_rank: int | None
    percentile_rank: int | None
    bank: int
    value: int
    event_transfers: int
    event_transfers_cost: int
    points_on_bench: int


class Chip(pydantic.BaseModel, frozen=True):
    name: str
    time: str
    event: int


class History(pydantic.BaseModel, frozen=True):
    past: tuple[Past, ...]
    current: tuple[Week, ...]
    chips: tuple[Chip, ...]


class Bootstrap(pydantic.BaseModel, frozen=True):
    total_players: int


def fetch(entry: int, api: str = API) -> History | None:
    """One manager's history; None when the API has no such entry (HTTP 404).

    Any other HTTP error is raised.
    """
    try:
        response = get(f"{api}/entry/{entry}/history/")
    except requests.HTTPError as error:
        if (
            error.response is not None
            and error.response.status_code == http.HTTPStatus.NOT_FOUND
        ):
            return None
        raise
    return History.model_validate_json(response.content)


def load(path: pathlib.Path) -> list[History]:
    """Every history stored in `path`, one JSON line each; [] when it is absent."""
    if not path.exists():
        return []
    return [History.model_validate_json(line) for line in path.read_text().splitlines()]


def collect(
    *,
    fetch: Callable[[int], History | None],
    total: int,
    target: int,
    rng: random.Random,
    out: pathlib.Path,
    pause: float,
) -> int:
    """Append histories to `out` until it holds `target` lines.

    Draws entry ids uniformly from 1 to `total` inclusive with `rng`, calls
    `fetch` for each, skips a None, and writes each history as one JSON line,
    flushed at once, so a rerun resumes from the lines already in `out`.
    Creates the parent directory. Sleeps `pause` seconds after each fetch.
    Writes no entry id. Returns the number of ids that gave None.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    # shortcut: a crash mid-write leaves a half line load rejects, repair if one occurs
    stored = len(load(out))
    missing = 0
    with out.open("a") as lines:
        while stored < target:
            history = fetch(rng.randint(1, total))
            time.sleep(pause)
            if history is None:
                missing += 1
                continue
            lines.write(f"{history.model_dump_json()}\n")
            lines.flush()
            stored += 1
    return missing


def main() -> None:
    """Read total_players from bootstrap-static, then collect TARGET into OUT.

    Uses random.SystemRandom(): a fixed seed would make every entry id
    recoverable from the line order. Reports the stored and missing counts.
    """
    bootstrap = Bootstrap.model_validate_json(get(f"{API}/bootstrap-static/").content)
    missing = collect(
        fetch=fetch,
        total=bootstrap.total_players,
        target=TARGET,
        rng=random.SystemRandom(),
        out=OUT,
        pause=PAUSE,
    )
    sys.stdout.write(f"{len(load(OUT))} stored in {OUT}, {missing} ids missing\n")


if __name__ == "__main__":
    main()
