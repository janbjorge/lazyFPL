"""Repository port on a plain directory:

    <root>/games.json   the populated snapshot (games + current prices)
    <root>/model        the trained xP model, replaced only by a newer one
    <root>/decisions.jsonl   the shadow team's decisions, one line per gameweek

Everything is read whole and rebuilt whole, so no database is needed.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import pydantic

from lazyfpl.domain.models import Game
from lazyfpl.domain.shadow import Decision

if TYPE_CHECKING:
    import pathlib


class _Snapshot(pydantic.BaseModel):
    prices: dict[int, int]
    games: list[Game]


class FileRepository:
    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self._snapshot: _Snapshot | None = None

    @property
    def _games_file(self) -> pathlib.Path:
        return self.root / "games.json"

    @property
    def _model(self) -> pathlib.Path:
        return self.root / "model"

    def _load(self) -> _Snapshot:
        if self._snapshot is None:
            if not self._games_file.exists():
                msg = f"No data in {self.root}; run `fpl update` first."
                raise FileNotFoundError(msg)
            try:
                self._snapshot = _Snapshot.model_validate_json(
                    self._games_file.read_bytes()
                )
            except pydantic.ValidationError:
                msg = f"Data in {self.root} is from an older lazyfpl; run `fpl update`."
                raise FileNotFoundError(
                    msg
                ) from None  # one line, not an error per stored game
        return self._snapshot

    def games(self) -> list[Game]:
        return self._load().games

    def prices(self) -> dict[int, int]:
        return self._load().prices

    def replace(self, games: list[Game], prices: dict[int, int]) -> None:
        snapshot = _Snapshot(prices=prices, games=games)
        self._write_atomic(self._games_file, snapshot.model_dump_json().encode())
        self._snapshot = snapshot
        # lazyfpl before the pooled model kept one model per player here.
        shutil.rmtree(self.root / "models", ignore_errors=True)

    def load_model(self) -> bytes | None:
        return self._model.read_bytes() if self._model.exists() else None

    def save_model(self, model: bytes) -> None:
        """Atomic: a failed write leaves the previous model in place."""
        self._write_atomic(self._model, model)

    def _write_atomic(self, path: pathlib.Path, data: bytes) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)


class DecisionLog:
    """The forward log of the shadow team (research/PLAN.md section 9)."""

    def __init__(self, root: pathlib.Path) -> None:
        self.path = root / "decisions.jsonl"

    def read(self) -> list[Decision]:
        """The stored decisions in the order of the file; [] without a file."""
        if not self.path.exists():
            return []
        lines = self.path.read_bytes().splitlines()
        return [Decision.model_validate_json(line) for line in lines]

    def save(self, decision: Decision) -> None:
        """Stores `decision` as the line of its gameweek: in place of the line
        with its session and gameweek, or else as a new last line. The file is
        replaced whole, so a failed write leaves the old log."""
        decisions = self.read()
        key = (decision.session, decision.gameweek)
        at = next(
            (i for i, d in enumerate(decisions) if (d.session, d.gameweek) == key),
            len(decisions),
        )
        decisions[at : at + 1] = [decision]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(
            b"".join(d.model_dump_json().encode() + b"\n" for d in decisions)
        )
        tmp.replace(self.path)
