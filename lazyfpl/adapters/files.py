"""Repository port on a plain directory:

    <root>/games.json            the populated snapshot (games + current prices)
    <root>/models/<player>.model one trained model per player

Everything is read whole and rebuilt whole, so no database is needed.
"""

from __future__ import annotations

import pathlib
import shutil

import pydantic

from lazyfpl.domain.models import Game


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
    def _models(self) -> pathlib.Path:
        return self.root / "models"

    def _load(self) -> _Snapshot:
        if self._snapshot is None:
            if not self._games_file.exists():
                raise FileNotFoundError(
                    f"No data in {self.root}; run `fpl populate` first."
                )
            self._snapshot = _Snapshot.model_validate_json(
                self._games_file.read_bytes()
            )
        return self._snapshot

    def games(self) -> list[Game]:
        return self._load().games

    def prices(self) -> dict[int, int]:
        return self._load().prices

    def replace(self, games: list[Game], prices: dict[int, int]) -> None:
        snapshot = _Snapshot(prices=prices, games=games)
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self._games_file.with_suffix(".tmp")
        tmp.write_text(snapshot.model_dump_json())
        # Player ids are only stable within a season: old models must not survive.
        shutil.rmtree(self._models, ignore_errors=True)
        tmp.replace(self._games_file)
        self._snapshot = snapshot

    def load_model(self, player_id: int) -> bytes | None:
        path = self._models / f"{player_id}.model"
        return path.read_bytes() if path.exists() else None

    def save_model(self, player_id: int, model: bytes) -> None:
        self._models.mkdir(parents=True, exist_ok=True)
        (self._models / f"{player_id}.model").write_bytes(model)
