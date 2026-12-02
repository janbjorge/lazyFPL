"""Repository port on a plain directory:

    <root>/games.json   the populated snapshot (games + current prices)
    <root>/model        the trained xP model, replaced only by a newer one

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
    def _model(self) -> pathlib.Path:
        return self.root / "model"

    def _load(self) -> _Snapshot:
        if self._snapshot is None:
            if not self._games_file.exists():
                raise FileNotFoundError(
                    f"No data in {self.root}; run `fpl update` first."
                )
            try:
                self._snapshot = _Snapshot.model_validate_json(
                    self._games_file.read_bytes()
                )
            except pydantic.ValidationError:
                raise FileNotFoundError(
                    f"Data in {self.root} is from an older lazyfpl; run `fpl update`."
                ) from None  # one line, not an error per stored game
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
        tmp.replace(self._games_file)
        self._snapshot = snapshot
        # lazyfpl before the pooled model kept one model per player here.
        shutil.rmtree(self.root / "models", ignore_errors=True)

    def load_model(self) -> bytes | None:
        return self._model.read_bytes() if self._model.exists() else None

    def save_model(self, model: bytes) -> None:
        """Atomic: a failed write leaves the previous model in place."""
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self._model.with_suffix(".tmp")
        tmp.write_bytes(model)
        tmp.replace(self._model)
