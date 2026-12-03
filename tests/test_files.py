from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from lazyfpl.adapters.files import FileRepository
from tests.factories import game

if TYPE_CHECKING:
    import pathlib


def test_snapshot_round_trip(tmp_path: pathlib.Path) -> None:
    games = [game(0), game(1, upcoming=True)]
    FileRepository(tmp_path).replace(games, {1: 100})

    fresh = FileRepository(tmp_path)
    assert fresh.games() == games
    assert fresh.prices() == {1: 100}


def test_model_round_trip(tmp_path: pathlib.Path) -> None:
    repo = FileRepository(tmp_path)
    assert repo.load_model() is None
    repo.save_model(b"weights")
    assert FileRepository(tmp_path).load_model() == b"weights"


def test_replace_keeps_the_model_until_a_new_one_is_saved(
    tmp_path: pathlib.Path,
) -> None:
    repo = FileRepository(tmp_path)
    repo.replace([game(0)], {1: 100})
    repo.save_model(b"weights")

    repo.replace([game(0)], {1: 100})
    assert repo.load_model() == b"weights"
    repo.save_model(b"newer")
    assert repo.load_model() == b"newer"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["games.json", "model"]


def test_replace_removes_the_old_per_player_models(tmp_path: pathlib.Path) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "7.model").write_bytes(b"weights")
    FileRepository(tmp_path).replace([game(0)], {1: 100})
    assert not (tmp_path / "models").exists()


def test_missing_snapshot_says_update(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError, match="fpl update"):
        FileRepository(tmp_path).games()


def test_data_from_an_older_lazyfpl_says_update(tmp_path: pathlib.Path) -> None:
    old = game(0).model_dump(mode="json", exclude={"team_code", "opponent_code"})
    (tmp_path / "games.json").write_text(json.dumps({"prices": {}, "games": [old]}))
    with pytest.raises(FileNotFoundError, match="fpl update"):
        FileRepository(tmp_path).games()
