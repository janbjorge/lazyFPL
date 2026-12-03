from __future__ import annotations

import http.server
import json
import random
import threading
from typing import TYPE_CHECKING, override

from research.pipeline import ranklines
from research.pipeline.ranklines import History

if TYPE_CHECKING:
    import pathlib

RAW = {
    "current": [
        {
            "event": 1,
            "points": 61,
            "total_points": 61,
            "rank": 4_000_000,
            "rank_sort": 4_000_001,
            "overall_rank": 4_000_000,
            "percentile_rank": 40,
            "overall_rank_percentage": "37",
            "bank": 5,
            "value": 1000,
            "event_transfers": 0,
            "event_transfers_cost": 0,
            "points_on_bench": 7,
        }
    ],
    "past": [
        {
            "season_name": "2025/26",
            "total_points": 2301,
            "rank": 40_000,
            "rank_percentage": "0.5",
        }
    ],
    "chips": [{"name": "wildcard", "time": "2026-09-01T10:00:00Z", "event": 3}],
    "entry": 7,
    "player_first_name": "Ada",
}
STORED = {
    "past": {"season_name", "total_points", "rank", "rank_percentage"},
    "current": {
        "event",
        "points",
        "total_points",
        "overall_rank",
        "percentile_rank",
        "bank",
        "value",
        "event_transfers",
        "event_transfers_cost",
        "points_on_bench",
    },
    "chips": {"name", "time", "event"},
}
HISTORY = History.model_validate(RAW)


class Api(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        found = self.path == "/entry/7/history/"
        body = json.dumps(RAW).encode() if found else b"{}"
        self.send_response(200 if found else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        pass


def test_history_keeps_only_the_listed_fields() -> None:
    stored = json.loads(HISTORY.model_dump_json())
    assert set(stored) == set(STORED)
    assert {name: set(rows[0]) for name, rows in stored.items()} == STORED
    assert HISTORY.past[0].rank_percentage == 0.5


def test_fetch_reads_a_history_and_gives_none_for_a_missing_entry() -> None:
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Api) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        api = f"http://127.0.0.1:{server.server_port}"
        try:
            assert ranklines.fetch(7, api) == HISTORY
            assert ranklines.fetch(8, api) is None
        finally:
            server.shutdown()
            thread.join()


def test_collect_draws_every_id_and_stores_target_lines_without_ids(
    tmp_path: pathlib.Path,
) -> None:
    drawn: list[int] = []

    def fetch(entry: int) -> History | None:
        drawn.append(entry)
        return None if entry == 3 else HISTORY

    out = tmp_path / "managers" / "history.jsonl"
    missing = ranklines.collect(
        fetch=fetch, total=3, target=20, rng=random.Random(0), out=out, pause=0
    )
    assert set(drawn) == {1, 2, 3}
    assert missing == drawn.count(3)
    assert ranklines.load(out) == [HISTORY] * 20
    assert "entry" not in out.read_text()


def test_collect_resumes_from_the_stored_lines(tmp_path: pathlib.Path) -> None:
    calls: list[int] = []

    def fetch(entry: int) -> History:
        calls.append(entry)
        return HISTORY

    def run(target: int) -> int:
        calls.clear()
        ranklines.collect(
            fetch=fetch,
            total=9,
            target=target,
            rng=random.Random(0),
            out=tmp_path / "history.jsonl",
            pause=0,
        )
        return len(calls)

    assert [run(3), run(5), run(5)] == [3, 2, 0]
    assert len(ranklines.load(tmp_path / "history.jsonl")) == 5


def test_load_of_an_absent_file_is_empty(tmp_path: pathlib.Path) -> None:
    assert ranklines.load(tmp_path / "none.jsonl") == []
