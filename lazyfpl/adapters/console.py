"""Plain-text presenters for the CLI."""

from __future__ import annotations

import statistics
from typing import Sequence

from tabulate import tabulate

from lazyfpl.domain.models import Player, position_order
from lazyfpl.domain.prediction import PredictionOutcome
from lazyfpl.domain.squad import Squad
from lazyfpl.domain.transfer import Transfer

Row = dict[str, float | str | None]


class Console:
    def __init__(self, tablefmt: str, lookahead: int) -> None:
        self.tablefmt = tablefmt
        self.lookahead = lookahead

    def table(self, rows: list[Row]) -> str:
        return tabulate(
            rows,
            tablefmt=self.tablefmt,
            headers={},
            numalign="left",
            rowalign="left",
            stralign="left",
        )

    def upcoming(self, player: Player) -> str:
        return " - ".join(player.upcoming_opponents()[: self.lookahead])

    def row(self, player: Player) -> Row:
        return {
            "xP": player.xP,
            "Price": player.price,
            "TP": player.tp(),
            "UD": player.upcoming_difficulty(self.lookahead),
            "Selected": player.selected,
            "Webname": player.webname,
            "Team": player.team,
            "Position": player.position,
            "Upcoming opponents": self.upcoming(player),
            "News": player.news,
        }

    def players(self, players: Sequence[Player], bis: Sequence[Player]) -> str:
        """Players, marking those in the best starting eleven (BIS)."""
        return self.table(
            [dict({"BIS": "X" if p in bis else ""} | self.row(p)) for p in players]
        )

    def squad(self, squad: Squad) -> str:
        return "\n".join(
            (
                f"Price: {squad.price() / 10} Size: {len(squad)}",
                f"LxP: {squad.LxP():.1f} SxP: {squad.SxP():.1f} CxP: {squad.CxP():.1f}",
                f"Schedule score: {squad.sscore(self.lookahead)} "
                f"Team score: {squad.tscore()} "
                f"TSscore: {squad.tsscore(self.lookahead):.2f}",
                self.players(
                    sorted(
                        squad,
                        key=lambda x: (-position_order(x.position), -(x.xP or 0)),
                    ),
                    squad.best_lineup(),
                ),
            )
        )

    @staticmethod
    def transfer(trans: Transfer) -> str:
        """The changes between the sold and bought players."""
        sold = sorted(trans.sold.players, key=lambda x: position_order(x.position))
        bought = sorted(trans.bought.players, key=lambda x: position_order(x.position))

        max_len_in_name = max(len(p.webname) for p in bought)
        max_len_in_team = max(len(p.team) for p in bought)
        max_len_out_name = max(len(p.webname) for p in sold)
        max_len_out_team = max(len(p.team) for p in sold)

        lines = ["-" * 75]
        for s, b in zip(sold, bought):
            lines.append(
                f"{s.position}: {s.webname:<{max_len_out_name}} "
                f"- {s.team:<{max_len_out_team}} {s.xP or 0.0:<5.1f}"
                "  -->>  "
                f"{b.webname:<{max_len_in_name}} - "
                f"{b.team:<{max_len_in_team}} {b.xP or 0.0:.1f}"
            )
        lines.append(f"xP gain: {(trans.bought.xP - trans.sold.xP):.1f}")
        return "\n".join(lines)

    @staticmethod
    def backeval(results: Sequence[tuple[Player, Sequence[PredictionOutcome]]]) -> str:
        outcomes = [o for _, values in results for o in values]
        if not outcomes:
            return "No trained models to evaluate; run `fpl train` first."

        lines = list[str]()
        for player, values in results:
            lines.append(
                f"\n{player.name}({player.webname}) - {player.position} - {player.team}"
            )
            for e in sorted(values, key=lambda x: x.kickoff):
                lines.append(
                    f"  When: {e.kickoff.date()} xP: {e.predicted:<6.1f} "
                    f"TP: {e.target:<6.1f} Err: {abs(e.predicted - e.target):<6.1f}"
                )

        rms = statistics.mean((o.predicted - o.target) ** 2 for o in outcomes) ** 0.5
        lines += ["", f"RMS: {rms:.1f}"]
        for n in range(1, 6):
            rc = statistics.mean(
                1 if abs(o.predicted - o.target) <= n else 0 for o in outcomes
            )
            lines.append(f"RC{n}: {rc * 100:.1f}")
        lines += ["", f"Num selected for backeval: {len(results)}"]
        return "\n".join(lines)
