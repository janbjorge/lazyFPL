"""Plain-text presenters for the CLI."""

from __future__ import annotations

import statistics
from typing import Sequence

from tabulate import tabulate

from lazyfpl.domain.models import CurrentTeam, Player, position_order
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
    def current_team(team: CurrentTeam) -> str:
        free = "unknown" if team.free_transfers is None else team.free_transfers
        lines = [f"Bank: {team.bank / 10} Free transfers: {free}"]
        if not team.pending_included:
            lines.append(
                "No login: this is your team at the last deadline, at today's prices. "
                "Run `fpl login` to see transfers made since."
            )
        return "\n".join(lines)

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
        """Accuracy of the models on each player's latest played games."""
        outcomes = [o for _, values in results for o in values]
        if not outcomes:
            return "No trained models to evaluate."

        rms = statistics.mean((o.predicted - o.target) ** 2 for o in outcomes) ** 0.5
        lines = [f"RMS: {rms:.1f}"]
        for n in range(1, 6):
            rc = statistics.mean(
                1 if abs(o.predicted - o.target) <= n else 0 for o in outcomes
            )
            lines.append(f"RC{n}: {rc * 100:.1f}")
        lines.append(f"Num selected for backeval: {len(results)}")
        return "\n".join(lines)
