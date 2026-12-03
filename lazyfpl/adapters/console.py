"""Plain-text presenters for the CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tabulate import tabulate

from lazyfpl.domain.models import CurrentTeam, Player, position_order
from lazyfpl.domain.squad import (
    best_lineup,
    best_lineup_xP,
    overall_xP,
    squad_price,
    squad_xP,
    sscore,
    tcnt,
    tsscore,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from lazyfpl.domain.prediction import BackEval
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
        return " - ".join(player.upcoming_opponents(self.lookahead))

    def row(self, player: Player) -> Row:
        return {
            "xP": player.xP,
            "Est": "*" if player.estimated else "",  # README: estimate-only xP
            "Price": player.price,
            "TP": player.tp(),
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

    def squad(self, squad: Sequence[Player]) -> str:
        return "\n".join(
            (
                f"Price: {squad_price(squad) / 10} Size: {len(squad)}",
                (
                    f"LxP: {best_lineup_xP(squad):.1f} SxP: {squad_xP(squad):.1f} "
                    f"CxP: {overall_xP(squad):.1f}"
                ),
                (
                    f"Schedule score: {sscore(squad, self.lookahead)} "
                    f"Team score: {tcnt(squad)} "
                    f"TSscore: {tsscore(squad, self.lookahead):.2f}"
                ),
                self.players(
                    sorted(
                        squad,
                        key=lambda x: (-position_order(x.position), -(x.xP or 0)),
                    ),
                    best_lineup(squad),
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
    def transfer(trans: Transfer, hit: int = 0) -> str:
        """The changes between the sold and bought players."""
        sold = sorted(trans.sold.players, key=lambda x: position_order(x.position))
        bought = sorted(trans.bought.players, key=lambda x: position_order(x.position))

        max_len_in_name = max(len(p.webname) for p in bought)
        max_len_in_team = max(len(p.team) for p in bought)
        max_len_out_name = max(len(p.webname) for p in sold)
        max_len_out_team = max(len(p.team) for p in sold)

        lines = ["-" * 75]
        for s, b in zip(sold, bought, strict=False):
            lines.append(
                f"{s.position}: {s.webname:<{max_len_out_name}} "
                f"- {s.team:<{max_len_out_team}} {s.xP or 0.0:<5.1f}"
                "  -->>  "
                f"{b.webname:<{max_len_in_name}} - "
                f"{b.team:<{max_len_in_team}} {b.xP or 0.0:.1f}"
            )
        gain = f"xP gain: {(trans.bought.xP - trans.sold.xP):.1f}"
        lines.append(f"{gain}, hit: -{hit}" if hit else gain)
        return "\n".join(lines)

    def backeval(self, result: BackEval) -> str:
        """The walk-forward check of the xP model against the last-10 mean."""
        if not result.rows:
            return "No finished gameweeks to score."
        rows = [
            [name, s.mse, s.spearman, s.slope, s.mean]
            for name, s in (
                ("xP model", result.model),
                ("last-10 mean", result.baseline),
            )
        ]
        return "\n".join(
            (
                "Walk-forward on "
                + ", ".join(f"{s} GW{g}" for s, g in result.gameweeks)
                + f": {result.rows} player-gameweeks,"
                f" mean points {result.mean_actual:.2f}.",
                tabulate(
                    rows,
                    headers=["", "MSE", "Spearman", "Slope", "Mean"],
                    tablefmt=self.tablefmt,
                    floatfmt=".3f",
                ),
            )
        )
