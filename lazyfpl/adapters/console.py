"""Plain-text presenters for the CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tabulate import tabulate

from lazyfpl.domain.models import CurrentTeam, Player, position_order
from lazyfpl.domain.planner import Rules

if TYPE_CHECKING:
    from collections.abc import Sequence

    from lazyfpl.application.usecases import Scored
    from lazyfpl.domain.ids import PlayerId
    from lazyfpl.domain.planner import Kind, Plan, Week
    from lazyfpl.domain.prediction import BackEval

Row = dict[str, float | str | None]
CHIPS: dict[Kind, str] = {
    "wildcard": "wildcard",
    "freehit": "free hit",
    "bboost": "bench boost",
    "3xc": "triple captain",
}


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

    def players(self, players: Sequence[Player]) -> str:
        return self.table([self.row(p) for p in players])

    @staticmethod
    def current_team(team: CurrentTeam) -> str:
        free = "no limit" if team.free_transfers is None else team.free_transfers
        return f"Bank: {team.bank / 10} Free transfers: {free}"

    def plan(self, plan: Plan, players: Sequence[Player]) -> str:
        """The first gameweek of `plan` in full, then one line per later gameweek.

        Gameweek numbers count up from the earliest upcoming fixture of `players`,
        who hold every player of the plan.

        The first gameweek:
        - a headline, "GW 12: 61.2 xP" with Week.expected, then ", new squad, price
          99.5" when the week buys all 15, otherwise ", no transfers" or
          ", 2 transfers"; then ", hit -4" when transfers are paid for; then
          the chip the week plays, ", wildcard", ", free hit", ", bench boost"
          or ", triple captain" (CHIPS);
        - unless it is a new squad, one line per transfer: the sold and the bought
          player of one position, with team and xP;
        - the table of the 15: the starters by position (FWD first) and xP, then
          the bench in its order. Columns: "Role" ("C" the captain, "V" the vice,
          "" another starter, "1" to "4" on the bench), "GW" (his xP in that
          gameweek), then the columns of row().

        A later gameweek is one line: "GW 13: 58.0 xP, no transfers", or
        "GW 13: 58.0 xP, out: Almiron, Colwill, in: Bowen, VanDijk, hit -4", with
        its chip after them as in the headline: "GW 14: 60.1 xP, no transfers,
        bench boost".
        """
        by_id = {p.id: p for p in players}
        first = min(g.gw for p in players for g in p.fixtures if g.upcoming)
        week = plan.weeks[0]
        if len(week.buys) == len(week.xi) + len(week.bench):
            price = sum(by_id[i].price for i in week.buys) / 10
            lines = [_headline(first, week, f"new squad, price {price}")]
        else:
            moves = _moves(week, by_id)
            count = {0: "no transfers", 1: "1 transfer"}.get(
                len(moves), f"{len(moves)} transfers"
            )
            lines = [_headline(first, week, count)]
            lines += [
                f"{s.position}: {s.webname} ({s.team}, {s.xP or 0.0:.1f} xP) -> "
                f"{b.webname} ({b.team}, {b.xP or 0.0:.1f} xP)"
                for s, b in moves
            ]
        role = {week.captain: "C", week.vice: "V"}
        role |= {pid: str(n) for n, pid in enumerate(week.bench, 1)}
        xi = sorted(
            (by_id[i] for i in week.xi),
            key=lambda p: (-position_order(p.position), -(p.xP or 0)),
        )
        lines.append(
            self.table(
                [
                    {
                        "Role": role.get(p.id, ""),
                        "GW": round(p.xP_gw[0], 1) if p.xP_gw else 0.0,
                        **self.row(p),
                    }
                    for p in [*xi, *(by_id[i] for i in week.bench)]
                ]
            )
        )
        for gw, later in enumerate(plan.weeks[1:], first + 1):
            moves = _moves(later, by_id)
            outs = ", ".join(s.webname for s, _ in moves)
            ins = ", ".join(b.webname for _, b in moves)
            what = f"out: {outs}, in: {ins}" if moves else "no transfers"
            lines.append(_headline(gw, later, what))
        return "\n".join(lines)

    def log(self, scored: Sequence[Scored]) -> str:
        """The forward log as a table, a row per finished gameweek and a last
        row "Total": "GW", "Points", "xP" (expected, one decimal), "Average",
        "Edge" (points minus average), "Line" (what the top-1% line gained;
        blank when not known) and "To line" (points minus that gain; blank
        with it). The total of "Line" and "To line" covers the rows that have
        them. Without rows: "No finished gameweek in the log."
        """
        if not scored:
            return "No finished gameweek in the log."
        rows = [*(_logged(s.gameweek, [s]) for s in scored), _logged("Total", scored)]
        return tabulate(
            rows,
            headers="keys",
            tablefmt=self.tablefmt,
            numalign="left",
            floatfmt=".1f",
        )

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


def _logged(gw: int | str, scored: Sequence[Scored]) -> Row:
    """A row of Console.log(): the sums over `scored`, "Line" and "To line" over
    those whose line is known."""
    points = sum(s.points for s in scored)
    average = sum(s.average for s in scored)
    known = [(s.points, s.line) for s in scored if s.line is not None]
    line = sum(gain for _, gain in known) if known else None
    return {
        "GW": gw,
        "Points": points,
        "xP": sum(s.expected for s in scored),
        "Average": average,
        "Edge": points - average,
        "Line": line,
        "To line": None if line is None else sum(p for p, _ in known) - line,
    }


def _headline(gw: int, week: Week, what: str) -> str:
    hit = f", hit -{Rules().hit * week.hits}" if week.hits else ""
    chip = "" if week.chip is None else f", {CHIPS[week.chip]}"
    return f"GW {gw}: {week.expected:.1f} xP, {what}{hit}{chip}"


def _moves(week: Week, by_id: dict[PlayerId, Player]) -> list[tuple[Player, Player]]:
    """The sold and the bought player of each transfer, paired by position, FWD
    first."""

    def fwd_first(ids: tuple[PlayerId, ...]) -> list[Player]:
        return sorted(
            (by_id[i] for i in ids), key=lambda p: -position_order(p.position)
        )

    return list(zip(fwd_first(week.sells), fwd_first(week.buys), strict=True))
