#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
"""Terminal progress view of research/MASTER.md. Run: uv run research/progress.py [PATH] [--watch [SECONDS]] [--selftest]"""

import argparse
import os
import re
import shutil
import sys
import textwrap
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STATUSES = ("todo", "doing", "done", "blocked", "dropped")
COLOUR = {"done": "32", "doing": "33", "blocked": "31", "todo": "", "dropped": "2"}
MARK = {"done": "[x]", "doing": "[>]", "blocked": "[!]", "todo": "[ ]", "dropped": "[-]"}
BAR = 20


@dataclass(frozen=True, kw_only=True)
class Task:
    id: str
    text: str
    status: str
    why: str  # what blocks or drops it: "D3" from "blocked: D3"


@dataclass(frozen=True, kw_only=True)
class Decision:
    id: str
    question: str
    blocks: str


def cells(line: str) -> list[str]:
    # shortcut: splits on every pipe because no cell contains one today; handle escaped "\|" if one ever does.
    return [c.strip().replace("**", "").replace("`", "") for c in line.strip().strip("|").split("|")]


def parse(text: str) -> tuple[dict[str, str], list[tuple[str, list[Task]]], list[Decision]]:
    bullets = re.findall(r"^- \*\*(Updated|Stage|Next action):\*\* (.*(?:\n  .*)*)", text, re.M)
    state = {key: " ".join(value.split()) for key, value in bullets}
    phases: list[tuple[str, list[Task]]] = []
    decisions: list[Decision] = []
    for line in text.splitlines():
        if m := re.match(r"### (Phase \d+: [^(]+)", line):
            phases.append((m[1].strip(), []))
        elif re.match(r"\| T\d+\.\d+ \|", line):
            c = cells(line) + [""] * 5  # pad so a short row fails the status check, not an IndexError
            status, _, why = c[4].partition(":")
            if status.strip() not in STATUSES or not phases:
                sys.exit(f"progress.py: unknown status {c[4]!r} (or row outside a phase) in row:\n{line}")
            phases[-1][1].append(Task(id=c[0], text=c[1], status=status.strip(), why=why.strip()))
        elif re.match(r"\| D\d+ \|", line):
            c = cells(line) + [""] * 3
            decisions.append(Decision(id=c[0], question=c[1], blocks=c[2]))
    return state, phases, decisions


def paint(s: str, code: str, colour: bool) -> str:
    return f"\033[{code}m{s}\033[0m" if colour and code else s


def cut(s: str, n: int) -> str:
    return s if len(s) <= n else s[: max(n - 1, 0)] + "…"


def render(text: str, colour: bool, width: int) -> str:
    state, phases, decisions = parse(text)
    title = m[1] if (m := re.search(r"^# (.+)", text, re.M)) else "MASTER.md"
    out = [paint(title, "1", colour)]
    out += [textwrap.fill(f"{k}: {v}", width, subsequent_indent="  ") for k, v in state.items()]

    name_w = max([len(name) for name, _ in phases] + [5])

    def summary(name: str, tasks: list[Task]) -> str:
        n = Counter(t.status for t in tasks)
        fill = BAR * n["done"] // len(tasks) if tasks else 0
        extra = "".join(f"  {n[s]} {s}" for s in ("doing", "blocked") if n[s])
        return f"{name:<{name_w}}  [{'#' * fill}{'.' * (BAR - fill)}] {n['done']:>2}/{len(tasks):<2}{extra}".rstrip()

    out += [""] + [summary(name, tasks) for name, tasks in phases]
    out.append(paint(summary("Total", [t for _, tasks in phases for t in tasks]), "1", colour))

    for name, tasks in phases:
        out += ["", paint(name, "1", colour)]
        for t in tasks:
            head = f"  {t.id:<5} {MARK[t.status]} "
            tail = f"  ({t.status}: {t.why})" if t.why else ""
            out.append(paint(head + cut(t.text, width - len(head) - len(tail)) + tail, COLOUR[t.status], colour))

    out += ["", paint(f"Open decisions ({len(decisions)})", "1", colour)]
    for d in decisions:
        head, tail = f"  {d.id:<4} ", f"  blocks: {d.blocks}"
        out.append(head + cut(d.question, width - len(head) - len(tail)) + tail)
    return "\n".join(out)


SAMPLE = """# Sample
- **Updated:** 2026-01-01.
- **Next action:** answer D1
  and go.
| D1 | Use `scipy`? | T2.1 | Yes |
### Phase 1: first (PLAN.md)
| T1.1 | `a.py`: build | | **Gate:** x | done | |
| T1.2 | b | T1.1 | y | todo | jb |
### Phase 2: second
| T2.1 | c | D1 | z | blocked: D1 | |
"""


def selftest() -> None:
    state, phases, decisions = parse(SAMPLE)
    assert state == {"Updated": "2026-01-01.", "Next action": "answer D1 and go."}, state
    assert [(name, [t.status for t in ts]) for name, ts in phases] == [
        ("Phase 1: first", ["done", "todo"]),
        ("Phase 2: second", ["blocked"]),
    ], phases
    assert phases[0][1][0].text == "a.py: build" and phases[1][1][0].why == "D1"
    assert decisions == [Decision(id="D1", question="Use scipy?", blocks="T2.1")]
    assert "1/3" in render(SAMPLE, True, 60)
    try:
        parse(SAMPLE.replace("| todo |", "| finished |"))
    except SystemExit as e:
        assert "finished" in str(e.code)
    else:
        raise AssertionError("unknown status was accepted")
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", nargs="?", type=Path, default=Path(__file__).resolve().with_name("MASTER.md"))
    ap.add_argument("--watch", nargs="?", const=2.0, type=float, metavar="SECONDS")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    colour = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    try:
        while True:
            screen = render(args.path.read_text(encoding="utf-8"), colour, shutil.get_terminal_size().columns)
            if args.watch is None:
                return print(screen)
            print("\033[2J\033[H" + screen, flush=True)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
