# Master plan and tracker

Goal (jb): finish in the top 1% of FPL managers in about 95% of seasons.

This file is the entry point. It says where the work stands, what is next,
who owns it and what is waiting for a decision. It does not repeat the
other documents:

- **PLAN.md**: what each phase builds, with formulas and gates.
- **DESIGN.md**: how the parts fit, and the assumptions.
- **LEDGER.md**: every experiment run, with its script and result.
- **PROTOCOL.md**: the rules for model tests and the holdout.

Statuses: `todo`, `doing`, `done`, `blocked` (names what blocks it),
`dropped` (names why).

## 1. State (rewrite this block at the end of every session)

- **Updated:** 2026-12-04.
- **Stage:** phases 3 and 8 are done, committed and pushed. Phase 4:
  the gate passes (chips add 69.7 points per chip set, SE 17.6; LEDGER.md
  row "chips on the scoreboard"). T4.0, T4.1 and T4.3 are done and
  committed. T4.2 (the tool reads the chips in hand and prints the chip
  to play) is not started and is blocked (D23): jb defers the work on
  the login. Phase 4 stays open on T4.2 only. Phase 7 (D25): T7.1 is done
  and A9 passes: the availability rule adds 0.730 points a gameweek
  (SE 0.244) in the replay (LEDGER.md row "availability rule in the
  replay").
  T7.2 is built and its tests pass: `fpl update` stores FPL's chance of
  playing and `with_xp` scales `xP_gw` by the rule. Phase 7 is done and
  committed (2026-12-04, D27); not pushed. T7.2 runs on jb's data after
  `fpl update` (2026-12-04): of 676 players 199 have a chance below 1
  and 179 have 0; a player with chance 0 has xP 0.0 for the next gameweek.
  Phase 5 is closed and committed (2026-12-04, D30); not pushed. T5.1 is
  done and A10 fails: the six-week plan gains 0.000 points a gameweek on
  the yardstick "flags" (SE 0.070) against a gate of 1.0 (LEDGER.md row
  "six-week plan in the replay"). The run took 18 minutes after
  PROTOCOL.md A11 cut it to 3 paths and 2 decays (D29). T5.2 (betting
  odds) is dropped. The tool keeps its three-week plan; `plan()` keeps
  the exact speed-up `planner._useful`.
- **Next action:** phase 6 (PLAN.md section 7), T6.1, or the open
  question of section 2; jb says which. Size every run to under about
  30 minutes before it starts (D29).
- **In progress:** nothing running. No worker is active.
- **Not committed:** nothing. Not pushed: the commits of phases 7 and 5.
- **Outside the repo:** the manager sample,
  `.cache/model_eval/managers/history.jsonl` (not in git; it cannot be
  redrawn, see DATA.md section 7); the replay data,
  `.cache/model_eval/season/weeks.jsonl` (not in git; rebuilt in under a
  minute by `uv run python -m research.pipeline.export`).

## 2. Decisions

Open, waiting for jb: (1) build the chips for `fpl shadow` now, with the
chips in hand taken from the season's chip list of `bootstrap-static` less
the chips in `decisions.jsonl`, and leave `fpl team` without chips until
the login work (this would close phase 4 but for the `my-team` part)?

Decided:

| Date | Decision |
|---|---|
| 2026-12-03 | The optimizer is rebuilt from zero; the old search is deleted (jb) |
| 2026-12-03 | Odds data may be used (jb) |
| 2026-12-03 | Every phase gets a detailed plan before any build (jb) |
| 2026-12-03 | "Solid" means about 95% of seasons (jb). Reported as a chance with an interval (D4) |
| 2026-12-03 | D3: phase 1 starts; one task per subagent (jb) |
| 2026-12-03 | D14: T1.3 is committed on `main` (`f8dfecc`). History stays linear: no merge commits (jb) |
| 2026-12-03 | D11: the research files are committed, except the 7 scripts in D16 (jb) |
| 2026-12-03 | D1: scipy is a runtime dependency of the tool (jb) |
| 2026-12-03 | D2: the planner module is `lazyfpl/domain/planner.py` (jb) |
| 2026-12-03 | D4: the target is reported as "chance of top 1%, with an interval", not a flat 95% (jb) |
| 2026-12-03 | D5: the forward log is kept on paper first, not with the real team (jb) |
| 2026-12-03 | D6: a short PROTOCOL.md amendment comes before a phase that changes the forecast model (T5.1, T7.1). Phase 6 changes the objective; its gate in PLAN.md is enough (jb) |
| 2026-12-03 | D7: without `fpl login`, `fpl team` stops with one line that says to run `fpl login`. No assumed sell prices or free transfers. `fpl squad` needs no login (jb) |
| 2026-12-03 | D9, D15: the names `MASTER.md`, `DESIGN.md` and `rankreport.py` stay (jb) |
| 2026-12-03 | D10: jb downloads the odds files only when T5.1 passes its gate (jb) |
| 2026-12-03 | D12: ports and adapters stay, with three rules (DESIGN.md section 10). The solver is not passed in: `domain/planner.py` imports scipy, as it imports numpy. No `adapters/highs.py` (jb) |
| 2026-12-03 | D13, D16: one tooling rule. Everything is strict except `research/harness/` (old, frozen experiments), `research/scratch/` (throwaway) and `research/progress.py` (a viewer). New research code lives in `research/pipeline/`. `pyproject.toml`, the pre-commit hooks and CI use the same three paths (jb) |
| 2026-12-03 | D8: no separate parity test (jb: keep code to what has real value). The port matched the research forecast to 1.19e-12 (LEDGER.md, Phase 4), the golden tests pin the production forecast since, and T2.3 compares picks with production on 20 cutoffs |
| 2026-12-03 | **Backwards compatibility may be broken (jb).** The rebuild is a full shift: CLI output, golden files, the stored snapshot format, ports and module layout may all change. No shims, no old path kept alive |
| 2026-12-03 | All new code, research included, passes the strict tooling with no exceptions: ruff ALL, ty, no suppression comments, fast regression tests (jb) |
| 2026-12-03 | Data crossing a boundary is validated by pydantic in the adapter; no hand-written validation; transform to DTOs after (jb). Task T1.3 |
| 2026-12-03 | D17 (T2.6): go for phase 3, then chips in phase 4 (jb). Taken knowing the scoreboard (LEDGER.md row "scoreboard (phase 2)"): with no chips, `milp` ends 279.6 points a season below the top-1% line (95% interval 80.2 to 479.1 below), no path of 16 is above it in any season, and the target asks for a mean edge of +234.7. `milp` beats `tool` by 84.9 points a season. No planned phase has shown a gain that closes the rest |
| 2026-12-03 | D18: the T3.5 gate is accepted (jb). `planner` minus `tool`: +2.339 realised points a gameweek, +4.335 on `base`, +4.595 on `flags`. `fpl team` within 30 s was not timed end to end; one solve took 0.2 to 1.4 s on recorded problems |
| 2026-12-03 | D19: `fpl team --top N` is left out until it is missed (jb) |
| 2026-12-03 | D20: phase 3 is committed to `main` (jb). Four commits by part, not one per task: `usecases.py` and `models.py` carry changes of several tasks |
| 2026-12-03 | D21: phase 8 is committed to `main` (jb) |
| 2026-12-03 | D22: one public GET confirmed the standings shape (jb allowed it): `standings.results[]` has 50 rows a page with an integer `total`, in falling order, and the adapter's model reads it. `rank` repeats for tied managers, so the line is read by place on the page, not by `rank` |
| 2026-12-03 | D23: `fpl team` keeps the private team behind `fpl login`; the login is not dropped and the public team does not come back (jb). The login flow of the command line must work without a flaw before more is built on `my-team`; that may need research first. jb defers this work, and T4.2 (chips in hand from `my-team`) waits for it |
| 2026-12-03 | D24: no change to the forecast from the captain case (jb: note it and move on). On jb's live data the forecast put a midfielder of a team in 19th place first of all players (6.237 for the next match; he scores 4.250 a game this season, 6.184 the season before). On the dev cutoffs players whose points per appearance fell by 1.5 or more are over-rated by +0.122 (SE 0.078), and those among the top tenth of forecasts are not (−0.207, SE 0.290); the top pick of a gameweek scores 7.561 against a forecast of 7.421. Shorter half-lives change the dev MSE by −0.089% to +0.058%, far below the 0.5% of PROTOCOL.md. League place is not added as a feature: team goals for and against are in the forecast already (LEDGER.md row "fallers") |
| 2026-12-03 | D25: on to the next phase (jb). Phase 7 starts while T4.2 waits (D23). Red-card risk is not modelled as a trait of a player (LEDGER.md row "red cards": no repeat by player or by opponent); the ban after a red card is covered by the availability rule of phase 7 |
| 2026-12-03 | D26: the gate of PROTOCOL.md A9 stands (realised points and the yardstick "flags" decide, the yardstick "base" is reported only) and the T7.1 run is allowed (jb) |
| 2026-12-04 | D27: commit phase 7 and start phase 5 (jb) |
| 2026-12-04 | D28: the gate of PROTOCOL.md A10 stands (1.0 or more per gameweek on the yardstick "flags", realised points not negative, "rule" and "base" reported only) and the T5.1 run is allowed, on 8 paths (jb) |
| 2026-12-04 | D29: a pipeline of 2 hours per run is not acceptable; the T5.1 run is stopped and the six-week solve is made faster first (jb) |
| 2026-12-04 | D30: phase 5 ends after the failed gate of T5.1; T5.2 (betting odds) is dropped and the phase 5 work is committed (jb) |

## 3. Tasks

Order: phase 1, 2, 3, 8, 4, 7, 5, 6 (PLAN.md section 10). A phase starts
only when the gate of the phase before it is met or jb waives it.

### Phase 1: rank lines (PLAN.md section 2)

| ID | Task | Needs | Done when | Status | Owner |
|---|---|---|---|---|---|
| T1.1 | `research/pipeline/ranklines.py`: sample, fetch, store without ids | D3 | `.cache/model_eval/managers/history.jsonl` has 5,000 rows | done | Opus worker |
| T1.2 | `research/pipeline/rankreport.py`: lines per season, repeat table, DATA.md section, LEDGER row | T1.1 | `research/results/ranklines.json` exists; the three checks in PLAN.md pass | done | Opus worker |
| T1.3 | Pydantic at the `fpl_api` boundary: `FplSource` returns validated DTOs, no hand-written validation (rule 13) | | The task check passes; same snapshot as before on the real history files; on `main` | done | Opus worker |

### Phase 2: scoreboard (PLAN.md section 3)

| ID | Task | Needs | Done when | Status | Owner |
|---|---|---|---|---|---|
| T2.1 | Rewrite `scratch/season_sim.py` as strict modules. T2.1a: `research/pipeline/weeks.py` and `export.py`, the replay data from the frozen harness (GW1-38 of the dev seasons, 2025-26 GW1-19). T2.1b: `season.py`, the engine | | `uv run python -m research.pipeline.season`: 6,203 points over the 98 dev gameweeks from GW6 | done | Opus workers (2) |
| T2.2 | Real prices (`Player.cost`, the snapshot's `now_cost`), sell rule (half the rise), banked transfers (cap 2; 5 from 2024-25): `Rules(real_prices, bank, hits)`. `Rules()` stays the old rules, so the 6,203 check keeps running | T2.1 | A tiny test per rule passes | done | Opus worker |
| T2.3 | Policy `tool` (`research/pipeline/tool.py`): today's decision rule, checked against production by `toolcheck.py` | T2.1 | `uv run python -m research.pipeline.toolcheck`: same squad, XI and captain as `transfer` and `best_lineup` on 20 of 20 gameweeks | done | Opus worker |
| T2.4 | 16 seeded paths; columns; `research/results/scoreboard.json`; table (`research/pipeline/scoreboard.py`) | T1.2, T2.2, T2.3 | Table printed for `tool` and `milp`; LEDGER row | done | Opus worker |
| T2.5 | Parity test: research forecast = production forecast on one cutoff | | | dropped: D8, T2.3 covers it | |
| T2.6 | jb reads the scoreboard: go or no-go | T2.4 | Decision written in section 2 | done: go (D17) | jb |

### Phase 3: the new planner (PLAN.md section 4, DESIGN.md sections 4 and 10)

| ID | Task | Needs | Done when | Status | Owner |
|---|---|---|---|---|---|
| T3.1 | Value objects `Problem`, `Candidate`, `Plan`, `Week`, `Rules`, `Weights` in `lazyfpl/domain/planner.py` | T2.6 | Frozen, keyword-only, turn into JSON | done | Main session |
| T3.2 | `plan()`: builds the MILP and solves it with `scipy.optimize.milp` | T3.1 | `uv run pytest tests/test_planner.py -q`: the four tests in PLAN.md section 4 pass with the real solver; the optimum equals a brute force over every squad of a 20-player pool | done | Opus worker |
| T3.3 | `expected_points` returns xP per gameweek; `Player.xP_gw` | | Sum over weeks equals today's `xP` on the golden data | done | Opus worker |
| T3.4 | Split in three. T3.4a: the use case `usecases.plan()` returns a `Plan` (`--include`, `--exclude` as hard constraints; `Problem.include`). T3.4b: `fpl team` and `fpl squad` only print the plan; old search deleted (`optimizer.py`, `transfer.py`, `squad.py`, `toolcheck.py`); goldens regenerated. T3.4c: `fpl team` stops without login (D7); the public team source is deleted | T3.2, T3.3 | `rg` finds no import of `optimizer` or `transfer`; golden tests pass | done | Opus workers (3) |
| T3.5 | Scoreboard policy `planner` (`research/pipeline/shipped.py`) calls the shipped code | T3.2, T2.4 | **Gate:** beats `tool` by 1.0 per GW or more on both yardsticks; `fpl team` answers within 30 s | done: gate accepted (D18) | Opus worker |

### Phase 8: forward log (PLAN.md section 9)

| ID | Task | Needs | Done when | Status | Owner |
|---|---|---|---|---|---|
| T8.1 | A shadow team on paper (D5). T8.1a: `lazyfpl/domain/shadow.py`: `Decision`, the sell rule, the step to the next decision, the real scoring. T8.1b: the store `decisions.jsonl`, the use case and `fpl shadow`; it refuses after the deadline | T3.4 | One line per gameweek; a test for the refusal | done | Opus workers (2) |
| T8.2 | T8.2a: the API gives `average_entry_score`, `finished`, `total_players` and the standings call. T8.2b: `fpl log` scores finished weeks against the average and the gain of the live 1% line | T8.1 | Prints one row per logged gameweek | done | Opus workers (2) |

### Phase 4: chips (PLAN.md section 5)

| ID | Task | Needs | Done when | Status | Owner |
|---|---|---|---|---|---|
| T4.0 | Chip rules per season from the snapshots and the official pages | | DATA.md section 8 | done | Opus worker |
| T4.1 | Chip variables and reserve values in the planner. The tests (brute force over every squad and every way to play the chips) are by one worker, the program by another | T3.5 | `uv run pytest tests/test_planner.py -q`: a test per chip and the brute-force cases pass | done | Opus workers (2) |
| T4.2 | Read the chips in hand from `my-team`; `fpl team` and `fpl shadow` pass them and print the chip played; `Decision` gets a chip field | T4.1 | Field shape confirmed on a real response | blocked: the login work, deferred by jb (D23) | |
| T4.3 | T4.3a: the replay engine plays chips by each season's rules (PLAN.md section 5). T4.3b: the policy passes the chips in hand; reserves tuned leaving one season out; scoreboard run | T4.1 | **Gate:** 20 points or more per chip set, paired, with its SE | done: gate passes, +69.7 per chip set (SE 17.6) on 4 paths | Opus workers |

### Phase 7: injury flags (PLAN.md section 8)

| ID | Task | Needs | Done when | Status | Owner |
|---|---|---|---|---|---|
| T7.1 | One replay with the fixed rule | T3.5, PROTOCOL amendment | **Gate:** PROTOCOL.md A9: not negative in realised points and on the yardstick "flags"; LEDGER row | done: A9 passes, +0.730 a gameweek realised (SE 0.244), +1.611 on "flags" (SE 0.058) | Opus worker |
| T7.2 | Store the flag in `populate.py`; multiply `xP_gw` | T7.1 passes | Golden tests pass | done: runs on jb's data | Opus worker |

### Phase 5: forecasts 4 to 8 weeks out (PLAN.md section 6)

| ID | Task | Needs | Done when | Status | Owner |
|---|---|---|---|---|---|
| T5.1 | One model per week ahead (1 to 8); decay tuned leaving one season out | T3.5, PROTOCOL amendment | **Gate:** PROTOCOL.md A10: 6 weeks beats 3 by 1.0 per GW or more on the yardstick "flags", not negative in realised points | done: A10 fails, +0.000 a gameweek on "flags" (SE 0.070), +1.003 realised (SE 0.950), 3 paths | Opus worker |
| T5.2 | Team ratings from betting odds | T5.1 passes, then jb downloads the odds files | Same gate, plus the PROTOCOL adoption rule on weeks 1 to 3 | dropped: T5.1 failed its gate, so the odds files are not downloaded (D10, D30) | |

### Phase 6: play against the field (PLAN.md section 7)

| ID | Task | Needs | Done when | Status | Owner |
|---|---|---|---|---|---|
| T6.1 | Variance term in the objective; kappa tuned leaving one season out | Mean edge to the line above zero | **Gate:** share of paths above the line rises in the left-out seasons | todo | |

## 4. Rules for every worker

1. **Holdout.** Never read rows or snapshots of 2025-26 GW20-38 or of
   2026-27. Replays use 2022-23, 2023-24, 2024-25 and 2025-26 GW1-19.
2. **Data stays out of git.** It lives in `.cache/model_eval/`.
3. **Every number names its script.** After each experiment add one row
   to LEDGER.md.
4. **PROTOCOL.md changes only by an appended amendment.**
5. **Tuned numbers are tuned leaving one season out.**
6. **A change counts only when both yardsticks and the paired paths
   agree.**
7. **Tests:** tiny, real solver, no mocks. Run only the test files that
   cover the change, never the whole suite.
8. **Code:** frozen keyword-only dataclasses for values; smallest diff;
   a known limit gets a `shortcut:` comment.
9. **Search with `rg`**, not `grep`, `find` or `ls`.
10. **No commit, push or network call outside the task without jb's
    word.** No AI attribution in commits.
11. **Research scripts run from the repo root:**
    `uv run --no-project --with numpy --with scipy python -I <script>`.
    That is for the old scripts in `research/harness/` and
    `research/scratch/`. Modules in `research/pipeline/` run with
    `uv run python -m research.pipeline.<name>`.
12. **Strict tooling, no exceptions.** ruff ALL, ty,
    `scripts/check_suppressions.py`: no `noqa`, no `type: ignore`, no
    `Any`, no `cast`. New research code goes in `research/pipeline/`,
    which CI and the hooks check. Only `research/harness/`,
    `research/scratch/` and `research/progress.py` are left out; do not
    add new code there.
13. **Pydantic at the boundary.** An adapter validates outside data
    with a pydantic model before it returns. No `field_validator`, no
    `isinstance` or `int(str(...))` checks. A source quirk is a type in
    a private wire model, then a typed transform to the DTO.
14. **Backwards compatibility may be broken.** Do not add shims or
    keep an old path alive. Say in the report what breaks.

## 5. From a task row to a build

A row in section 3 is not buildable yet. The main session turns it into
a work order when its needs are met, not earlier: a work order written
early goes stale when the tasks before it change the code.

**Ready check. All five must hold before a worker starts:**

1. Every entry under "Needs" is done or decided.
2. The contract is in the code: signatures, types and docstrings, with
   empty bodies.
3. "Done when" is one command that fails now and passes when the task
   is done.
4. The change fits one worker: at most 3 source files, plus their
   test files, and about 300 lines. Larger: split the row first.
5. The files it may touch are listed, and no running task touches them.

**Steps:**

1. The main session writes the contract and the failing test (points 2
   and 3).
2. The main session fills the brief below and starts one worker, with
   the model set explicitly.
3. The worker builds, runs the command and reports.
4. The main session reruns the command itself, reads the diff, and
   compares `git diff --stat` with the allowed files. A report is not
   proof.
5. Pass: set the status to `done`; add the LEDGER row for an experiment.
   Fail: one follow-up to the same worker with the failing output. A
   second fail returns the task to the main session to cut it smaller.

**Which model builds what:**

| Who | Kind of task | Tasks |
|---|---|---|
| Opus | maths, game-rule logic, experiments, a judgement call | T1.2, T2.2, T2.3, T2.4, T3.2, T3.5, T4.1, T4.3, T5.1, T5.2, T6.1, T7.1 |
| Sonnet | an exact spec, mechanical work | T1.1, T2.1, T2.5, T3.3, T3.4, T4.2, T7.2, T8.1, T8.2 |
| Main session | contracts and checks | T3.1, every ready check, every gate reading |
| jb | go or no-go | T2.6, section 2 |

**Where a worker runs:**

- Research tasks (`research/`): in the main checkout, one at a time. The
  data cache is only there.
- Tool tasks (`lazyfpl/`, `tests/`): each in its own git worktree and
  branch. Nothing reaches `main` without jb's word, and history stays
  linear: no merge commits. The worktree is a
  sibling directory (`../lazyFPL-<task>`), never inside the repo: `ty
  check` and pytest in the main checkout would read its files. It uses
  the main checkout's `.venv` with `PYTHONPATH=<worktree>`. The worker
  stages its files and does not commit: the pre-commit hook runs
  `uv run` and the whole suite.
- Two workers run at the same time only when their file lists do not
  overlap.

**Brief. Copy into the worker's prompt and fill the brackets:**

    Task [ID] from research/MASTER.md, in [repo path or worktree path].
    Read first: research/MASTER.md section 4 (rules), research/PLAN.md
    section [n], research/DESIGN.md section [n], [contract file:line].
    Build: [the task row's text].
    Done when this passes: [the one command].
    You may change only: [files].
    Do not: commit to main; push; read holdout data; change the
    contract or the test. If the contract is wrong, stop and say why.
    Report back: files changed, each command run with its output,
    numbers only from command output, what you did not check.

A worker does not edit this file.

## 6. Session protocol

**Start:**

1. Read section 1 and section 2 of this file.
2. Run `git status --short` and compare with section 1.
3. Pick the first task whose needs are all met.

**End, before closing:**

1. Set the status and owner of every task touched.
2. Rewrite section 1: stage, next action, in progress, uncommitted files.
3. Move answered decisions to "Decided" with the date.
4. Add one line to section 9.
5. Experiments: LEDGER.md row. Facts to keep across projects: rekal.
6. Copy anything still needed from `/tmp` into `research/scratch/`.

## 7. Where things live

| What | Where |
|---|---|
| Tool | `lazyfpl/` (domain, application, adapters, `cli.py`) |
| Tool tests | `tests/`; CLI goldens in `tests/golden/` (`UPDATE_GOLDEN=1`) |
| Research pipeline (strict, tested, checked in CI) | `research/pipeline/` |
| Old research harness (frozen experiments, not checked) | `research/harness/` |
| Exploratory scripts and their JSON | `research/scratch/` |
| Kept results | `research/results/` |
| Replay data (one table per gameweek deadline) | `.cache/model_eval/season/weeks.jsonl`; `uv run python -m research.pipeline.export`; models in `research/pipeline/weeks.py` |
| Season simulator and its old-rule check (6,203) | `research/pipeline/season.py`; `uv run python -m research.pipeline.season` |
| Policy `tool`: the old decision rule, kept as the baseline (its check against the old production code, `toolcheck.py`, was deleted with that code in T3.4b after 20 of 20 gameweeks agreed) | `research/pipeline/tool.py` |
| Forward log of the shadow team (phase 8) | `<FPL_DATA>/decisions.jsonl`; `fpl shadow` writes a gameweek, `fpl log` scores the finished ones; `lazyfpl/domain/shadow.py` |
| Chips: rules per season, the replay policy and the gate run | DATA.md section 8; `research/pipeline/shipped.py` `ChipPick`; `uv run python -m research.pipeline.chips` (about 21 minutes on 6 cores, after the scoreboard); `research/results/chips.json` |
| Planner (shipped) and the scoreboard policy `planner` that calls it | `lazyfpl/domain/planner.py`; `research/pipeline/shipped.py` |
| Scoreboard | `research/results/scoreboard.json`; `uv run python -m research.pipeline.scoreboard` (about 7 minutes on 10 cores; 80 seconds before the policy `planner` was added) |
| Old season simulator (exploratory, frozen) | `research/scratch/season_sim.py EXP` |
| Planner prototype (timing only, reference for T3.2) | `research/scratch/planner_proto.py` |
| Data caches, not in git | `.cache/model_eval/` (`fplcache/` snapshots, later `managers/`) |
| Progress view of this file | `uv run research/progress.py` or `./research/progress.py` (`--watch` redraws) |
| Manager sample (5,000 histories, no ids) | `.cache/model_eval/managers/history.jsonl`; `uv run python -m research.pipeline.ranklines` |
| Rank lines per season | `research/results/ranklines.json`; `uv run python -m research.pipeline.rankreport`; DATA.md section 7 |
| Prior work and sources | `research/PRIOR-ART.md` (section 10 is the latest survey) |

## 8. Done so far

| Date | What | Record |
|---|---|---|
| 2026-12-02 | Literature re-survey for new ideas | PRIOR-ART.md section 10 |
| 2026-12-02 | Season simulator and eight experiments | LEDGER.md rows "max score", "season simulator" |
| 2026-12-03 | Phase plan, reviewed by a second model, then rewritten with details | PLAN.md |
| 2026-12-03 | Planner prototype: solve times at 3 and 6 weeks | PLAN.md section 4 |
| 2026-12-03 | Design document with 31 assumptions | DESIGN.md |
| 2026-12-03 | Phase 1: top-1% line per season (2,511, 2,521, 2,482, 2,505, 2,316 for 2021/22 to 2025/26) and the repeat table | DATA.md section 7, LEDGER.md row "manager rank lines" |
| 2026-12-03 | T1.3: pydantic at the `fpl_api` boundary. Same snapshot as before on the real history files (163,072 games, same hash) | commit `f8dfecc` |
| 2026-12-03 | Phase 2: strict season simulator (reproduces the old 6,203), real prices and sell rule, policy `tool` checked against production, scoreboard over 16 paths. `milp` ends 279.6 points a season below the top-1% line with no chips | LEDGER.md row "scoreboard (phase 2)", `results/scoreboard.json` |
| 2026-12-03 | Phase 3: the planner (`lazyfpl/domain/planner.py`), one program over the lookahead; xP per gameweek; `fpl squad` and `fpl team` print its plan; the old search and the public team source deleted. On the scoreboard `planner` beats `tool` by 2.339 points a gameweek and ties `milp` (+0.021, SE 0.251); it ends 284.7 points a season below the top-1% line with no chips | LEDGER.md row "scoreboard: planner (T3.5, T3.5b)" |
| 2026-12-03 | Phase 8: the forward log. The tool carries a shadow team on paper: `fpl shadow` records its decision before each deadline, `fpl log` scores finished gameweeks by the real rules against the average manager and the gain of the top-1% line | PLAN.md section 9 |
| 2026-12-03 | Phase 4 (but for T4.2): chips in the planner and in the replay. On 4 paths chips add 69.7 points per chip set (SE 17.6) and 88.2 per whole season; the planner's edge to the top-1% line goes from −286.6 to −198.4 | LEDGER.md row "chips on the scoreboard (T4.3, the phase 4 gate)" |
| 2026-12-03 | Two checks of the forecast on jb's questions, no change from either: red cards (4.1 per 1,000 appearances, no repeat by player or opponent; the match after a red card is over-forecast by 1.775 points, which phase 7 covers) and players whose level fell against the season before (D24) | LEDGER.md rows "red cards" and "fallers" |
| 2026-12-03 | T7.1: the availability rule in the replay. The shipped planner on the forecast times 1 − (1 − chance) × ρ scores 0.730 points a gameweek more than on the forecast alone (SE 0.244; 27.7 points over a season), and A9 passes | LEDGER.md row "availability rule in the replay (T7.1, PROTOCOL.md A9)", `results/availability.json` |
| 2026-12-04 | Phase 7 committed; T7.2 checked on jb's data. T5.1: planning six weeks on one ridge per week ahead gains nothing over three weeks (+0.000 a gameweek on the yardstick "flags", SE 0.070), and A10 fails. `plan()` drops needless players first: 1.22 times faster on six weeks, exact | LEDGER.md rows "six-week plan in the replay (T5.1, PROTOCOL.md A10 and A11)" and "planner solve time", `results/horizon.json` |

## 9. Session log

| Date | Session did | Left open |
|---|---|---|
| 2026-12-03 | Wrote PLAN.md, DESIGN.md and this file. No build | D1 to D12 |
| 2026-12-03 | Phase 1 with three Opus workers, one task each: T1.1, T1.2, T1.3 done and committed. Rules 12 to 14 added. Every decision closed; tooling scope set (`research/pipeline/` is strict) | nothing |
| 2026-12-03 | Phase 2 with five Opus workers, one task each: T2.1a, T2.1b, T2.2, T2.3, T2.4 done and checked; scoreboard run; D17: go; phase 2 committed | nothing |
| 2026-12-03 | Phase 3 with Opus workers, one task each: T3.2, T3.2b, T3.3, T3.4a, T3.4b, T3.4c, T3.5, T3.5b; contracts and tests by the main session (T3.1). Tool tasks ran in the main checkout with file lists that did not overlap, not in worktrees | nothing; D18 to D20 answered, phase 3 committed |
| 2026-12-03 | Phase 8 with Opus workers, one task each: T8.1a, T8.1b, T8.2a, T8.2b; PLAN.md section 9 rewritten for a shadow team (D5) before the build | nothing; D21 and D22 answered, phase 8 committed. Not run on real data yet |
| 2026-12-03 | Phase 4 with Opus workers: T4.0, T4.1 (tests by one worker, program by another), T4.1c (timings), T4.3a (the same split), T4.3b code. The gate run is not started | T4.2. The runs are done (jb allowed them): the gate passes; phase 4 is committed |
| 2026-12-03 | Questions from jb on the forecast: red cards, opponent strength, one captain pick (D24). D23: the private team stays, the login work is deferred, T4.2 waits. Phase 7 started: PROTOCOL.md A9, T7.1 code by one Opus worker | T4.2 (blocked); chips for `fpl shadow`; the gate of A9 and the T7.1 run wait for jb |
| 2026-12-04 | Phase 7 committed (D27). Phase 5: PROTOCOL.md A10 and A11, T5.1 code and the planner speed-up by Opus workers, one task each. The run was stopped twice at 2.5 hours (D29), then made smaller and run once. Phase 5 closed and committed (D30) | T4.2 (blocked); chips for `fpl shadow`; nothing pushed since phase 4 |
