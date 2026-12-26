# SWE plan: steps 1 to 4 of the design

> **For agentic workers:** use superpowers:executing-plans or superpowers:subagent-driven-development, one task at a time. The check boxes show the progress.

**Goal:** the project world, the formulas T1 to T4, all baselines, and the check of the room. PPO (step 5) has its [own plan](plan-ppo.md).

**Architecture:** one simulator in PyTorch plays many projects at once, as tables with the runs as their first axis. The clock goes from one finished job to the next. Each director is a function from a `View` to one order. Hidden values are never in a `View`.

**Tools:** Python 3.11 or later, PyTorch 2.8 or later (new, group `dev`), NumPy, pytest, Ruff.

**Spec:** [design](design.md) and [theory](theory.md). Read both first.

## Rules for all tasks

- The files of the OI experiment do not change, and all its tests pass.
- No director gets a value that section 4 of the design does not list as visible.
- Commit the ranges before any baseline is tuned (task 6).
- The same seed gives the same result. Projects for tuning and for results have different seeds.
- Final numbers come from the WSL computer. The Mac runs the tests and small checks.
- Each task ends with: the new tests pass, `uv run --locked ruff check .` and `ruff format --check .` pass, all tests pass, then one commit.
- Write each test first, and see it fail.

## Files

| File | Content | Tasks |
|---|---|---|
| `src/cheap_teams/swe_rules.py` | Formulas T1 to T4 | 1 |
| `src/cheap_teams/swe_dag.py` | Ranges, random projects and teams, `World`, `View` | 2, 3, 4 |
| `src/cheap_teams/swe_belief.py` | Belief filter | 5 |
| `src/cheap_teams/swe_directors.py` | Baselines and their grids | 6, 7 |
| `scripts/simulate_swe.py` | Tuning and the check of the room | 7 |
| `tests/test_swe_theory.py`, `test_swe_dag.py`, `test_swe_belief.py`, `test_swe_directors.py` | Tests | all |
| `docs/swe/results.md` | The numbers of the check | 7 |

## Values that the design leaves open

They go into the table of ranges with the others.

| Value | Choice | Reason |
|---|---|---|
| Price of a job, compared with a draft | integration test 0.5, unit test 0.4, fix 0.5, prepare 0.5, compact 0.1 | Call limits of the OI experiment: 20, 8, 8, 8, 10 |
| Minutes, compared with a draft | 0.7, 0.6, 0.7, 0.7, 0.2 | Not known |
| Time limit of a job | 3 times its median minutes | The longest real job took 3.7 times the median |
| Chance to find a simple bug | 0.4–0.9 | OI experiment |
| Chance to find B1, B2, B3 for tiers 1 and 2 (weak kinds), 3, 4 | 0.05–0.4, 0.2–0.5, 0.4–0.7 | A general model has no special kind |
| Context: start, growth by a draft, by another job | 4K, 12K, 8K tokens, and the messages | Real prompts: median 10K to 13K, 90% below 24K |
| Price factor of a context of `L` tokens | `0.4 + 0.6·L/12K`, and the second part 3.3 times higher above 32K | Price step of Qwen |
| Ramp-up | 6K tokens, and 0.25 times the minutes of a draft | Not known |
| Odds factor of a fix: bit, best detail `g` | 1–1.5, 2–6 | OI experiment: up to 7.5 for full posts |
| Copying `ρ_0` and overload `λ_m` of a summary | One quarter, and one half, of those of a full post | Not known |
| Channel | 1K–4K tokens for each minute | Not known |
| Odds factors: a fix that sees other candidates, a test that reads posts, a unit test with mocks | 1–1.5, 1–2, 1–2 | Not known |
| Public skill score | The true log odds against the strong model, with noise of sd 0.3 | Not known |
| Compact | A flat price: a context of any length costs the same | It is one short call |

Only a report of a real bug of this module can have a useful detail for a fix. A false alarm has none.

The first `n` workers of this list of tiers are the team, so the teams are nested: 3, 2, 4, 1, 2, 1, 1, 1, 2, 3, then four times 1, 2, then 1, 3.

## Review focus

Cases that the design implies, and that are easy to get wrong. Each has a test in the named task.

1. A job still runs at the deadline: its price counts, its result does not (task 3).
2. The parent changes while a child is being written: the new version of the child is out of date, and it can be broken (task 3).
3. No money is left, but jobs still run: *wait* is possible, and the project ends (task 3).
4. A team of one worker tests its own work: the blind spot of the family applies (task 4).
5. All workers have more than 128K tokens: only *compact*, *integrate*, *wait* and *deliver* are possible (task 4).

---

### Task 1: Formulas T1 to T4

**Files:** create `src/cheap_teams/swe_rules.py`, `tests/test_swe_theory.py`

**Interfaces.** Uses `loop_chance` of `lead.py` (L1). Gives:

```python
gate_threshold(children, broken, repair, wait, wait_after, find, false) -> float
message_gain(posts, detail, overload) -> float
best_posts(detail, overload) -> int
compact_threshold(base, reset, jobs, price) -> float
depth_chance(skill, again, find, false, programs) -> float          # Q(b)
breadth_gain(skill, again, find, false, drafts, family, value, slack,
             minute, draft, test) -> float                          # draft, test: (minutes, price)
longest_time(work, path, workers) -> float
workers_needed(modules, layers, slower) -> float                    # inf if impossible
veto_bound(false, silent, workers, rounds) -> float
```

- [x] **Tests**, each against a simulation with 400,000 runs or an exact sum:
  - T1: at `p* − 0.1` the mean gain of the gate is below 0, at `p* + 0.1` above 0, by more than 4 standard errors, for `d` = 2 and 4. `p*` falls if `d`, `γ` or `c` rises. `gate_threshold(..., wait=0) < 0`. If `dγc ≤ D_1`, it is `inf`.
  - T2: `best_posts(i, λ)` is the best of 0 to 199 posts, for `i` in 0.2, 0.5, 0.9 and `λ` in 0.02, 0.1, 0.5. At `L*` both sides of compact cost the same, for 1, 3 and 6 jobs.
  - T3: `breadth_gain` is within 4 standard errors of a simulation for `(b, ρ_fam)` = (0.4, 0), (0.55, 0.3), (0.2, 1). `Q(b)` never falls in `b`. `Q` for `t` = 0.3, 0.6, 0.9 with `φ = t/3`, `a = b = 0.4`, `k = 4` is 0.46, 0.56, 0.70.
  - T4: on 500 random graphs, a busy dispatcher ends before `longest_time`. For 1 to 40 workers, "in time" is the same as `workers >= workers_needed`. For 3, 10 and 20 workers, the share of right programs that pass is below `veto_bound` + 0.01.
- [x] **Code**, then link the formulas and the tests in the [theory](theory.md).
- [x] **Commit:** `feat: add the formulas T1 to T4 of the SWE theory`

### Task 2: Random projects and teams

**Files:** modify `pyproject.toml`, `uv.lock` (`uv add --dev "torch>=2.8"`); create `src/cheap_teams/swe_dag.py`, `tests/test_swe_dag.py`

**Interfaces.** Gives:

```python
M, K = 16, 3                         # places for modules, candidates of a module
EMPTY, RIGHT, SIMPLE, LOGIC, INTERFACE, SPEED, HIDDEN = range(-1, 6)
RANGES, TIERS                        # all ranges of the design and of this plan
class Project(NamedTuple)            # graph, values, limits, and the hidden values of the project
class Team(NamedTuple)               # tier, family, price; hidden: skill, find, silent, speed, spread
draw(rng: torch.Generator, runs: int, workers: int) -> tuple[Project, Team]
```

A smaller project fills its last places with modules that are not `real`. Modules are in the order of their layers, so a parent always has a smaller number than its child.

- [x] **Tests**, on 3,000 projects:
  - 10 to 16 real modules, 3 to 6 layers, at most 3 parents. Each module after the first layer has a parent in the layer before.
  - At least 95% of the projects have a module with 4 or more children.
  - `ancestors` is the closure of `parents`. The values add up to 1. The guess of the difficulty is right in 0.70 ± 0.02 of the modules.
  - 20 workers have 9, 7, 3 and 1 of the four tiers. The first 5 workers of a team of 20 have the same tiers as a team of 5. No cheap worker costs more than one tenth of the strong model.
  - `find[state] >= false` for each worker and each state.
  - Money and deadline are the same for each `workers`, with the same seed. (Draw the project before the team.)
- [x] **Code.** Draw everything without a loop over the projects.
- [x] **Commit:** `feat: draw random projects and teams for the SWE simulation`

### Task 3: The world with its basic jobs

**Files:** modify `src/cheap_teams/swe_dag.py`, `tests/test_swe_dag.py`

**Interfaces.** Gives:

```python
DRAFT, JOIN, UNIT, FIX, INTEGRATE, WAIT, DELIVER   # JOIN is the integration test
ITEM: dict[tuple[job, module, slot], int]          # one number for each job and target
class View(NamedTuple)                             # section 4 of the design
class Result(NamedTuple)                           # score, money, minutes, objective
class World:
    __init__(project, team, rng); view() -> View; items() -> [run, item]
    step(item, worker); done: [run]; result() -> Result
play(project, team, policy, rng) -> Result         # policy: View -> order
```

Rules that the design does not say in full:

- The result of a job is drawn at its start, from the version at that time, and shown at its end. A verdict about a version that is replaced meanwhile is lost.
- A draft takes a free place. A fix writes a new version in the place of its candidate. The integrated version stays the old one until the next *integrate*.
- A fix needs a reported bug or an out-of-date mark. An integration test needs that the newest version is integrated, and all ancestors too.
- A unit test does not find B2 (`INTERFACE`). In this task, a fix knows only the verdict (bit).
- Mask a test if its module has only this one integrated version and the money after the test pays for no fix.

- [x] **Tests:**
  - Random orders with 1, 5 and 20 workers: money and minutes never go below 0, each project ends, *wait* is masked if no job runs, no place that is not real gets work, and *deliver* is always possible.
  - The same seed gives the same `Result`.
  - All modules right gives score 1. A wrong module 0 takes away its own value and that of all its descendants, and nothing else.
  - A new version of a parent breaks the share `γ` of right children (± 0.01, 20,000 runs), marks all children with work, and does nothing to other modules.
  - A parent that changes during a draft: the child is out of date and breaks with chance `γ`.
  - An integrated candidate cannot be integrated again. Another one cannot replace it before a new version or a new verdict.
  - An integration test of a right module with a wrong ancestor reports a bug with chance `1 − (1 − φ)(1 − ψ)`.
  - No result: the job takes 3 times its median minutes, costs its price, and changes nothing.
  - Deadline during a job: `result()` has its price, and not its program. The minutes are the deadline.
  - No money and one job runs: *wait* is possible, and after it the project can end.
  - One module and one worker, draft, test, fix after a report, at most 3 programs: the share of right programs is `depth_chance(...)` within 4 standard errors (60,000 runs).
- [x] **Code**, then **commit:** `feat: simulate a project with an event clock`

### Task 4: Context, messages, families, mocks

**Files:** modify `src/cheap_teams/swe_dag.py`, `tests/test_swe_dag.py`

**Interfaces.** New jobs `PREPARE` and `COMPACT`. `COMPACT` has no module. `step(item, worker, message, trust)`.

```python
MESSAGES: list[tuple[level, which]]   # (none), and bit / summary / full with
                                      # newest 1, newest 3, trusted 1, trusted 3, all: 16 options
View.context, View.known              # [N] tokens, [N, M] modules in the context
View.channel                          # minutes until the channel is free
# An order is (item, worker, message, trust). trust [run, N] says who "trusted" means.
```

- [x] **Tests:**
  - Above 32K tokens, the context part of the price is 3.3 times higher. Two jobs on one module pay the ramp-up once. A neighbor in the graph also saves it.
  - Compact sets the context to 4K, and `known` is empty after it. The next job pays the ramp-up again.
  - All workers above 128K: only compact, integrate, wait and deliver are possible.
  - The share of right fixes for each level and `m` = 1, 3 follows the formula of the design, within 4 standard errors.
  - "Trusted 1" reads only the worker with the highest trust. A muted worker is never read.
  - A reader copies with chance `1 − (1 − ρ_0)^m`, and then it reports a B bug only with chance `φ`. With `bit` it never copies.
  - A verifier of the family of the author misses a bug more often by the factor `1 − ρ_fam`. This is also true for a team of one.
  - Drafts of one family for one module are right or wrong together with chance `ρ_fam`.
  - Two jobs with full posts at the same time: the second one starts after the first transfer.
  - With mocks, a unit test finds B2. Without them, it does not.
- [x] **Code**, then **commit:** `feat: add contexts, messages, families and mocks`

### Task 5: Belief filter

**Files:** create `src/cheap_teams/swe_belief.py`, `tests/test_swe_belief.py`

**Interfaces.** Gives:

```python
class Belief:
    __init__(view: View, known=None)  # starts from the ranges, the tiers and the guesses
    update(view: View) -> None        # uses only what changed in the view
    state: [run, M, K, 6]             # chance of each hidden state
    find, false, silent, skill        # estimates for each worker
    trust() -> [run, N]               # estimate of t − φ
    module_right() -> [run, M]        # chance that the integrated version is right
```

- [x] **Tests:**
  - If the values of the workers are known, and there is one module: `state` is the exact Bayes result for a list of 5 verdicts (tolerance 1e-5).
  - On 2,000 random projects: in each of 10 groups by `module_right()`, the real share of right modules is within 0.07 of the mean belief.
  - After 60 jobs, the trust puts the better one of two tier 2 workers first in more than 60% of the cases.
  - `Belief` reads only `View`: a change of a hidden value alone does not change it.
- [x] **Code**, then **commit:** `feat: add the belief filter that all directors share`

### Task 6: Freeze the ranges, then the simple baselines

- [x] **Commit the ranges first**, alone: `chore: freeze the ranges of the SWE simulation`. After this commit, only section 8 of the design permits a change.

**Files:** create `src/cheap_teams/swe_directors.py`, `tests/test_swe_directors.py`

**Interfaces.** A director is made again for each `play`. Its settings are tensors with one value for each run, so one batch compares many settings.

```python
GRID: dict[str, dict[str, tuple]]             # the values that the tuning can select
settings(name, count, device, seed) -> dict   # random settings
near(name, table, seed) -> dict               # each value drawn again with chance 1/4
Fixed(settings)                               # also broadcast, with its own grid
Adaptive(settings, known=None)                # greedy: the same index, plans nothing ahead
```

- [x] **Tests:** each policy ends 100 projects with each team size, and gives only orders that the rules permit. `fixed` with a gate never drafts a child before all its parents are integrated. `broadcast` reads more posts for each job with 20 workers than with 5.
- [x] **Code**, then **commit:** `feat: add the fixed and greedy directors`

### Task 7: Adaptive heuristic, strong model, and the check of the room

**Files:** modify `src/cheap_teams/swe_dag.py`, `src/cheap_teams/swe_directors.py`, `tests/test_swe_directors.py`; create `scripts/simulate_swe.py`, `docs/swe/results.md`

**Interfaces:**

```python
Adaptive(settings, known: Team | None = None)      # with `known`: the informed heuristic
strong_team(rng, project, copies) -> Project, Team   # one or three strong models
```

`Adaptive` gives each possible job an index: its expected gain in points for its price in money and time. The gain of a test is the value of its information for one step. All gains count the chance of no result and the deadline. The index uses the critical path, the expected loss of T1, the messages and the compact limit of T2, second drafts as in T3, and it leaves out jobs that do not pay.

- [x] **Tests:** with a large wait price it never waits, and with slack it always waits. The strong model has no money limit and the same deadline. On 1,000 projects with 10 workers, `adaptive` is better than `broadcast`, with an interval above 0.
- [x] **Script:** `python scripts/simulate_swe.py tune room`
  - `tune`: four rounds for each baseline and each `N` in 1, 3, 5, 10, 20, with the same effort for each baseline: 256 settings on 64 projects, 128 on 128, 64 on 256, 16 on 1,024. The best ones of a round go on, with three changed copies of each. Writes the best ones to the table `swe_tuned`.
  - `room`: the best settings on 1,000 other projects. Writes score, money, minutes and objective to `swe_room`, with paired 95% intervals against the best fixed workflow.
  - Each `N` runs alone, so the parts can run at the same time.
- [x] **Run it on WSL**, and write the numbers to `docs/swe/results.md`, with a row in the README.
- [x] **Decide** with the rule of [section 8](design.md#8-assumptions-to-test) of the design, and write the decision below the numbers.
- [x] **Commit:** `feat: measure the room above the best fixed workflow`

## After this plan

The [plan for the policy and PPO](plan-ppo.md), then a review of the theory and the code by Codex. The mixed team, the stress test and the outputs of section 9 of the design belong to that plan.
