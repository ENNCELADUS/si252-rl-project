# SWE simulation, one setup: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:subagent-driven-development or superpowers:executing-plans, one task at a time. The check boxes show the progress.

**Goal:** change the SWE simulation to the approved [design](design.md), and run everything again: same money limit for both sides, no deadline, a stated value of an hour, tuned baselines, one policy, and all results.

**Architecture:** the present simulator stays: many projects at once as tables, a `View` for all directors, one order at a time. The project gets a money limit and a value of an hour, and loses its deadline. The tuning, the teacher and all results get a second axis: 12 cases (`limit`, `hour`).

**Tools:** Python 3.11 or later, PyTorch 2.8 or later, NumPy, SQLite, pytest, Ruff. No new dependency.

**Spec:** [design](design.md) and [theory](theory.md). Read both first.

## Rules for all tasks

- The files of the OI experiment do not change (`lead.py`, `arena.py`, `ppo.py`, `team.py`, `sandbox.py`, `scorer.py`, `scripts/run_test.py`, `scripts/simulate.py`, `data/problems.csv`, `results/rule.npz`), and all their tests pass. The tables without `swe_` in `results/results.sqlite` stay.
- One setup only. No switch, default or file selects the old one. No old number goes into a new result.
- No director gets a value that [section 5](design.md#5-what-the-controller-sees) does not list.
- Small teams and Fable have the same limit, end and guard. There is no limit on the number of orders.
- Cases: `limit` in $8, $20, $50, $150 and `hour` in 1, 5, 15 points. Training: $6 to $200 and 0.7 to 20, on a log scale. A dollar costs 0.1 points.
- The code keeps scores from 0 to 1. So a price in points is divided by 100 there. Time is in minutes in the code, and in hours in tables, figures and texts.
- Seeds stay: tuning 1000, room 2000, results 5000, training 10000.
- Tuning, training and final numbers run on the WSL computer in tmux. The Mac runs the tests and small checks.
- Each task: write the test, see it fail, write the code, see it pass. Then `uv run --locked ruff check .`, `uv run --locked ruff format --check .` and `uv run --locked python -m pytest -q -rs` pass. Then one commit and a push.

## Review focus

Cases that the design implies, and that are easy to get wrong. Each has a test in the named task.

1. *Deliver* is the first order: score, dollars, hours and objective are 0, and no share is divided by 0 (tasks 2 and 11).
2. Fable has $8 and a draft costs $3.50: it never spends more than the limit, and it can still integrate and deliver (task 2).
3. A project of 20 workers needs thousands of orders beside a Fable project with 40: both end by themselves, and the result does not depend on the other projects in the batch (task 2).
4. The planned end comes while jobs run and nothing is integrated: the director still integrates the best program that exists (task 5).
5. Limits and values at the ends of the training range: all inputs of the network are finite and of normal size (task 9).

## Files

| File | What changes | Tasks |
|---|---|---|
| `src/cheap_teams/swe_dag.py` | Tiers, prices, gaps, teams, limit, value of an hour, end, objective | 1, 2 |
| `src/cheap_teams/swe_scenes.py` | Old scenes go away, failures after 30 minutes, `projects` takes a case | 1, 2 |
| `src/cheap_teams/swe_belief.py` | First guesses, what the filter learns | 1, 3 |
| `src/cheap_teams/swe_rules.py`, `docs/swe/theory.md` | T2, formal problem, sources, examples | 4 |
| `src/cheap_teams/swe_directors.py` | Prices in points, planned end, mocks, grids | 2, 5 |
| `src/cheap_teams/swe_ppo.py` | Inputs, rewards, training teams with Fable, teacher for each case | 2, 9 |
| `scripts/simulate_swe.py` | Cases, tuning, speed, room, results, use of workers, checks | 1, 6, 8, 11 |
| `scripts/plot_swe.py` | New figures | 11 |
| `docs/swe/results.md` | New file | 8, 12 |

---

### Task 1: One price list

**Files:** modify `swe_dag.py`, `swe_scenes.py`, `swe_belief.py`, `swe_directors.py`, `swe_ppo.py`, `scripts/simulate_swe.py`, `scripts/plot_swe.py`, `README.md` and the tests. Delete `results/swe_policy_seed_0.pt` and `results/swe_policy_seed_1.pt`.

**Interfaces.** Gives, in `swe_dag.py`:

```python
STRONG = 3                      # tier of Fable; 0, 1, 2 are best small, middle, nano
TIERS = {
    "price": [(15, 37), (40, 60), (110, 165)],   # times cheaper than Fable, log scale
    "odds": [(1, 1), (1.5, 2), (2, 3)],          # weaker than the best small model
    "minutes": [(3, 20)] * 3,                    # log scale
    "false": [(0.1, 0.3), (0.05, 0.25), (0.2, 0.4)],
    "find": [(0.2, 0.5), (0.05, 0.4), (0.05, 0.4)],
}
GAPS = [(1.5, 2), (3, 5), (10, 50)]   # weaker than Fable: easy, medium, hard; for each worker
RANGES["strong price"] = (2.5, 3.5)
RANGES["strong minutes"] = (6, 11)
def compact_price(price, context) -> Tensor   # price * SIZE[COMPACT] * (0.4 + 0.6 * context / 12_000)
```

- [ ] **Remove first.** `RICHER`, the scenes `money … false …`, `win_map` with its part `map` and its figure, `NO_LIMIT`, `STEEP`, `Team.steep` and `View.steep`, the two policies, and with one SQL script all tables `swe_…` of `results/results.sqlite`. `CLIFF` stays only as the unit of the quality loss, so rename it to `LONG`. Check that `sqlite3 results/results.sqlite .tables` still shows `call event program run` and all `sim_…`.
- [ ] **Tests** in `test_swe_dag.py`:

```python
def test_teams_have_the_tiers_of_the_design():
    counts = {1: (1, 0, 0), 3: (2, 1, 0), 5: (2, 2, 1), 10: (3, 4, 3), 20: (5, 7, 8)}
    for size, expected in counts.items():
        tier = draw(seeded(), 4, size)[1].tier
        assert all(tuple((row == t).sum().item() for t in range(3)) == expected for row in tier)

def test_prices_are_in_dollars():
    project, team = draw(seeded(), 4000, 20)
    assert 2.5 <= project.strong_price.min() and project.strong_price.max() <= 3.5
    for tier, (low, high) in enumerate([(0.06, 0.24), (0.04, 0.09), (0.015, 0.033)]):
        price = team.price[team.tier == tier]
        assert low <= price.min() and price.max() <= high

def test_the_gap_to_fable_grows_with_the_difficulty():
    # odds of Fable / odds of a worker of tier 0, for easy, medium and hard
    for z, (low, high) in enumerate(GAPS):
        assert low - 1e-3 <= ratio[..., z].min() and ratio[..., z].max() <= high + 1e-3

def test_a_compact_pays_for_its_context():
    assert compact_price(torch.tensor(3.0), torch.tensor(12_000.0)) == pytest.approx(0.3)
    assert compact_price(torch.tensor(3.0), torch.tensor(60_000.0)) == pytest.approx(1.02)
```

- [ ] **Code.** `_POOL = [0, 0, 1, 1, 2, 0, 1, 1, 2, 2, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2]`. Tiers 1 and 2 are specialists (now only the old tier 2 is). A worker has the skill `more_odds(strong, 1 / (odds · gap_z))`. The public score is `−log(odds)` with noise 0.3, without the gap. Use `compact_price` at each place that prices a compact: `World.items`, `World._compact`, `who`, `reach`.
- [ ] **Code, belief.** The first skill uses the public score and the geometric middle of `GAPS` (1.73, 3.87, 22.4), and no gap for `STRONG`. The first minutes use the mean of a log-uniform range (9.0 for 3–20). The tables for the first guesses get a fourth row for `STRONG`: minutes 6–11, false alarms 0–0.4, find 0.4–0.9.
- [ ] **Test** in `test_swe_belief.py`: `test_the_first_guess_of_the_skill_is_right_on_average`: for 4,000 projects with 20 workers, the mean first guess of each tier and difficulty is within 0.03 of the mean true skill.
- [ ] Remove or change the tests of what is gone (`test_the_price_of_a_context_has_a_step`, `test_a_team_can_have_more_money_and_other_false_alarms`, the numbers of `test_cheap_workers_are_much_cheaper…`). Drop the policies from the README. Commit: `feat!: replace the SWE tiers with one price list in dollars`.

### Task 2: Same limit, no deadline, a stated value of an hour

**Files:** modify all `swe_*.py`, `scripts/simulate_swe.py` and the tests.

**Interfaces.** Gives:

```python
# swe_dag.py
DOLLAR = 0.1                                   # points for a dollar
RANGES["limit"] = (6, 200); RANGES["hour"] = (0.7, 20)   # both log-uniform
class Project: money, hour, ...                # `minutes` is gone
class View: full_money, money, hour, now, ...  # `full_minutes` and `minutes` are gone; now = minutes since the start
class Result: score, money, minutes, objective, cut   # cut: the guard ended it
class World: guard = 24 * 60                   # minutes, the same for all teams
def points(dollars, minutes, hour) -> Tensor   # (DOLLAR * dollars + hour * minutes / 60) / 100
# swe_scenes.py
def projects(rng, count, name, limit=None, hour=None) -> tuple[Project, Team]   # None: as drawn
```

- [ ] **Tests** in `test_swe_dag.py`:

```python
def test_deliver_is_always_possible_and_an_empty_project_is_worth_0():
    result = play(*draw(seeded(), 64, 10), lambda v: deliver(v), seeded(1))
    assert all((column == 0).all() for column in result)

def test_nobody_passes_the_limit(name):        # "20" and "strong 1", limit 8, random orders
    assert (result.money <= 8 + 1e-4).all()

def test_the_objective_has_the_prices_of_the_design():
    expected = result.score - (0.1 * result.money + 5 * result.minutes / 60) / 100   # hour=5

def test_a_long_project_is_not_cut():          # 20 workers, limit 50, random orders without deliver
    assert steps > 1500 and not result.cut.any()

def test_the_guard_is_in_hours_and_the_same_for_all():   # guard = 60, "20" and "strong 1"
    assert result.cut.all() and (result.minutes == 60).all()

def test_a_short_project_does_not_change_a_long_one():
    # the 20-worker runs give the same result alone, and beside runs that deliver at once
```

- [ ] **Code, world.** `_advance` ends a run only at the guard. `strong_team` keeps `project.money`. `Result.objective = score − points(money, minutes, hour)`.
- [ ] **Code, directors.** Replace each price with a share of the deadline by `points(paid, minutes, view.hour)`. The chance that a job ends in time is now `1 − silent`. Remove the settings `margin` and `time`. The index of a job is its gain divided by `points(…) + scarce · paid / money left`, with the new setting `scarce` (0, 0.03, 0.1, 0.3, 1.0).
- [ ] **Code, policy.** The reward of a step is `−points(Δdollars, Δminutes, hour)`, and the score at the end. In `look`, the inputs of the deadline become: `log(limit)/5`, `money left / limit`, `log(hour)/3`, `log1p(now)/6`, `hour · pace / 60`.
- [ ] **Code, scenes.** `Failures` starts after 30 minutes. `scene` and `change` stay.
- [ ] **Change the old tests** of the deadline: the reward test compares the sum with `Result.objective`. The small exact project of `test_ppo_finds_the_best_plan_of_a_small_project` gets `hour = 1` and money for 4 drafts, and its dynamic program uses `points`. Remove the tests whose only subject is the deadline.
- [ ] **Search** `minutes|deadline|PRICE|NO_LIMIT` in `swe_*.py` and `simulate_swe.py`. What is left is only the length of a job, `Result.minutes` and `now`. Commit: `feat!: give both sides the same limit and a stated value of time`.

### Task 3: What the belief filter learns

**Files:** modify `swe_belief.py`, `tests/test_swe_belief.py`

- [ ] **Tests.** `test_a_unit_test_without_mocks_says_nothing_about_interface_bugs`: after 50 clean unit tests without mocks, `find[..., INTERFACE]` is the first guess. With mocks, it falls. `test_a_fix_does_not_change_the_skill_of_a_writer`: the skill of the author does not move after the first test of a fix, and moves after the first test of a draft.
- [ ] **Code.** `_learn` gets the job and the mocks, and leaves out the count of `INTERFACE` for a unit test without mocks. A new table `drafted` [run, M, K] says if the version came from a draft. Only then the skill learns.
- [ ] `test_the_belief_is_as_right_as_it_says` still passes with the new prices. Commit: `fix: learn testers and writers only from jobs that show them`.

### Task 4: Theory

**Files:** modify `docs/swe/theory.md`, `swe_rules.py`, `swe_directors.py` (its call), `tests/test_swe_theory.py`

**Interfaces.** `compact_threshold(base, reset, jobs, price, read) -> float`. A compact of a context `L` costs `reset + read · L`.

- [ ] **T2.** To compact now is better than never exactly when `L > L* = (k·e·L_0 + R)/(k·e − c)`, if `k·e > c`. Else it never pays. Here `c` is the price of reading one token in the compact. Write the proof, and remove the sentence about the price step.
- [ ] **Test:** `test_t2_compact_pays_exactly_above_the_threshold` compares both sides of `L*` for `jobs` = 1, 2, 5 with `read > 0`, and `compact_threshold(4000, 0.4, 1, 1e-6, 2e-6) == inf`.
- [ ] **The formal problem,** a new first section: a partly observed semi-Markov decision process `(S, A, P, τ, r, O)` with no discount. State: the hidden states and values, the jobs with their ends, contexts, money and time. Order: item, worker, message. Time `τ`: 0 for all orders except *wait*. Observation: the `View`. Reward: `−(w_H·Δhours + w_D·Δdollars)`, and `100·score` at *deliver*. Say why the belief filter is only an approximation of the exact belief, and that the critic sees the state in the training only.
- [ ] **Sources:** Graham (1969) at T4. PPO, GAE, DAgger and asymmetric actor-critic at the formal problem. Find each one with the Zotero or literature tools, and open it before you cite it. Add them to `docs/literature-review.sqlite` as the other notes.
- [ ] **Numbers.** Compute the examples of T1, T2 and T4 again with the middle of the new ranges. Commit: `docs: define the formal problem and give compact its price in T2`.

### Task 5: Fair baselines

**Files:** modify `swe_directors.py`, `tests/test_swe_directors.py`

**Interfaces.** Gives the settings below, and `at_edge(name: str, setting: dict) -> list[str]`: the settings whose value is the first or last of a grid that can still grow.

| Setting | Directors | Grid |
|---|---|---|
| `hours`: start no job after | all | 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 24 |
| `spend`: start no job after this share of the limit | all | 0.25, 0.5, 0.75, 1 |
| `finish`: wait for the jobs that run | all | 0, 1 |
| `parallel`: so many workers share the price of time | greedy, adaptive | 1, 2, 5, 10, 20 |
| `stop` | greedy, adaptive | 0, 0.3, 1, 3, 10, 30 |
| `patience` | adaptive | 0, 0.3, 0.6, 0.9, 0.97 |
| `mocks`: for no module, modules with parents, all | fixed, broadcast | 0, 1, 2 |

- [ ] **Tests:**

```python
def test_the_planned_end_stops_new_jobs(name):            # each director, hours = 0.5
    # no job starts at now >= 30 minutes, and the project ends
def test_the_planned_end_keeps_the_best_program(finish):  # jobs run, nothing is integrated
    # with an existing program for a module without parents, the last orders integrate it, then deliver
def test_the_fixed_workflow_prepares_mocks_once():        # mocks = 0, 1, 2
    # no prepare job; one for each chosen module with parents; one for each chosen module
def test_an_edge_that_can_move_is_found():
    assert at_edge("adaptive", {**middle, "stop": 30.0}) == ["stop"]
    assert at_edge("adaptive", {**middle, "stop": 0.0}) == []       # 0 cannot go lower
    assert at_edge("adaptive", {**middle, "hours": 24.0}) == []     # the guard
    assert at_edge("adaptive", {**middle, "hours": 0.25}) == ["hours"]
```

- [ ] **Code.** One method `Director.over(view)` in the base class, so that all directors stop in the same way. A failed preparation is not repeated by the fixed workflow.
- [ ] **Code.** Settings that can grow: `stop`, `patience`, `scarce`, `parallel` (up to 20), `testers`, `rounds`, `compact_at`, `bonus`, `retry`, `path`, `jobs`, `hours` and `spend` only at their low end, and `clean`, `drafts`, `drop`, `tries`, `hold` and `gate`. The others are switches or names.
- [ ] Commit: `feat: let the baselines plan their end and prepare mocks`.

### Task 6: Tuning for each case

**Files:** modify `scripts/simulate_swe.py`. Create `tests/test_simulate_swe.py`.

**Interfaces.** Gives:

```python
LIMITS, HOURS = (8, 20, 50, 150), (1, 5, 15)
CASES = tuple(product(LIMITS, HOURS))
def tune(name, team, cases=CASES, rounds=ROUNDS) -> dict[tuple, tuple[dict, float]]   # case -> setting, objective
def load(name, team, case) -> dict[str, Tensor]
def heuristic(team, case) -> str      # greedy or adaptive, by the tuning
def reference(case) -> str            # the best of fixed, greedy, adaptive for "strong 1", by the tuning
```

Tables: `swe_tuned(director, team, limit_usd, hour, setting, objective, idle)`, where `idle` is the share of projects without a job. `swe_room` gets the columns `limit_usd` and `hour`.

- [ ] **Tests,** with 2 cases, 2 small rounds and few projects on the processor: each case gets its own setting. The same seed gives the same settings. A case that is tuned alone gives the same setting as in a batch with the other case.
- [ ] **Code.** All cases of a director and a team go through the same rounds in one batch, on the same projects. `ROUNDS = ((64, 48), (32, 128), (16, 256), (4, 1024))`: settings and projects for each case. Each director gets the same rounds.
- [ ] **New part `speed`:** for each team at (`$8`, 1), (`$50`, 5) and (`$150`, 1), 256 projects with one middle setting. It prints orders, hours, seconds and the share that the guard cut.
- [ ] **New part `edges`:** plays one step past each edge that `at_edge` finds, by the rule in [the design](design.md), and stores the gains in `swe_edges`.
- [ ] Commit: `feat: tune each baseline for each limit and value of time`.

### Task 7: Review before the long runs

- [ ] Give Codex (default model) the design, the theory, `swe_*.py`, `simulate_swe.py` and the tests. It reviews the theory (real cases, papers) and the code once. Ask also for: anything that one side gets and the other does not, any old number that is left, and each place where a value of the design and of the code differ.
- [ ] Fix each finding with a test, or write why not. Commit: `fix: correct the findings of the review of the new setup`.

### Task 8: Tuning run and check of the room

It runs on the WSL computer. **Files:** `results/results.sqlite`. Create `docs/swe/results.md`, with its row in the README.

- [ ] **Speed first.** Run `simulate_swe.py speed`. From these numbers, calculate the time of the full tuning and of one training update, and write both into the roadmap. If the tuning and two trainings do not fit before January 6, make all rounds smaller by the same factor for all directors. The number of cases stays.
- [ ] **Commit the ranges,** before the tuning starts.
- [ ] **Tune** all directors for the teams 1, 3, 5, 10, 20, `strong 1` and `strong 3`, in tmux. Then run `edges`. After it, run `share`, so that the cases with the same value of an hour compare their settings. For each step that helps, extend its grid by this step and tune that director and team again.
- [ ] **Check the highest value of an hour.** If `idle` of the best baseline is above 10% at `hour = 15`, for `N` = 10 or for Fable, the highest value becomes 10, and only these cases are tuned again.
- [ ] **Room.** On the 1,000 room projects: best fixed, broadcast, greedy, adaptive and informed for each team and case. Decide by [section 8](design.md#8-assumptions-to-test) of the design if the world changes once. No project may reach the guard in more than 1% of the runs of any director.
- [ ] Write the room table and the decision into `results.md`. Check the roadmap items. Commit: `feat: tune the baselines for the new setup and check the room`.

### Task 9: Policy for all cases

**Files:** modify `swe_ppo.py`, `scripts/simulate_swe.py`, `tests/test_swe_ppo.py`

**Interfaces.** Gives:

```python
def random_teams(rng, runs, sizes=SIZES, strong=0.125, world=World, change=None) -> World
    # in a share `strong` of the runs, place 0 is Fable and the other places are empty
class Teacher:
    def __init__(self, tuned: dict[tuple[str, float, float], dict], device)
    # (team, limit, hour) -> setting; takes the nearest size, log limit and log hour; Fable only from "strong 1"
class Learned(Director):
    def __init__(self, net, heat=1.0, seed=0, limit=None, any_worker=False)
    # any_worker: the net selects the job, and a random free worker that can do it does it
```

- [ ] **Tests:** the limits and hours of `random_teams` cover the training range, and 1 of 8 runs is Fable alone. The teacher gives the order of the tuned director for a team and case of the table. With `any_worker`, each order is allowed, and all free workers that can do the job occur. For limits 6 and 200 and hours 0.7 and 20, all inputs are finite and at most 10 in size. The present tests of masks, places and hidden values still pass.
- [ ] **Code.** The two seeds use the same teacher: for each team and case, `heuristic(team, case)`. `check` during the training stores the objective, the hours and the share of projects without a job, for the teams 3, 10, 20 and `strong 1`, in the cases ($8, 1), ($50, 5) and ($50, 15).
- [ ] **Stop rule.** If the share without a job rises above 30% in a case where the teacher has less than 10%, stop the training and find the cause. Do not go on to the results with such a policy.
- [ ] Commit: `feat: train one policy for all teams, limits and values of time`.

### Task 10: Training

It runs on the WSL computer in tmux.

- [ ] A smoke run with 5 updates: no error, and the memory of the card stays below 7.5 GB.
- [ ] Seed 0, then seed 1, with 600 updates each. Projects are longer than one collection of 96 orders, so the critic estimates the rest. Look at `unexplained`: if it stays above 0.5 after 100 updates, use 192 orders and half as many runs, for both seeds.
- [ ] Choose between sampled and most likely orders on the tuning projects only, for all cases together.
- [ ] Copy the two policies and the tables to the repository. Commit: `feat: add the trained policies of the new setup`.

### Task 11: Outputs

**Files:** modify `scripts/simulate_swe.py`, `scripts/plot_swe.py`, `tests/test_simulate_swe.py`

**Interfaces.** Parts of the script: `compare`, `use`, `checks`, `chart`. All tables have `team`, `limit_usd`, `hour`, `director`.

- [ ] **`compare`:** all teams, cases and directors on the 1,000 projects for the results, with 4 plays. `swe_results`: score, dollars, hours, objective, share without a job, share cut. `swe_gaps`: paired differences with 95% intervals, for each seed and their mean: RL against each baseline for each case and as a mean over the cases (H13, H14), `N` = 10 against 3 (H15), each team against Fable in score, dollars, hours and objective (H16), hours at 1, 5 and 15 (H17). *Fable* is `reference(case)` or the RL policy, whichever has the higher objective on the tuning projects.
- [ ] **`use`,** for `N` = 10 in ($8, 1) and ($50, 5), and for `N` = 20 only the quality of testers:
  - mean number of jobs at the same time, share of busy minutes, effective number of workers `1/Σ share²`
  - jobs by tier and place (hub, inner module, leaf). A compact has the place `none`.
  - the same policy with only the first 3 workers (the other places get an infinite price), and with `any_worker`: paired differences in the objective
  - quality of the selected tester minus the mean of the free testers of the same tier, for the first and last third of the hours of the project. The first play gives the hours of each project, and a second play with the same seed counts.
- [ ] **`checks`,** for `N` = 10 in the same two cases: `channel /10`, `posts lose more`, `no messages`, `free memory` and `failures`. Tune the baselines again for each, except for `failures`. RL is not trained again.
- [ ] **Tests:** with one worker, the effective number of workers is 1. With a project that delivers at once, all shares are 0 and not NaN. Compact is not counted at module 0. The tester measure is 0 on average for a random tester.
- [ ] **Figures:** `swe-frontier.png` (score against dollars, one panel for each `hour`, hours as labels, points on the frontier marked), `swe-win-map.png` (4 by 3 cells for `N` = 3, 10, 20: difference in score with its interval, dollars, hours), `swe-scaling.png`, `swe-use.png`, `swe-checks.png`, `swe-timeline.png`, `swe-training.png`. Open each picture and look at it.
- [ ] Commit: `feat: add the outputs of the new setup`.

### Task 12: Full run and results

- [ ] Run `compare use checks chart` on the WSL computer. If a share cut by the guard is above 1%, double the guard for all teams and run again.
- [ ] Write `docs/swe/results.md`: the answers to H13 to H17 first, also where RL or the team does not win, then the three dimensions, the win map, the scaling, how RL uses ten workers, the checks, the training, and how the runs were made. Each number comes from a table of this run.
- [ ] Update the README (commands, time of a training, results), the research question, and the roadmap with the answers.
- [ ] Search the documents, the code and the tables for numbers and names of the old setup: `deadline`, `Mini-Pro`, `tier 4`, `19.3`, `27.6`, `$0.94`. Only the pointers to `5bca4db` stay.
- [ ] Run all checks of the README. Commit: `docs: report the results of the new setup`. Push, and verify the remote commit and CI.

## If the work is late

Cut in this order: `N` = 5, the time chart, the second seed. Do not cut the tuning for each case, the two tests that take workers and choices away, or the checks.
