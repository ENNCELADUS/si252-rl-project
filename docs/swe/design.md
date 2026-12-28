# SWE design: many cheap models build one software project

Sections 1 to 12 are the first round, approved on 2026-12-26. [Section 13](#13-second-round) changes the world for the second round. This is a simulation. It does not call a model. The OI experiment tests three real models, and has its own [design](../oi/design.md).

## 1. Purpose

**Question.** One team of up to 20 different cheap models builds a full software project, with little money and a deadline. Can a rule learned by RL direct it better than a good fixed workflow, and better than a good adaptive one? When does the team beat one strong model?

**Why a new world.** In the OI experiment, the RL rule is only 0.3 ± 0.3 points better than the best fixed routine ([results](../oi/results.md#controllers)). We measured why, on 400 random teams:

- If we could select the best routine for each team, the gain would be only 0.7 ± 0.3 points. So the world has little to win, and PPO is not the main limit.
- Each run has one problem and a new team. So there is no time to learn who is good.
- The best routine uses $0.05 of the $0.50. So money almost never forces a choice.

In a project, an early choice has late effects. The controller can learn who is good and use it later. A bug in one module damages others. And the budget is too small for everything.

**Goals**

1. A model of a project with coupled modules, different workers, limited contexts and three kinds of messages.
2. Four theorems, T1 to T4, with proofs and numerical checks.
3. One RL policy for each team size and each project.
4. A fair comparison with fixed workflows, an adaptive heuristic and one strong model.
5. Figures: scaling, communication limits, and what the policy learned.

**What would make this part fail**

- RL wins only because the baselines are weak or not tuned.
- We change the world after the first PPO run.
- The policy sees something that the baselines do not see.
- The results do not say where RL does not help.

**Not in scope:** real model calls, changes to the runner of the OI experiment, and training of language models.

## 2. Decisions

| Topic | Decision | From |
|---|---|---|
| OI experiment | It is separate, with its own design | User |
| World | A project as a graph of modules, with a shared small budget | User |
| Team | Up to 20 different cheap models. No fixed lead. | User |
| Messages | Three levels: bit, summary, full. The policy selects who gets what. | User |
| Theorems | T1 to T4, corrected as in the [theory](theory.md) | User, with corrections shown to the user |
| Controller | A dispatcher: when a worker is free, it selects the next job | User |
| Code of the OI experiment | `lead.py`, `arena.py`, `ppo.py` and `rule.npz` stay, because the real runner uses them. L1 to L6 stay. | My choice |
| Library | PyTorch for the simulator and the policy, on the RTX 4060 | My choice: the policy needs attention and automatic gradients |

### Approaches

| Approach | For | Against |
|---|---|---|
| **A. Rounds.** All workers get orders at the same time, with one network head for each worker. | Simplest. Uses the present PPO. | One slow worker stops everybody. Two heads can select the same job. |
| **B. Dispatcher (selected by the user).** The clock goes to the next finished job. The policy gives one order at a time. | Timeouts and the critical path become real. One network works for all sizes. | Needs PyTorch, and longer episodes |
| **C. Rule tuner.** RL switches between handmade rules. | Fast training | The handmade rules limit the gain |

## 3. The world

### Project

- A random graph without cycles, with `M` modules from 10 to 16, in 3 to 6 layers. Each module has 0 to 3 direct parents. In each project, one or two modules are made **hubs** with at least 4 children. By chance, other modules can also have 4 children, so 4 of 10 projects have more than two.
- Module `v` has a difficulty `z_v` (easy, medium, hard) and a value `w_v`. The values add up to 1. The controller sees the graph, the values and a noisy guess of the difficulty: it is right with chance 0.7.
- Each module keeps at most 3 **candidates**. One of them can be **integrated**. Each candidate has a hidden state: right, A, B1, B2, B3 or C.

| State | Meaning |
|---|---|
| A | A simple bug. Each verifier can find it. |
| B1 logic, B2 interface, B3 performance | Each worker has its own chance to find each of these kinds |
| C | Nobody can find it |

### Coupling

- **Score.** At the end, the score is the sum of `w_v` over the modules whose integrated candidate is right and whose ancestors are all right too.
- **Ripple.** Each time a new version of `u` is integrated, each direct child that already has started work breaks with chance `γ`: its right candidates get a B2 bug. This includes the first version of `u`, because the child then worked with a guessed interface. The controller sees that the child is out of date, but not if it broke.
- **Masking.** An integration test of `v` reports a bug with chance `ψ` if some ancestor is wrong, also if `v` is right. A unit test does not have this problem, but it finds B2 bugs only if `v` has mocks (see *prepare*).

### Workers

- `N` is 1, 3, 5, 10 or 20. Each worker belongs to one of 4 **families**. The controller sees the family, the tier, the prices and a noisy public skill score.
- **Hidden values** of worker `i`: skill `a_i(z)`, chance `t_{ik}` to find a bug of kind `k`, false alarms `φ_i`, no result `ν_i`, and speed. A specialist is good at one or two kinds of bugs and weak at the others. The controller does not see which.
- **Same family.** If the verifier and the author have the same family, the verifier misses the bug with chance `ρ_fam`, in addition to its normal chance. Drafts of the same family for the same module share one random draw with the same chance. So this is also true for the strong model, when it tests its own work or the work of a copy.
- **Four tiers.** Each cheap worker belongs to one tier. The controller sees the tier. Each worker has a small hidden change of its skill and speed around its tier, and its own hidden `t`, `φ` and `ν` in the ranges of the tier. All numbers compare with the one strong model.

| Tier | Price | Odds to write a right program | Median minutes | `φ` | Good at |
|---|---|---|---|---|---|
| **1. Nano** | 60–100 times lower | 12–25 times lower | 1–2 | 0.2–0.4 | Leaves, fast tests, mocks |
| **2. Specialist** | 30–60 times lower | 6–12 times lower | 2–3 | 0.05–0.25 | High `t` for one or two of B1, B2, B3 |
| **3. Generalist** | 15–30 times lower | 3–6 times lower | 2–4 | 0.1–0.3 | Drafts, fixes and merges |
| **4. Mini-Pro** | 10 times lower | 2–3 times lower | 4–6 | 0.05–0.2 | Hubs, and the last word on a hard module |

- **The team grows with small models.** The number of workers of tiers 1, 2, 3 and 4 is:

| `N` | 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| Tiers 1 / 2 / 3 / 4 | 0 / 0 / 1 / 0 | 0 / 1 / 1 / 1 | 1 / 2 / 1 / 1 | 4 / 3 / 2 / 1 | 9 / 7 / 3 / 1 |

  Each team is a part of the next one, so growth only adds workers, as in T4. For `N` = 20, the mean worker has about 12 times lower odds and a 56 times lower price than the strong model.
- **Time.** The minutes of a job are log-normal. A job without a result uses its full time limit.

### Context

Each worker has a context of length `L_i`.

- Each job makes it longer. Each call pays for the full context. Above 32K tokens, the price of a token is 3.3 times higher, as for Qwen now.
- If the worker knows the module or a direct neighbor from an earlier job, it does not pay the **ramp-up**, in tokens and minutes.
- The odds of a good result fall by the factor `exp(−λ_L·(L_i − L_0)/32K)`.
- **Compact** costs one short job. It sets the length to `L_0`, and the worker forgets all modules. At 128K tokens, compact is the only job that is possible.

### Messages

A finished verification leaves one post. A newer post of the same worker about the same version replaces the older one, but all verdicts stay visible. The controller selects a **level** and a **number of posts** `m` for each fix or verification: the newest 1, the newest 3, the most trusted 1, the most trusted 3, or all. The trust comes from the belief filter: how much a verdict of this author says about the program. So all directors can leave out a noisy worker.

| Level | Tokens | Value for a fix | Loss |
|---|---|---|---|
| None | 0 | None | None |
| **Bit** | About 20 | Small: the odds factor is `g_bit` | No copying |
| **Summary** | About 300 | Each post has the useful detail with chance `1 − η` | A little copying |
| **Full** | About 1,500 | Each post has the detail with chance `1 − η_F`, with `η_F < η` | Overload and copying |

- **Fix.** Let `i` be the chance that one post has the detail. The odds of a right fix are multiplied by `1 + (g − 1)·(1 − (1 − i)^m)·exp(−λ_m·m)`. The overload `λ_m` is higher for full posts.
- **Verify.** Reading helps the verifier with an odds factor. But it copies the blind spots of the posts with chance `ρ(m) = 1 − (1 − ρ_0)^m`. Then it cannot find B or its own special kinds.
- **Bandwidth.** The team shares a channel with a fixed number of tokens for each minute. If it is full, a job with messages starts later.
- **Broadcast costs** more than linear: `N` workers that each read `N − 1` posts pay for `N(N − 1)` posts.

### Jobs

| Job | Effect |
|---|---|
| **Draft** | A new candidate. It is right with chance `a_i(z)`. |
| **Fix** | A new version of one candidate, with the selected messages. If the module has more candidates, the worker also sees them and merges. |
| **Unit test** | A verdict on one candidate: bug, no bug or none |
| **Integration test** | A verdict on the integrated candidate, with its ancestors. It can find B2. All ancestors must be integrated. |
| **Prepare** | Mocks for one module. Unit tests of this module can then find B2 bugs, and are better in general. It can fail. |
| **Compact** | See *Context* |
| **Integrate** | The controller selects a candidate that is not integrated now. It takes no time and no worker. A module can change its integrated candidate only once until it gets a new candidate or a new verdict. |
| **Wait** | The clock goes to the next finished job. It is possible only if a job runs. |
| **Deliver** | The project ends. The integrated candidates count. |

### Budget and objective

- One budget of money and one deadline for the full project. They depend only on the project, and not on the team. So all team sizes get the same limits.
- **Money:** 0.4 to 1.0 times the price of one draft, two tests and one fix for each module, by a tier 3 worker in the middle of its ranges. **Deadline:** 0.4 to 1.0 times the minutes of the same jobs, with 5 workers: one fifth of the total work, plus the longest path. So in most projects, not everything is possible.
- At the deadline or without money, the project ends as with *deliver*. A job starts only if its highest price fits in the money that is left.
- **Objective:** the score, minus `0.05·` share of the money used, minus `0.05·` share of the time used, as in the OI experiment. It compares directors of the same team.
- **The strong model** has the same deadline, but no money limit. With the money of the cheap team, it could do almost nothing. We compare it on score, money and minutes, with the [win rule](../research-question.md) of the OI experiment, and not on the objective.

### Values

All ranges go into one table in the code. **They are committed before any baseline is tuned.** [Section 8](#8-assumptions-to-test) says when they can change.

| Value | Range | Reason |
|---|---|---|
| No result `ν` | 0–0.4 | 7 of 19 early reports had no verdict. After the fixes of the runner, there were fewer. |
| Spread of job minutes (log-sd) | 0.5–0.8 | 0.60 for Gemma and 0.74 for Qwen, 49 jobs |
| Median minutes of a job | 1–6, by tier | 1.9 for Gemma and 2.9 for Qwen, at most 10.8 |
| Failed call | 0.02 for each job | 19 of 818 calls ended with an error |
| Price of a job of the strong model | $0.10–0.15 | One solution of GPT costs $0.04–0.25 in the OI experiment. The tiers then cost $0.001–0.015, and the real jobs cost $0.0035 (Qwen) and $0.011 (Gemma). |
| False alarms `φ` | 0.05–0.4, by tier | As in the OI experiment |
| Find `t`: special kind, other kinds | 0.5–0.9, 0.05–0.4 | Not known. The early runs have too few true bugs. |
| Skill `a(z)` of the strong model: easy, medium, hard | 0.95–0.99, 0.7–0.9, 0.3–0.6 | With the factors of the tiers, the cheap workers are near the ranges of the OI experiment |
| `γ`, `ψ` | 0.1–0.6, 0.3–0.9 | Not known |
| `ρ_fam`, `ρ_0` | 0.1–0.6, 0.02–0.3 | Models often fail on the same problems ([review](../literature-review.md)) |
| `η`, `η_F` | 0.2–0.7, 0–0.2 | Not known |
| `λ_m`, `λ_L` | 0.02–0.3, 0–1 | Not known. Reading uses up room for reasoning ([review](../literature-review.md)). |
| Strong model: other values | `t` 0.4–0.9 for all kinds, `φ` 0–0.4, `ν` 0–0.1, 0.5–2 times the minutes of a tier 3 worker, no price step at 32K | `φ` as in the OI experiment, the others are not known |

## 4. What the controller sees

The policy and all baselines get the same state:

- Money, time and channel left, and the jobs that run now with their start times
- For each module: value, guess of the difficulty, graph, candidates, their authors, verdicts and out-of-date marks
- For each worker: family, prices, public score, context length, known modules, and its history: jobs, minutes, failures, verdicts
- **A shared belief filter.** For each candidate, it keeps the chances of the hidden states. For each worker, it keeps estimates of `a`, `t`, `φ` and `ν`. It treats modules as independent, so it is an approximation. The policy and the adaptive heuristic both use it.

Nobody sees the hidden states, the true values of a worker or the score. The values of the project (`γ`, `ψ`, `η`, `ρ`, `λ` and the factors `g`) are drawn for each project. Nobody sees them either, but all directors know the ranges. The heuristic uses the middle of the ranges in its thresholds, times a factor that we tune.

## 5. Theorems

The [theory](theory.md) has the statements and the proofs. Task 1 of the [plan](plan.md) puts the formulas and the numerical checks in code.

| Theorem | Question |
|---|---|
| T1 | When should the work on the children wait for a test of the parent? |
| T2 | How many messages should a worker read, and when should it compact its context? |
| T3 | When are several drafts at the same time better than one draft and its fixes? |
| T4 | When does the team beat the strong model on all three measures, and which workflow collapses when the team grows? |

## 6. The policy

- **Input.** One token for each module, one for each candidate, one for each worker and one for the project. The numbers are normalized.
- **Network.** A few attention layers between the tokens, with the edges of the graph as a bias. No token has a fixed place, so one network works for all `N` and `M`.
- **Output, in sequence.** First the target and the job, or integrate, wait or deliver. Then the worker for this job. Then the message level, and which posts. The chance of an order is the product of the three. So there is no list of all combinations.
- **Mask.** Orders that the rules or the budget do not allow. With the rules for *wait* and *integrate*, no project can go on without an end. Also a test of the only, integrated version of a module, if the money cannot pay for this test and a fix at the lowest prices of the team. The baselines get the same mask.
- **Start.** The network first learns to copy the adaptive heuristic. Then only the critic learns, with a fixed policy, until it predicts the returns well. Then PPO improves both. So the first updates do not destroy the copied policy. We also train once without this start, to see what it gives.
- **Training.** PPO on full projects, with `N` from 3 to 20 mixed. There are no short projects. Each step pays its price at once: `−0.05·Δmoney/budget − 0.05·Δtime/deadline`. The score comes at the end. Without discount, the sum is exactly the objective. The advantages use GAE, because a project can have 150 to 400 steps. The entropy bonus is the sum of the entropies of the three choices, each for the choices before it. We use 2 seeds, and report both.
- **Hardware.** The RTX 4060 of the WSL computer, with 8 GB. The tests also run on a processor without a card.

## 7. Baselines

Each baseline has parameters. We tune them for each `N` on the tuning projects.

| Baseline | What it does |
|---|---|
| **Broadcast** | All free workers test, and everybody reads all full posts |
| **Best fixed workflow** | The best one of a grid: 1, 2, 3 or 5 testers, reject by one report or by a majority, message level and number, with or without a gate, 1 or 2 drafts, clean rounds, 0 to 3 fixes, a test again after a parent changed, compact at a fixed length. The order of the modules is fixed at the start: by the graph, or by value for the expected price. It can leave out a fixed share of the modules with the lowest value for their price. Workers get jobs at random, by public score, or by score for writing and by price for tests. |
| **Greedy** | The job with the highest expected gain for each dollar, from the belief filter |
| **Adaptive heuristic** | The belief filter, the critical path, the thresholds of T1 to T3, and it leaves modules with a low value for their price. This is the main opponent. |
| **Informed heuristic** | The same, but it knows the true values of the workers. The difference shows what learning about workers can give. It is not a fair opponent. |
| **Strong model** | One strong model with the best workflow for one model |
| **Mixed team** (optional) | `N − 1` cheap workers and the strong model, with the same small budget. It pays for only two or three jobs of the strong model. Does RL keep them for the hubs? |
| **Three strong models** | The same in parallel, to separate the effect of parallel work |

**Four sets of projects** with different seeds: training, tuning, 1,000 projects for the check of the room, and 1,000 projects for the results. Nothing is decided on the last set. All policies play the same projects.

## 8. Assumptions to test

| # | Assumption | Evidence that supports it | If it is false |
|---|---|---|---|
| **H13** | RL is better than the best fixed workflow for `N` = 10 and 20. | The 95% interval of the difference in the objective is above 0, for each seed | We report the difference, and which mechanism gives no room |
| **H14** | RL is better than the best heuristic: the better one of greedy and adaptive on the tuning projects. | The same | The strong result is then the heuristic from T1 to T3, and we say so |
| **H15** | The gain of RL over the best fixed workflow grows with `N`. | The gain for `N` = 20 minus the gain for `N` = 3 has an interval above 0 | We show the curve |
| **H16** | Broadcast becomes worse when workers are added, and RL does not. | The two curves over `N` | We show where T4 and the simulation differ |

**Check before the long training.** Compare the best fixed workflow, the adaptive heuristic and the informed heuristic. This shows how much room there is. The informed heuristic is not an upper limit, because it can still plan badly.

**If there is little room** (the adaptive and the informed heuristic are both less than 2 points better than the best fixed workflow at `N` = 10), we can change the world **once**, before the first PPO run. The results then show the numbers of both worlds, and what changed. After the first PPO run, the world does not change.

## 9. Outputs

1. **Scaling:** score, money, minutes and objective for `N` = 1, 3, 5, 10 and 20, with all baselines. Also the gain of RL over the best fixed workflow and over the better one of the greedy and the adaptive director.
2. **Communication limits:** the same gains when `η`, `λ_m`, `ρ_0` or the bandwidth becomes worse, one at a time. The baselines are tuned again at each point. The policy is not trained again.
3. **What the policy learned:** who works on what, how fast it finds the good verifiers, the message level by state, when it waits for an upstream test, when it compacts, and which modules it leaves out. A heatmap shows which tier gets which job, on hubs, inner modules and leaves. We compare the waits, the number of posts and the compacts with T1 and T2.
4. **Value of each mechanism:** take one away from the world, and measure the gain of RL again: memory, compact, several drafts, message levels, ripple. For each world, we tune the baselines again, and train the policy a little more from its present state.
5. **Win map against the strong model:** the team gets 1, 2, 4 or 8 times the money, and all workers have the same `φ`, for `N` = 3, 10 and 20. We compare it with the condition of T4. Nothing is tuned or trained again. A lower price ratio needs no map: it only divides the money that the team pays.
6. **One project as a time chart:** RL and the best fixed workflow on the same project.
7. **Stress test:** workers become slow or go offline during the project. The policies do not know that this can occur.

## 10. Code and documents

| File | Content |
|---|---|
| `src/cheap_teams/swe_dag.py` | The world, the ranges, the simulator for many projects at once |
| `src/cheap_teams/swe_rules.py` | The formulas of T1 to T4 |
| `src/cheap_teams/swe_belief.py` | The belief filter |
| `src/cheap_teams/swe_directors.py` | The baselines |
| `src/cheap_teams/swe_ppo.py` | The network and PPO |
| `src/cheap_teams/swe_scenes.py` | Other versions of the world, for outputs 2, 4 and 7 |
| `scripts/simulate_swe.py` | Tuning, training, and the tables `swe_…` in `results/results.sqlite`. Each part can run alone. |
| `scripts/plot_swe.py` | The figures, from these tables |
| `docs/swe/theory.md`, `docs/swe/results.md` | The model with the proofs, and the results |
| `tests/test_swe_*.py`, one for each file above | See below |

When these exist, update the [research question](../research-question.md), the [roadmap](../roadmap.md) and the README. The results of the OI experiment stay, as the reason for this design.

**Tests**

- T1 to T4: each formula against a simulation, on both sides of each threshold.
- Simulator: money and time never pass the limits, no job uses a hidden value in what the controller sees, a wrong ancestor gives 0 for its descendants, the ripple breaks the right share of children, and the same seed gives the same project.
- The simulator gives the numbers of L1 for one module and one worker.
- Policy: the mask holds, the chances of all orders add up to 1, a different order of workers or modules gives the same chances, and PPO comes near to the exact best plan on a very small project (2 modules, 2 workers).
- All tests of the OI experiment pass.

## 11. Order of the work

Each step leaves something that works.

1. The world with one message level and no context, the fixed workflows, and its tests
2. T1 to T4 with proofs and tests
3. Contexts, message levels, families, candidates and failures
4. Commit the ranges. Then all baselines, tuning, and the check of the room.
5. The policy and PPO: first on a small project, then on all sizes
6. The outputs, the figures and the results
7. One review by Codex of the theory and the code, as the [project rules](../../AGENTS.md) say

Steps 1 to 4 come first, with this [plan](plan.md). Step 5 starts only after the check of the room.

The report is due on January 10, 2027. **If the work is late,** cut in this order: the mixed team, the stress test, the win map, three strong models, and output 4. Do not cut the adaptive heuristic, the scaling curves or the seeds.

## 12. Left to the builder

- The exact form of the random graphs, the network size and the settings of PPO
- How the simulator stores many projects of different sizes at once
- The exact update rules of the belief filter
- The parameter grids of the baselines, if each baseline gets about the same number of trials
- The colors and the layout of the figures

## 13. Second round

Written on 2026-12-28, for approval. What this section does not name stays as in the first round.

### Why

In the first round, the strong model had no money limit, one project cost it only $0.94, and a deadline stopped it after 43 minutes. The second round uses real prices, larger costs and the same limits for both sides. **Score, money and time are three separate results.**

**Goals**

1. Show at which money limit and which value of time a team of small models is better than one Fable, and where it is not.
2. One RL policy for all team sizes, money limits and values of time, compared with heuristics that are tuned for the same cases.
3. Correct the faults that the review of the first round found.

**What would make it fail:** one side gets a rule that the other side does not get, a baseline stays at the edge of its grid, or we change the world after the first PPO run.

### Decisions

| Topic | Decision | From |
|---|---|---|
| Strong model | Price and ability of Claude Fable 5.2. It has a money limit too. | User |
| Small models | None costs more than DeepSeek V4.1 Flash. The gap to Fable grows with the difficulty. | User |
| Size | A project costs Fable more than $50 if the limit allows it | User |
| Deadline | None | User |
| Time | A third dimension, beside score and money | User |
| How time enters | Approach A below | My choice |
| One draft of Fable | $3, not the $2 of the first proposal. All prices grow by the same factor, so no score changes. Only the dollars on the axes change. | My choice, for the $50 |

### Approaches for time

| Approach | For | Against |
|---|---|---|
| **A. A stated value of an hour (my choice).** Each project says how many points one hour costs. All directors see it. | One policy learns to be fast or careful. A sweep of the value draws the full trade between score, money and time. | The heuristics must be tuned for more cases |
| **B. Time is only reported** | Simplest | No director has a reason to be fast, so parallel work has no value in the training |
| **C. A swept deadline** | The limits of money and time look the same | It is the deadline again, and it kept Fable at $15 |

### Prices, ability and minutes

| Model | Price of a draft | Odds lower than Fable: easy / medium / hard | Minutes of a draft |
|---|---|---|---|
| **Fable 5.2** | $3 ($2.5–3.5) | 1 | 6–11 |
| **1. Best small**, like DeepSeek V4.1 Flash | $0.12 ($0.08–0.30) | 1.5–2 / 3–5 / 10–50 | 3–20 |
| **2. Middle**, like MiMo V2.6 Flash | $0.06 | 1.5–2 times lower than the best small model | 3–20 |
| **3. Nano**, like Hy4 Flash | $0.022 | 2–3 times lower than the best small model | 3–20 |

- The prices and the minutes come from public runs of these models on the same tasks: [Vibe Code Bench](https://vals.ai/benchmarks/vibe-code), [Terminal-Bench 4.0](https://vals.ai/benchmarks/terminal-bench-4) and SWE-bench Multimodal. Fable used $0.24–0.54 for each minute. DeepSeek needed 0.4 to 2.5 times the minutes of Fable. The factor for hard modules is an estimate from one benchmark.
- One draft, two tests and one fix for each module cost Fable about $94.
- Specialists stay: in tiers 2 and 3, a worker can be good at one or two kinds of bugs.
- Tiers 1 / 2 / 3 for each `N`: 1/0/0, 2/1/0, 2/2/1, 3/4/3 and 5/7/8 for `N` = 1, 3, 5, 10 and 20. Each team is a part of the next one.

### Limits and objective

- A project ends when the director delivers, or when no job fits in the money that is left.
- **Money limit:** the same dollars for each team and for Fable. Training draws it from $3 to $150, on a log scale. The results use $5, $15, $50 and $150.
- **Value of an hour, `h`:** training draws it from 1 to 30 points, on a log scale. The results use 1, 5 and 25.
- **Objective:** `100·score − 0.1·dollars − h·hours`. If a complete project is worth $1,000, then $1 is 0.1 points, and `h` = 10 means that one hour of waiting costs $100.
- The objective only trains and tunes the directors. Each result shows score, dollars and hours separately.

### Corrections

| Fault of the first round | Correction |
|---|---|
| The win map changed the false alarms of the cheap workers only | A new win map over the money limit and `h`. Both sides keep their own `φ`. The `money … false …` scenes go away. |
| `stop` is at the edge of its grid | Larger grids, until no tuned value is at an edge that can still move |
| The fixed workflow cannot prepare mocks | A new switch: mocks for no module, for modules with parents, or for all |
| Compact is too cheap, with about one for each job | It pays for the context that it reads, as each other job does |
| "RL finds good testers" mixed the choice of the tier and of the worker | Compare workers inside one tier, for `N` = 10 and 20, for each seed |
| The heatmap has no hubs, and counts a compact as module 0 | Split it into hubs, inner modules and leaves. A compact has no module. |
| The two seeds copied different teachers | Both copy the same tuned heuristic |
| The belief filter learns the B2 rate from unit tests without mocks, and mixes the skill for fixes and drafts | Correct both |
| `results.md` and section 6 say that the training used 3 to 20 workers | It also used 1. Correct the text. |
| No formal definition of the problem, and few sources | Add to the [theory](theory.md): the partly observed semi-Markov decision process, with states, orders, observations, random durations and the critic that sees the hidden state. Cite Graham (1969), PPO, GAE, DAgger and asymmetric actor-critic. |

T4 compares minutes and prices, so it stays. Its example gets the new numbers.

### What a quick test shows

192 projects, the adaptive heuristic with the settings of the first round, no RL, a limit of $150 and `h` = 1. Dollars are for a $3 draft. The minutes of Fable were 3–12 for each draft.

| Hours | 1 small: score, cost | 3 small | 10 small | 1 Fable | 3 Fable |
|---|---|---|---|---|---|
| 0.5 | 9.3, $0.4 | 11.6, $0.7 | 11.8, $1.6 | 16.1, $9 | 24.8, $32 |
| 1 | 12.0, $0.6 | 14.4, $1.2 | 13.4, $2.8 | 24.6, $16 | 32.5, $57 |
| 2 | 14.8, $1.2 | 17.0, $2.3 | | 32.5, $29 | 36.8, $98 |
| 5 | 16.1, $2.6 | 20.1, $5.2 | | 41.9, $64 | |

- Fable passes $50 between hour 3 and hour 5.
- Small models win on money, and Fable wins on score and time. With the same few dollars, the small team is better. With the same hours and enough money, Fable is better. So the win map has a real boundary.
- Ten small models are not better than three here. The first round shows the same problem for heuristics, so this is the room for RL.
- **Risk:** ten small models give about 370 orders in one hour, and they can go on for many hours. So episodes are longer than in the first round. The first step of the work measures the length and the speed. A project stops after 2,000 orders, only to protect the simulator. We report how often this occurs.

### Hypotheses

| # | Assumption | Evidence that supports it | If it is false |
|---|---|---|---|
| **H17** | RL is better than the best tuned baseline for `N` = 10 and 20, as a mean over the 12 cases | The 95% interval of the difference in the objective is above 0, for each seed | We show in which cases it is better |
| **H18** | With a limit of $5 and with $15, the RL team has a higher score than one Fable. In the quick test, $15 is near the point where the lines cross. | The interval of the difference in the score is above 0, for each limit | We show the limit where the lines cross, if there is one |
| **H19** | One policy uses the value of time: with a higher `h`, it needs fewer hours | Hours fall from `h` = 1 to 5 to 25, for each `N` | The policy ignores `h`, and we train one policy for each value |

Fable alone uses the best tuned heuristic for one worker. RL trains only on teams of small models. This is the same rule as in the first round, and the text of the results says it.

### Outputs

1. **Three dimensions:** score against dollars, one panel for each `h`, with hours at each point. The points that no other point beats on all three are marked.
2. **Win map:** money limit against `h`, for `N` = 3, 10 and 20 against one Fable: the difference in score, dollars and hours.
3. **Scaling:** the objective over `N`, with all baselines.
4. **What the policy learned**, with the corrected measures, and how it changes with `h` and with the limit.

The communication limits, the value of each mechanism and the stress test of the first round are not run again, unless time is left. Their old numbers are for the old world, and the results say so.

### Order of the work

1. World, prices, value of time and corrections, with tests. Measure the length and the speed of projects.
2. Commit the ranges. Tune all baselines and check the room. If there is little room, the world can change once, as in section 8.
3. Train two seeds on the WSL computer, for all sizes, limits and values of time.
4. Results, figures, theory text and one Codex review of the changed model.

**If the work is late,** cut in this order: three Fables, `N` = 5, the second seed. The report is due on January 10, 2027.

**Left to the builder:** how the baselines are tuned for the 12 cases in the available time, if each baseline gets the same number of trials for the same cases, and how the network reads the limit and `h`.
