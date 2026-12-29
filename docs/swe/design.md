# SWE design: many cheap models build one software project

Approved on 2026-12-28. This is the only setup of the SWE simulation. It is a simulation and does not call a model. The OI experiment tests three real models, and has its own [design](../oi/design.md).

It replaces an earlier setup completely: another price list, a deadline, and no money limit for the strong model. That setup and its results are in Git at `5bca4db`. None of its results is used here. [Section 11](#11-what-is-removed) lists what goes away.

## 1. Purpose

**Question.** A team of up to 20 small models builds a full software project. The other side is one Claude Fable 5.2, with the same money limit. For which limits and which value of time is the team better? Can one rule learned by RL direct the team better than workflows and heuristics that are tuned for each case?

**Score, dollars and hours are three separate results.** No result hides one of them in another.

**Goals**

1. A model of a project with coupled modules, different workers, limited contexts and three kinds of messages.
2. Four theorems, T1 to T4, with proofs and numerical checks.
3. One RL policy for all team sizes, money limits and values of time.
4. A map that shows where the team wins against Fable, and where it does not.
5. Evidence of how RL uses ten workers.

**What would make this part fail**

- RL wins only because the baselines are weak or not tuned for the case.
- One side gets a rule, a limit or an end that the other side does not get.
- We change the world after the first PPO run.
- The policy sees something that the baselines do not see.
- The results do not say where RL does not help.

**Not in scope:** real model calls, changes to the runner of the OI experiment, and training of language models.

## 2. Decisions

| Topic | Decision | From |
|---|---|---|
| Setup | One version only. Everything runs again. | User |
| World | A project as a graph of modules | User |
| Team | Up to 20 small models of different kinds. No fixed lead. | User |
| Strong model | Price and ability of Claude Fable 5.2, with the same money limit as the team | User |
| Small models | None costs more than DeepSeek V4.1 Flash. The gap to Fable grows with the difficulty. | User |
| Size | A project costs Fable more than $50 if the limit and the value of time allow it | User |
| Time | A third dimension. No deadline. Each project states the value of an hour. | User |
| Messages | Three levels: bit, summary, full. The policy selects who gets what. | User |
| Controller | A dispatcher: when a worker is free, it selects the next job | User |
| Price of a Fable draft | $3, with a lowest limit of $8 | My choice, see [section 4](#4-limits-end-and-objective) |
| RL for Fable | The same policy also directs one Fable alone, so that both sides can have RL | My choice |
| Library | PyTorch on the RTX 4060 | My choice |

### Approaches

| Approach | For | Against |
|---|---|---|
| **Dispatcher (selected).** The clock goes to the next finished job. The policy gives one order at a time. | The critical path becomes real. One network works for all sizes. | Long episodes |
| Rounds: all workers get orders at the same time | Simplest | One slow worker stops everybody |
| Rule tuner: RL switches between handmade rules | Fast training | The handmade rules limit the gain |
| **A stated value of an hour (selected).** All directors see it. | One policy learns to be fast or careful. A sweep draws the trade between score, dollars and hours. | The baselines must be tuned for more cases |
| Time is only reported | Simplest | No director has a reason to be fast |
| A swept deadline | Looks like the money limit | It stops projects that are still worth it |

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

- `N` is 1, 3, 5, 10 or 20. Each small worker belongs to one of 4 **families** and one of 3 **tiers**. The controller sees the family, the tier, the prices and a noisy public skill score.
- **Hidden values** of worker `i`: skill `a_i(z)`, chance `t_{ik}` to find a bug of kind `k`, false alarms `φ_i`, no result `ν_i`, and speed. In tiers 2 and 3, a worker is good at one or two kinds of bugs and weak at the others. The controller does not see which.
- **Same family.** If the verifier and the author have the same family, the verifier misses the bug with chance `ρ_fam`, in addition to its normal chance. Drafts of the same family for the same module share one random draw with the same chance. This is also true for Fable, when it tests its own work.

| Model | Price of a draft | Odds of a right draft, lower than Fable: easy / medium / hard | Minutes of a draft | `φ` |
|---|---|---|---|---|
| **Fable 5.2** | $3 ($2.5–3.5) | 1 | 6–11 | 0–0.4 |
| **1. Best small**, like DeepSeek V4.1 Flash | $0.12 ($0.08–0.20) | 1.5–2 / 3–5 / 10–50 | 3–20 | 0.1–0.3 |
| **2. Middle**, like MiMo V2.6 Flash | $0.06 ($0.05–0.075) | 1.5–2 times lower than tier 1 | 3–20 | 0.05–0.25 |
| **3. Nano**, like Hy4 Flash | $0.022 ($0.018–0.027) | 2–3 times lower than tier 1 | 3–20 | 0.2–0.4 |

- **Source.** Three public benchmarks give the score, the cost and the minutes of a whole task (read on 2026-12-28):

  | Model | [Vibe Code Bench](https://vals.ai/benchmarks/vibe-code) 1.1.1 | [Terminal-Bench 4.0](https://vals.ai/benchmarks/terminal-bench-4) | [SWE-bench Multimodal](https://vals.ai/benchmarks/swebench-multimodal) |
  |---|---|---|---|
  | Claude Fable 5.2 | 83.52%, $22.13, 40m37s | 65.15%, $14.56, 55m07s | 62.29%, $1.84, 7m40s |
  | DeepSeek V4.1 Flash | 74.64%, $0.58, 16m14s (version 1017) | 31.82%, $0.54, 41m10s (version 1017) | 46.46%, $0.23, 19m24s |
  | MiMo V2.6 Flash | 56.57%, $0.56, 50m13s | 24.24%, $0.21, 2h25m | Not listed |
  | Hy4 Flash | 61.58%, $0.12, 16m48s | 15.15%, $0.10, 32m27s | Not listed |

  - **Prices.** The ranges are near the measured cost ratios of the first two benchmarks, but not equal. Fable costs 38, 27 and 8 times more than DeepSeek (here 15–37.5 times, for a Fable draft of $3), 40 and 69 times more than MiMo (here 40–60), and 184 and 146 times more than Hy4 (here 111–167).
  - **Minutes.** Fable used $0.24–0.54 for each minute. The small models needed 0.4 to 2.6 times its minutes.
  - **Odds.** For whole tasks, the odds of DeepSeek are 1.7, 4.0 and 1.9 times lower than those of Fable. MiMo has a lower score than Hy4 on Vibe Code Bench, and a higher one on Terminal-Bench.
  - **Assumptions.** No benchmark here gives scores for easy, medium and hard tasks. So the growth of the gap with the difficulty, and the 10–50 for hard modules, are assumptions. The split of a whole task into jobs, with a price, minutes and odds for each, is also an assumption.
- **Cost of a full project.** Let Fable make one draft, a unit test, an integration test and a fix for each of 13 modules. At the list price, this is `13·$3·(1 + 0.4 + 0.5 + 0.5) = $94`. With the [price factor](#values) of the contexts, it is `13·$3·(1·0.9 + 0.4·1.5 + 0.5·1.9 + 0.5·2.3) = $140`: each module starts with 4K tokens and the ramp-up of 6K, so the four jobs have contexts of 10K, 22K, 30K and 38K, without messages. The 12 compacts between the modules read 46K each and add `12·$3·0.1·2.7 = $10`.
- **Teams.** Tiers 1 / 2 / 3 are 1/0/0, 2/1/0, 2/2/1, 3/4/3 and 5/7/8 for `N` = 1, 3, 5, 10 and 20. Each team is a part of the next one, so growth only adds workers, as in T4.
- **Time.** The minutes of a job are log-normal. A job without a result uses three times its median minutes.

### Context

Each worker has a context of length `L_i`.

- Each job makes it longer. Each call pays for the full context. The price of a token does not depend on the length.
- If the worker knows the module or a direct neighbor from an earlier job, it does not pay the **ramp-up**, in tokens and minutes.
- The odds of a good result fall by the factor `exp(−λ_L·(L_i − L_0)/32K)`.
- **Compact** is one short job. It reads the full context once, pays for it as each other job does, and writes a short summary. It sets the length to `L_0`, and the worker forgets all modules. At 128K tokens, compact is the only job that is possible.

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
| **Deliver** | The stop order. It is always possible, and the project ends at once. The integrated candidates count. Jobs that still run are lost, and stay paid. |

### Values

All ranges go into one table in the code. **They are committed before any baseline is tuned.** [Section 8](#8-assumptions-to-test) says when they can change.

| Value | Range | Reason |
|---|---|---|
| No result `ν`: small models, Fable | 0–0.4, 0–0.1 | 7 of 19 early reports of the OI workers had no verdict. After the fixes of the runner, there were fewer. |
| Spread of job minutes (log-sd) | 0.5–0.8 | 0.60 for Gemma and 0.74 for Qwen, 49 jobs of the OI experiment |
| Failed call | 0.02 for each job | 19 of 818 calls ended with an error |
| Find `t`: special kind, other kinds, Fable | 0.5–0.9, 0.05–0.5, 0.4–0.9 | Not known. The early runs have too few true bugs. |
| Skill `a(z)` of Fable: easy, medium, hard | 0.95–0.99, 0.7–0.9, 0.3–0.6 | Assumption. Its scores on the [benchmarks](#workers) are 0.62–0.84, without a split by difficulty. |
| `γ`, `ψ` | 0.1–0.6, 0.3–0.9 | Not known |
| `ρ_fam`, `ρ_0` | 0.1–0.6, 0.02–0.3 | Models often fail on the same problems ([review](../literature-review.md)) |
| `η`, `η_F` | 0.2–0.7, 0–0.2 | Not known |
| `λ_m`, `λ_L` | 0.02–0.3, 0–1 | Not known. Reading uses up room for reasoning ([review](../literature-review.md)). |
| Price of a job, compared with a draft | integration test 0.5, unit test 0.4, fix 0.5, prepare 0.5, compact 0.1 | Call limits of the OI experiment |
| Minutes, compared with a draft | 0.7, 0.6, 0.7, 0.7, 0.2 | Not known |
| Time limit of a job | 3 times its median minutes | The longest real job took 3.7 times the median |
| Chance to find a simple bug: small models | 0.4–0.9 | OI experiment |
| Context: start, growth by a draft, by another job | 4K, 12K, 8K tokens, and the messages | Real prompts: median 10K to 13K, 90% below 24K |
| Price factor of a job with a context of `L` tokens, also for compact | `0.4 + 0.6·L/12K` | A draft with 12K tokens costs the list price |
| Ramp-up | 6K tokens, and 0.25 times the minutes of a draft | Not known |
| Odds factor of a fix: bit, best detail `g` | 1–1.5, 2–6 | OI experiment: up to 7.5 for full posts |
| Copying `ρ_0` and overload `λ_m` of a summary | One quarter, and one half, of those of a full post | Not known |
| Channel | 1K–4K tokens for each minute | Not known |
| Odds factors: a fix that sees other candidates, a test that reads posts, a unit test with mocks | 1–1.5, 1–2, 1–2 | Not known |
| Public skill score | The true log odds against Fable without the factor of the difficulty, with noise of sd 0.3 | Not known |

Only a report of a real bug of this module can have a useful detail for a fix. A false alarm has none.

## 4. Limits, end and objective

- **Money limit `B`.** The same dollars for each team and for Fable. A job starts only if its highest price fits in the money that is left. Training draws `B` from $6 to $200 on a log scale. The results use **$8, $20, $50 and $150**.
- **Value of an hour `w_H`.** Training draws it from 0.7 to 20 points on a log scale. The results use **1, 5 and 15**.
- **Objective:** `100·score − w_H·hours − w_D·dollars`, with `w_D` = 0.1. If a complete project is worth $1,000, a dollar is 0.1 points, and `w_H` = 5 means that an hour of waiting costs $50. The objective only trains and tunes the directors.

**A project ends only when the director gives the order *deliver*.** Without money for a job, only integrate, wait and deliver are possible, so the end comes soon.

- **There is no limit on the number of orders.** Such a limit would cut ten workers after a few hours and never touch Fable: at $20 and `w_H` = 1, ten small models give about 1,500 orders and Fable 37.
- A guard protects the simulator against a policy that never delivers. It is in hours, and the same for all teams: 24 hours. We report how many projects reach it. If it is more than 1% for any director, we double it for all and run again.
- The training does not cut projects either. PPO collects 96 orders at a time, the critic estimates the rest, and the project goes on in the next part.

### Why these values

A scratch copy of the simulator got the numbers of this document, except the new prices of compact and of long contexts. The adaptive heuristic had a small search of its settings for each case, and 1,024 other projects gave the numbers. *Net* is the objective. These numbers only select the setup, and are not results.

**Value of an hour.** Best net points if the project must end after a given time. The money is not a limit here.

| Delivery after | 0.1 h | 0.2 h | 0.35 h | 0.5 h | 0.75 h | 1 h |
|---|---|---|---|---|---|---|
| Score: 3 small | 3.3 | 7.1 | 10.0 | 11.0 | 14.0 | 14.4 |
| Score: 10 small | | | | 14.7 | | 17.1 |
| Score: one Fable | 1.5 | 5.8 | 10.0 | 13.8 | 19.6 | 20.5 |

- **25 points for each hour collapses.** The tuned heuristic did nothing in 96% of the projects with 3 small models, and in 34% with Fable. The best result was about 2 points for 3 small models and 5 to 6 for Fable, so there is almost nothing to learn.
- **15 points does not have to collapse.** A stop after half an hour leaves 7 points for 10 small models, and Fable reaches 9. But the present heuristic, which has no plan for its end, still did nothing in 31% (3 small models) and 17% (Fable). So all baselines get a planned end ([section 7](#7-baselines)).
- **Check before the training:** if the best baseline does nothing in more than 10% of the projects at 15 points, the highest value becomes 10.

**Price of a draft and lowest limit.** The absolute price is important, because the limits and `w_D` are fixed in dollars. We keep $3, because Fable then passes $50: it spends $73 in 7 hours at `B` = $150 and `w_H` = 1. At 5 points it spends about $28, and stops because more time does not pay. At 10 points for each hour, a limit of $5 buys only one draft of Fable, and it scores 10. **$8 buys 2 to 3 drafts** and gives 14 to 15, and $10 gives 18 to 19. So the lowest limit is $8.

**Both sides have a region.** At `w_H` = 1, ten small models have 24 ± 3 points with $8, and Fable 13 ± 2. At $20, it is 29 ± 4 against 22 ± 2. These two cases have 192 projects each, and at most 12 hours. At 10 points for each hour and $8, the two sides are near each other: 9.6 net points for ten small models with a planned stop, and 9.2 for Fable. With $25, Fable has 13.

## 5. What the controller sees

The policy and all baselines get the same state:

- **The money left, the money limit `B`, the hours since the start, `w_H` and `w_D`**
- The channel, and the jobs that run now with their start times
- For each module: value, guess of the difficulty, graph, candidates, their authors, verdicts and out-of-date marks
- For each worker: family, tier, prices, public score, context length, known modules, and its history: jobs, minutes, failures, verdicts
- **A shared belief filter.** For each candidate, it keeps the chances of the hidden states. For each worker, it keeps estimates of `a`, `t`, `φ` and `ν`. It starts from the ranges of section 3, with one skill for each difficulty. It treats modules as independent, so it is an approximation.

Nobody sees the hidden states, the true values of a worker or the score. The values of the project (`γ`, `ψ`, `η`, `ρ`, `λ` and the factors `g`) are drawn for each project. Nobody sees them either, but all directors know the ranges.

**The [theory](theory.md) gets the formal problem:** a partly observed semi-Markov decision process with states, orders, observations, random durations, rewards, and the critic that sees the hidden state in the training only. It cites Graham (1969) for T4, and PPO, GAE, DAgger and asymmetric actor-critic for the training. T1 to T4 stay. T2 gets the new price of compact, and all examples get the new numbers.

| Theorem | Question |
|---|---|
| T1 | When should the work on the children wait for a test of the parent? |
| T2 | How many messages should a worker read, and when should it compact its context? |
| T3 | When are several drafts at the same time better than one draft and its fixes? |
| T4 | When does the team beat the strong model on all three measures, and which workflow collapses when the team grows? |

## 6. The policy

- **Input.** One token for each module, with its candidates, one for each worker and one for the project, which holds `B`, the money left, the hours and `w_H`.
- **Network.** A few attention layers between the tokens, with the edges of the graph as a bias. No token has a fixed place, so one network works for all sizes.
- **Output, in sequence.** First the target and the job, or integrate, wait or deliver. Then the worker. Then the message level, and which posts.
- **Mask.** Orders that the rules or the money do not allow. The baselines get the same mask.
- **Start.** The network first copies the best tuned heuristic. Both seeds copy the same one. Then only the critic learns, then PPO improves both. This start is necessary: to deliver at once gives 0 points, and random orders give less, so a policy without a start can learn to do nothing. During the training, we report the share of projects without a job for each `w_H`.
- **Training.** PPO with GAE and without discount. Each step pays `−w_H·Δhours − w_D·Δdollars` at once, and the score comes at the end, so the sum is exactly the objective. The teams are `N` = 1 to 20 small models, and one Fable. The limits and `w_H` are drawn for each project. We use 2 seeds and report both.

## 7. Baselines

**Each baseline is tuned for each team in each of the 12 cases (`B`, `w_H`), with the prices, ranges and the objective of this document.** Each one gets the same number of trials on the same tuning projects. No old setting is used, also not as a start.

| Baseline | What it does |
|---|---|
| **Broadcast** | All free workers test, and everybody reads all full posts |
| **Best fixed workflow** | The best one of a grid: 1, 2, 3 or 5 testers, reject by one report or by a majority, message level and number, with or without a gate, 1 to 3 drafts, clean rounds, 0 to 3 fixes, a test again after a parent changed, compact at a fixed length, **mocks for no module, for modules with parents or for all**. The order of the modules is fixed at the start. It can leave out a fixed share of the modules. Workers get jobs at random, by public score, or by score for writing and by price for tests. |
| **Greedy** | The job with the highest expected gain for each dollar, from the belief filter |
| **Adaptive heuristic** | The belief filter, the critical path and the thresholds of T1 to T3. This is the main opponent. |
| **Informed heuristic** | The same, but it knows the true values of the workers. It is not a fair opponent. |
| **One Fable** | The best of the fixed, greedy and adaptive director for one Fable, and the RL policy that directs one Fable |

- **All baselines get a planned end:** two new settings, the hours and the share of the money after which they start no new job, integrate and deliver. A third one says if they wait for the jobs that still run. A fourth one says how many workers share the price of time. Without it, they stop badly: at 10 points for each hour, the tuned heuristic with ten small models had 6.5 net points, and a plain stop after half an hour has 9.6.
- **No case with a worse setting than its neighbor.** After the tuning of each case, the cases with the same value of an hour also try the settings that were found for the other limits. The tuning is a random search, and the limit often changes little.
- **No grid that is too small.** If a tuned value is at an edge that can still move, one step past the edge plays 2,048 new projects against the tuned setting. If the 95% interval of the gain is above 0, the step plays 2,048 other new projects. If it is above 0 there too, the grid grows and that director and team are tuned again. Many tuned values are at an edge where they have no effect, so a rule without this test would not end.

**Four sets of projects** with different seeds: training, tuning, 1,000 projects for the check of the room, and 1,000 projects for the results. Nothing is decided on the last set. All directors play the same projects.

### Why ten small models were not better than three

In a first test with 192 projects, ten small models had 13.4 points after one hour and three had 14.4. **The cause was the setting of the heuristic, not the world.** 1,024 projects, one hour:

| Team and setting of the heuristic | Score |
|---|---|
| 3 small, tuned for this case, or with the old setting for 3 workers | 13.9 ± 0.9, 14.4 ± 0.9 |
| 10 small, the old setting for 10 workers, tuned for another budget | 13.9 ± 0.8 |
| The same 10, with the old setting for 3 workers | 17.5 ± 1.0 |
| The same 10, tuned for this case | 17.1 ± 1.1 |
| The same 10, tuned, and the true values of the workers are known | 18.6 ± 1.1 |
| 10 copies of the best small model, tuned | 17.4 ± 1.0 |

- On the same projects, tuned teams of 10 are 3.2 ± 0.8 points better than teams of 3. Wrong first beliefs about the workers do not remove this gain (4.1 ± 0.9).
- **The world also has a limit:** 3.3 times more workers give only a quarter more score. Better workers do not change this (0.4 ± 0.9 for ten copies of the best one). The hard modules and the graph limit all small teams.
- So the room for RL with ten workers is in two places: to use them at all if time is expensive (the heuristic keeps only 1.5 of 10 busy at 10 points for each hour), and to know who is good (1.5 ± 0.9 points after one hour).

## 8. Assumptions to test

A **case** is one pair (`B`, `w_H`). There are 12.

| # | Assumption | Evidence that supports it | If it is false |
|---|---|---|---|
| **H13** | RL is better than the best fixed workflow for `N` = 10 and 20, as a mean over the cases | The 95% interval of the difference in the objective is above 0, for each seed | We show in which cases it is better |
| **H14** | RL is better than the best heuristic: the better one of greedy and adaptive on the tuning projects, for each case | The same | The strong result is then the heuristic from T1 to T3, and we say so |
| **H15** | RL uses a large team: `N` = 10 is better than `N` = 3 | The same, and the policy loses points if we take away 7 of its 10 workers | We show which limit stops it |
| **H16** | With $8 and `w_H` = 1, the RL team of 10 has a higher score than one Fable, for the better director of Fable | The interval of the difference in the score is above 0, for each seed | We show where the lines cross, if they do |
| **H17** | One policy uses the value of time: it needs fewer hours if `w_H` is higher | Hours fall from 1 to 5 to 15, for each `N` | We train one policy for each value |

**Check before the long training.** Compare the best fixed workflow, the heuristics and the informed heuristic. If the adaptive and the informed heuristic are both less than 2 points better than the best fixed workflow at `N` = 10, as a mean over the cases, we can change the world **once**. After the first PPO run, the world does not change.

## 9. Outputs

1. **Three dimensions.** Score against dollars, one panel for each `w_H`, with the hours at each point. The points that no other point beats on all three are marked.
2. **Win map.** `B` against `w_H`, for `N` = 3, 10 and 20 against one Fable: the difference in score, dollars and hours, and the objective. Both sides keep their own false alarms.
3. **Scaling.** The objective over `N`, with all baselines.
4. **How RL uses ten workers,** in the two check cases:
   - Jobs that run at the same time, the share of busy minutes, and the effective number of workers: 1 divided by the sum of the squared shares of the work
   - Which tier gets which job, on hubs, inner modules and leaves. A compact has no module.
   - **Take workers away:** the same policy on the same projects, with only the first 3 of its 10 workers. The difference is the value of the other 7.
   - **Take the choice away:** the policy selects the job, and a random free worker does it. The difference is the value of the choice.
   - Does it find the good testers? We compare workers inside one tier, for the first and the last third of the project, for `N` = 10 and 20 and for each seed.
5. **Mechanism and stress checks,** see below
6. **One project as a time chart:** RL and the best fixed workflow

### Mechanism and stress checks

They are a part of the full run, and not optional. They use `N` = 10 and two cases:

- **($8, `w_H` = 1):** the money is short, and time is cheap.
- **($50, `w_H` = 5):** the money is enough, and time decides.

| Check | Change |
|---|---|
| **Communication** | The channel is 10 times slower. Posts lose more details. |
| **Mechanism** | No messages. Contexts never get long. |
| **Stress** | After 30 minutes, 3 of 10 workers give no results any more, and 3 of 10 need 4 times the minutes. No director knows that this can occur. |

The baselines are tuned again for each change, except for the stress check. The policy is not trained again. So a check shows how the trained policy holds, and the difference between the two sides, but not the best policy for the changed world. More checks (no ripple, one draft, more copying, more overload) run only if time is left.

## 10. Code and tests

The files stay: `swe_dag.py` (world), `swe_rules.py` (T1 to T4), `swe_belief.py`, `swe_directors.py`, `swe_ppo.py`, `swe_scenes.py` (the changed worlds of the checks), `scripts/simulate_swe.py`, `scripts/plot_swe.py`, and one test file for each.

**Corrections in the code**

- The belief filter learns the rate of B2 reports only from tests that can find B2, and the skill of a writer only from drafts.
- A compact pays for the context that it reads, with the price factor of the other jobs.
- A compact does not count as a job on module 0.
- The higher token price above 32K tokens goes away. It was the price of Qwen, which is not in the new list.

**Tests**

- T1 to T4: each formula against a simulation, on both sides of each threshold.
- The money never passes the limit, for the small teams and for Fable. *Deliver* is always possible, also as the first order. A long project of 20 workers is not cut by a number of orders.
- All directors see `B`, the money left, the hours, `w_H` and `w_D`. No hidden value is in what they see.
- The sum of the rewards is `100·score − w_H·hours − w_D·dollars`.
- A wrong ancestor gives 0 for its descendants, the ripple breaks the right share of children, and the same seed gives the same project.
- The mask holds, the chances of all orders add up to 1, a different order of workers or modules gives the same chances, and PPO comes near to the exact best plan on a very small project.
- All tests of the OI experiment pass, and its files do not change.

## 11. What is removed

These parts of the earlier setup go away. Git keeps them. All of them are removed.

- **Code:** the four old tiers and their prices, the deadline and its settings, the strong model without a limit, the scenes with more money and other false alarms, and the old win map. No switch selects an old setup.
- **Results:** `docs/swe/results.md`, all `docs/figures/swe-*.png`, the two trained policies, and all tables `swe_…` in `results/results.sqlite`. The tables of the OI experiment stay. New files with the same names come only from the new run.
- **Documents:** the two old plans, and the old answers in the README, the [research question](../research-question.md) and the [roadmap](../roadmap.md).

## 12. Order of the work

The [plan](plan.md) has the tasks.

1. **World:** remove the old setup, then prices, tiers, limits, end, objective and corrections, with tests.
2. **Theory:** the formal problem, T2 and the examples.
3. **Baselines:** the planned end, mocks, larger grids, and the tuning for each case.
4. **One Codex review** of the changed model. It comes before the long runs, because a fault that is found later would need a second full run.
5. **Tuning run:** measure the length and the speed of projects, commit the ranges, tune, and check the room, the grid edges and the share of projects without a job.
6. **Training:** two seeds on the WSL computer.
7. **Full run:** all outputs of section 9, with the mechanism and stress checks, and the documents.

The report is due on January 10, 2027. **If the work is late,** cut in this order: `N` = 5, the time chart, the second seed. Do not cut the tuning for each case, the two diagnoses that take workers and choices away, or the mechanism and stress checks.

**Left to the builder:** the network size and the settings of PPO, how the tuning uses one batch for many cases, how the network scales `B` and `w_H`, and the layout of the figures.
