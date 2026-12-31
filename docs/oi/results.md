# OI results

What the [model](theory.md) says about the three questions. All numbers come from [simulate.py](../../scripts/simulate.py), with random teams from the [ranges of the design](design.md#values). Only the real runs ([olympiad problems](#real-runs-gpt-alone), software tasks: [pilot](#pilot-on-software-tasks) and [wave 2](#wave-2-on-software-tasks)) come from real models. The rule is a first one: after the pilot, we train it again with better ranges.

One point is one percent of the full score. The **objective** is the score minus the price of money and time, at most 5 points for each. An interval is a 95% interval over random teams. It does not contain the noise of the training. We drew 2,000 random teams: the first half selects the best routine of each side, and the second half gives the results.

## Short answers

1. **Can the team beat GPT?** On the real problems, not in the score: GPT gets full points on all 24. In simulation, in the score, in half of the cases. On all three of score, money and time, seldom. On 1,000 random cases, the team with the RL rule and GPT have the same mean score (65.6). The team uses $0.07 and 25 minutes, and GPT uses $0.26 and 21 minutes. The team wins on all three in 14% of the cases, and GPT in none.
2. **When do the workers pay?** In all worlds that we tested. A team with workers is 5 to 7.5 points better than the lead alone. The most important single choice is that the lead reads the full bug reports of the workers.
3. **Does the RL rule help?** A little: 0.3 to 0.5 points more than the best fixed routines in full runs. This is about as much as one training differs from another.

## Real runs: GPT alone

GPT-6.1 Sol played each of the 24 [selected problems](../../data/problems.csv) once, on December 30, 2026 (runs 25 to 48 in `results/results.sqlite`). No run failed, and no answer was cut off.

| GPT alone | Score | Money, mean (range) | Minutes, mean (range) |
|---|---|---|---|
| Real runs | **100 on all 24** | $0.18 (0.05–0.33) | 5.3 (1.3–8.8) |
| Simulation | 65.6 | $0.26 | 21 |

- **No team can get a higher score on these problems.** So the real runs cannot support H8. By the [win rule](../research-question.md#oi-experiment), the team wins only if it also gets full points, with no more money and no more time.
- **The ranges of the simulation make GPT too weak and too slow.** The comparisons with GPT below do not describe these problems.
- **GPT finds its own mistakes.** Its first saved program had full points on 12 problems, and 0 to 43 points on the other 12. It replaced each of these before the end.
- The problems are from 2024 and 2025 and are public. GPT can know some of them from its training. We cannot test this.

## Pilot on software tasks

Four tasks of [DeepSWE](design.md#9-real-test-on-software-tasks), one run of each side, on December 31, 2026 (runs 49 to 68). A task is solved only if all hidden tests pass.

| Task | Flash alone | RL team | GPT-6.1 Sol | V4 Pro |
|---|---|---|---|---|
| wasmi-trap-coredumps | **solved** | 20 of 22 new tests | **solved** | no |
| kea-atomic-signal-selectors | no | 11 of 12 | 11 of 12 | **solved** |
| testem-bail-on-test-failure | **solved** | 89 of 90 | 89 of 90 | – |
| koota-composite-trait-aspects | no, endless loop | **solved** | **solved** | – |
| **Solved** | 2 of 4 | 1 of 4 | 2 of 4 | 1 of 2 |
| Money, mean | $0.12 | $0.26 | $0.72 | $1.55 |
| Minutes, mean | 19 | 22 | 13 | 34 |

- **The tasks are hard enough.** No side solves all of them. Four tasks cannot show which side is better.
- **The call limit holds the team back, not the money.** In all 4 team runs, the lead used all 80 calls of its write job. Alone, it needed 96 to 261 calls. The team used at most $0.34 of its $2.
- **The workers approve wrong code.** In each of the 3 tasks that the team did not solve, a worker gave the verdict "no bug" on the final program.
- **The workers cost more than the lead:** 72% of the money of the team.
- V4 Pro has only 2 runs. We stopped its other runs, because of a busy provider or because of the price.

## Wave 2 on software tasks

Six new tasks, one run of each side, on December 31, 2026 (runs 69 to 92). All sides have 640 calls, and Kimi is in the team in the place of Qwen ([design](design.md#money-and-time)).

| Task | Flash alone | RL team | GPT-6.1 Sol | `deepseek-pro` |
|---|---|---|---|---|
| csstree-shorthand-expansion-compression | no | **solved** | **solved** | **solved** |
| helm-array-merge-strategies | **solved** | no | no | no |
| task-task-graph-export | **solved** | **solved** | **solved** | no |
| awilix-async-container-initialization | no | **solved** | no | no |
| httpx-multipart-response-parsing | no | no | **solved** | no |
| mashumaro-flattened-dataclass-fields | **solved** | **solved** | **solved** | **solved** |
| **Solved** | 3 of 6 | 4 of 6 | 4 of 6 | 2 of 6 |
| Money, mean | $0.06 | $1.22 | $0.58 | $0.58 |
| Minutes, mean | 16 | 47 | 12 | 6 |

- **The testers changed no result.** In all 4 tasks that the team solved, the first program of the lead was already right. In the other 2, no repair made it right. So the extra task against Flash alone comes from the first program of the lead, not from the teamwork.
- **Kimi cannot tell right programs from wrong ones.** It reported a bug in 12 of 13 tests of right programs, and in 3 of 5 tests of wrong programs. Its reports name special cases that the hidden tests do not check. Each report starts one more repair.
- **Gemma approves almost all programs:** 7 of 9 right ones and 3 of 4 wrong ones.
- **Kimi has 78% of the money of the team,** the lead has 8%. The team costs 20 times more than Flash alone, and 2 times more than GPT.
- The call limit does not hold the lead back now. It used 71 to 150 of its 160 calls to write.

## Controllers

![RL rule against fixed routines, and the value of each decision](../figures/policies.png)

A routine has a name such as "both, full, 2 clean": the lead writes and both workers prepare, then both workers test. After a reported bug, the lead fixes with full posts. After 2 test steps without a reported bug, submit.

| Policy, 1,000 random teams | Score | Money | Minutes | Objective |
|---|---|---|---|---|
| **RL rule** | 65.6 | $0.067 | 25 | 62.8 |
| Qwen, full, 3 clean (the best routine) | 65.2 | $0.047 | 26 | 62.5 |
| **Both, full, 2 clean** (the fixed routine) | 64.9 | $0.065 | 23 | 62.4 |
| Both, full, 3 clean | 65.1 | $0.069 | 24 | 62.4 |
| Both, full, 1 clean | 63.6 | $0.055 | 19 | 61.4 |
| Lead alone, own test to the end | 60.3 | $0.071 | 41 | 56.2 |
| Write and submit | 53.9 | $0.018 | 10 | 52.8 |
| **GPT**, own test, 2 clean | 65.6 | $0.257 | 21 | 61.3 |

**H10 in simulation.** The RL rule minus the best routine is 0.3 ± 0.3 points, so the interval is just above 0. The rule is 0.4 ± 0.2 points better than "both, full, 2 clean". But two trainings of the same rule differ too: the standard deviation is 0.24 points with 600 updates. The final rule has 2,000 updates and one seed.

**The fixed routine of the runner** is "both, full, 2 clean". "Qwen, full, 3 clean" is 0.1 points better in the model. But it is worse as soon as a tester repeats its verdict with chance 0.25, because it asks the same model three times.

**What the rule does.** It uses 6 steps in one run. In 16% of the steps it selects other jobs than the fixed routine, and in 46% other jobs than the best routine. The lead always reads full posts if it can. Both workers test in 74% of the test steps. A tester reads in only 8% of them, and the lead tests in 0.5%. The rule asks once for the slow program of Qwen and once for the generators of Gemma in almost every run.

### Check against the best plan

The best plan knows all values of the team, and it is exact for runs of 4 steps.

| PPO | Lost to the best plan |
|---|---|
| Trained on one known team, mean of 8 teams | 0.4 ± 0.2 (limit: 0.5) |
| General rule, 160 random teams | 1.5 ± 0.2 |
| "Both, full, 2 clean", the same teams | 1.2 ± 0.2 |

So PPO finds almost the best plan if it knows the team. The general rule does not know it, and in these short runs it is not better than the fixed routine. Its gain comes only in longer runs, where it can learn from more verdicts.

### Value of each decision

We trained the rule again without one decision, with 600 updates and 4 seeds each. The interval is over 1,000 teams, for the mean of the seeds. The last column shows the lowest and the highest seed.

| Without | Points lost | Seeds |
|---|---|---|
| Full posts for the lead | 2.0 ± 0.2 | 1.7 to 2.5 |
| Qwen | 0.6 ± 0.2 | 0.4 to 1.0 |
| Prepared files | 0.5 ± 0.2 | 0.1 to 0.9 |
| Own decision when to submit | 0.5 ± 0.1 | 0.2 to 0.8 |
| Gemma | 0.3 ± 0.2 | 0.0 to 0.9 |
| Short posts for the lead | 0.1 ± 0.1 | −0.2 to 0.3 |
| Reading by testers | −0.1 ± 0.1 | −0.3 to 0.4 |
| Tests by the lead | −0.2 ± 0.1 | −0.6 to 0.5 |

Full posts, Qwen, the prepared files and the own decision when to submit help with every seed. The rule does not need short posts, reading by testers or tests by the lead.

### Price of communication

We multiplied the price of reading by 1, 3, 10 and 30. The lead reads full posts after almost every bug that a worker reports, at each of these prices. The share of test steps with a reader stays at 7%. A post is cheap compared with a new program, so in this range the price does not stop the communication. For testers, the loss of an independent view matters more ([L6](theory.md#l6-when-a-tester-should-read)).

## Team against GPT

The [win rule](../research-question.md) uses score, money and time. The table shows 1,000 random cases of the RL rule against the best routine of GPT.

| Odds of GPT | Cases | Higher score | Team wins on all three | GPT wins on all three | Score difference | Objective difference |
|---|---|---|---|---|---|---|
| All | 1,000 | 51% | 14% | 0% | 0.0 ± 0.6 | +1.6 ± 0.6 |
| Below the lead | 190 | 91% | 24% | 0% | +8.4 ± 1.1 | +9.9 ± 1.1 |
| Above the lead | 810 | 42% | 11% | 0% | −1.9 ± 0.6 | −0.4 ± 0.6 |

In all other cases there is a trade-off: the team is cheaper, and GPT is faster or has a higher score.

![Team minus GPT for three false alarm rates](../figures/win-map.png)

For this map, the team has values near the middle of the ranges, and GPT misses half of its own bugs. Each side plays its best policy of the list. The table shows the odds of GPT, compared with the lead, at which both sides are equal. Below these odds, the team is better.

| `φ` | Measure | `κ_B = 0` | `κ_B = 0.3` | `κ_B = 0.6` |
|---|---|---|---|---|
| 0.05 | Score | 1.1 | 1.9 | 3.4 |
| 0.05 | Objective | 1.4 | 2.3 | 4.1 |
| 0.15 | Score | 1.3 | 1.9 | 2.9 |
| 0.15 | Objective | 1.6 | 2.3 | 3.5 |
| 0.3 | Score | 1.4 | 1.8 | 2.5 |
| 0.3 | Objective | 1.8 | 2.3 | 2.9 |

- The more bugs only a second view can find, the stronger GPT can be before it is better.
- False alarms make `κ_B` less valuable.
- The team wins on all three of score, money and time in 41% of the points of the map with `φ` = 0.05 or 0.15, and in 25% with `φ` = 0.3. If a tester always repeats its verdict, it wins on all three nowhere: GPT then stops early and is faster.
- The map has a team region. H8 asks if realistic values are in it. Only the real runs can answer this.

## What are the workers worth?

We took 100 random teams with 4 steps and compared the best plan of the team with the best plan of the lead alone. Then we removed one advantage at a time. The gain with all advantages is 6.2 ± 0.8 points.

| What we remove | Gain that is left | Fall of the gain |
|---|---|---|
| Nobody finds the bugs of kind B | 3.9 ± 0.6 | 2.3 ± 0.5 |
| One of the two workers | 4.0 ± 0.6 | 2.2 ± 0.3 |
| Full posts help no more than short ones | 4.4 ± 0.6 | 1.8 ± 0.4 |
| The low price: workers cost as much as GPT | 4.8 ± 0.7 | 1.4 ± 0.1 |
| Prepared files | 5.0 ± 0.7 | 1.2 ± 0.2 |
| The lead finds the bugs of kind B too | 5.1 ± 0.7 | 1.1 ± 0.3 |
| The low price: workers cost as much as the lead | 6.2 ± 0.8 | 0.0 |

**H9 holds.** The gain falls by 1.1 ± 0.3 points more if the lead finds the bugs of kind B too than if the workers cost as much as the lead. But a comparison with the price of GPT goes the other way: with this price, the gain falls by 0.3 ± 0.3 points more. So the workers may cost as much as the lead, but not as much as GPT.

## What if the model is wrong?

The policies are the same in all worlds. They do not know that the world is different.

- **Repeated verdicts:** a tester repeats its first verdict on the same program with some chance.
- **Fixes can keep:** a fix after a false alarm keeps a right program right with chance 0.5.

| World | RL minus the best routine | RL minus the lead alone | RL minus GPT |
|---|---|---|---|
| The model | +0.3 ± 0.3 | +6.7 ± 0.4 | +1.6 ± 0.6 |
| Verdicts repeat, 0.25 | +0.4 ± 0.2 | +6.9 ± 0.4 | +1.6 ± 0.6 |
| Verdicts repeat, 0.5 | +0.4 ± 0.2 | +7.3 ± 0.4 | +1.7 ± 0.6 |
| Verdicts repeat, 0.75 | +0.4 ± 0.2 | +7.5 ± 0.4 | +1.9 ± 0.6 |
| Verdicts repeat, always | +0.3 ± 0.2 | +7.4 ± 0.4 | +1.9 ± 0.6 |
| Fixes can keep | +0.2 ± 0.2 | +5.1 ± 0.4 | +1.3 ± 0.6 |

![Gain of the RL rule over three routines, for each chance of a repeated verdict](../figures/repeated-tests.png)

In each world, the best routine and the best policy of GPT are selected again. The order stays the same in all worlds. The gain of RL over the best routine is small everywhere, and it is not clear if fixes can keep a right program. The pilot must still measure how often a second test finds something new, because it decides if one tester is enough.

![The map in three worlds](../figures/wrong-model.png)

## Reproduce

The script writes the tables `sim_…` in `results/results.sqlite`, the rule in `results/rule.npz` and the figures. All random seeds are fixed. With 20 threads and an RTX 4060, all parts after the training take 20 minutes. Each part can run alone:

```sh
uv run --locked python scripts/simulate.py worlds figures
```
