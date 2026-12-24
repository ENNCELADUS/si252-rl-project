# Design: a team with a lead, and no visible score

Approved on 2026-12-24. The [roadmap](roadmap.md) shows what is done.

## 1. Purpose

Real coding agents work with a lead. The lead plans, gives tasks to workers, tests the program, and decides when to submit. Nobody sees the final score. This design covers math, theory, simulation with RL, and a test on real models.

**Research question.** Can a cheap lead with cheap workers beat one strong model when nobody sees the score? When does the help of the workers pay? Does a rule learned by RL improve the teamwork?

### Goals

1. A small math model of a lead that writes, asks for tests, and submits.
2. Conditions for a win, with proofs.
3. A win/lose map, and a comparison of the best plan, RL and fixed routines, in simulation.
4. A real test: GPT alone, the team, and the team with RL advice, on the same problems.
5. A check of the model against the real runs.

### Not in scope

- Training or fine-tuning the language models. RL learns only the decision rule of the lead.
- Workers that talk to each other.
- A paid run of DeepSeek alone. The simulation makes this comparison.
- Our own problems or our own scorer.

### What would make this part fail

- An agent sees the official score, the official tests or the subtask results during a run.
- GPT has fewer tools, less money or less time than the team.
- The report says that teamwork caused a win, but only the simulation compares the team with its lead alone.
- The RL rule is changed after the main test starts.

## 2. Decisions

| Topic | Decision | From |
|---|---|---|
| Strong side | GPT-6.1 Sol works alone | User |
| Team | DeepSeek V4.1 Flash 1017 leads. Gemma 4 26B A4B and Qwen3.7 Flash are workers. | User |
| Meaning of "small" | Lower price than GPT-6.1 Sol. The report also gives the size of each model, if it is public. | Proposal |
| Who decides | DeepSeek decides everything for the team. GPT decides everything for itself. | User |
| Role of RL | A trained rule gives DeepSeek one line of advice when the state of the program changes. DeepSeek can ignore it. | Proposal that joins two user decisions: DeepSeek decides, and RL is part of the real test |
| Score | Hidden from every model, as in an exam | User |
| Report format | DeepSeek tells each worker what to do and what to send back | User |
| Problems | Hard problems of LiveOIBench, with its official tests | User |
| Limits of one run | $0.50 and 60 minutes, equal for all sides | User |
| Total API cost | At most $100, with the pilot | [Roadmap](roadmap.md#small-test-on-real-models) |

### Approaches that we considered

**How to divide the work**

| Approach | For | Against |
|---|---|---|
| Fixed roles: design, code, test | Easy to repeat | One weak agent blocks the team |
| One subtask for each agent | Easy to score | Subtasks are often easier versions of the same problem, so work is repeated |
| **A lead divides the work (selected)** | Closest to real coding agents | A cheap lead can plan badly |

**Where RL acts in the real test**

| Approach | For | Against |
|---|---|---|
| Only in simulation | Cheapest | Does not show if RL helps real teamwork |
| The RL rule decides | Clearest test of the rule | DeepSeek does not decide |
| **The RL rule advises (selected)** | DeepSeek decides, and the effect of RL is measured | DeepSeek can ignore the advice, so we also measure how often it follows it |

## 3. Math model

The [method](method.md) defines the model, the values and the results L1 to L5. The [proofs](proofs.md) show why they are true.

## 4. What one round is

One round is one step that changes what the lead knows about the current program: a new program, or one test step. In a real run, the runner counts a round when an agent saves a program, or when a test verdict arrives. Reading, planning and broken answers are not rounds, but they cost money and time.

The pilot measures the mean minutes and the mean money of one round for each side. Then `rounds left` is the smaller of `minutes left / minutes per round` and 20. So the two sides can have different `T`. Money probably limits GPT: $0.50 pays for about two long answers. Time probably limits the team: $0.50 pays for about 78.

## 5. New assumptions to test

| # | Assumption | Evidence that supports it | If it is false |
|---|---|---|---|
| **H8** | With a hidden score, there are realistic values where the team beats GPT. | The map has a team region that contains the values fitted on the real runs | We show how far the team is from a win, and what stops it |
| **H9** | Workers help mostly because they find bugs that the lead misses, not because they are cheap. | In simulation, the gain of the workers falls most when `κ_B` goes to 0 | We report what drives the gain |
| **H10** | RL advice improves the real team. | The team with advice has a higher average score, and the 95% interval is above 0 | We report the size of the difference and how often DeepSeek followed the advice |
| **H11** | The model predicts who wins on problems that it has not seen. | We fit the values on half of the problems. On the other half, the predicted sign of *team minus GPT* is right, and the observed difference is inside the 95% prediction interval. Then we swap the halves. | We report where the model is wrong |

## 6. Simulation and RL

### Values

Before the pilot, draw random teams from wide ranges. After the pilot, move the centers to the pilot estimates, but keep the ranges wide, because the pilot is small.

| Value | First range |
|---|---|
| `a` of the lead: easy, medium, hard | 0.5–0.95, 0.1–0.6, 0–0.2 |
| Odds of a worker's `a`, compared with the lead | 0.05–0.7 |
| Odds of GPT's `a`, compared with the lead | 0.7–5 |
| GPT's own `t`, `φ`, `g_R`, and its `κ_C` | As for the lead, and 0–1 |
| `s_z`: easy, medium, hard | 0.2–0.7, 0.1–0.5, 0–0.3 |
| Tokens of one action | 5K input, and 3K–20K output |
| `t` | 0.1–0.8 |
| `φ` | 0–0.3 |
| `κ_A`, `κ_B`, `κ_C` | Uniform over all splits |
| `g_R`, and `g_F / g_R` | 1–3, and 0.7–2.5 |
| Weights of the difficulties | Uniform over all splits |
| `T` | 3–20 rounds |

Money costs come from the [price table](roadmap.md#models) and the tokens. To read a report, the lead pays for 1K input tokens in format R, and 1K to 6K in format F.

### Policies

| Policy | Knows the values? | Role |
|---|---|---|
| **Best plan** | Yes | Upper limit. It solves the [value equation](method.md#belief) backwards over reachable beliefs, rounded to 3 decimals. |
| **RL rule (PPO)** | No. It sees only what happened in this run. | The rule that we use in the real test |
| **Fixed routines**: write and submit; write, lead tests, repeat; write, both workers test, repeat | No | Simple baselines |
| **Lead alone, best plan** | Yes | Shows the value of the workers |
| **GPT alone, best plan** | Yes | The opponent |

The [best plan](../src/cheap_teams/lead.py) is slow for many rounds. Six rounds take about a second, and each extra round about 10 times more. Use it to at most 6 rounds in the maps, and check that less rounding gives the same value. For longer runs, compare PPO with the fixed routines only.

### PPO

- **One episode** is one run with a randomly drawn team. The rule does not see the values of the team.
- **Input:** money left, rounds left, number of programs written, and for the current program: reports with and without a bug from each tester, the last report and its format. Also prices, and the number of reported bugs in earlier programs.
- **Choices:** write (lead, Gemma, Qwen), test (the lead alone, or one or two workers with R or F), submit. Choices that the money or time left cannot pay are masked.
- **Reward:** the final reward of the [method](method.md#costs-limits-and-reward), minus 0.01 times the share of money used, to break ties.
- **Code:** NumPy only, as before.
- **Check:** for at most 6 rounds, report the points lost to the best plan. Freeze the trained rule before the main test. Store its weights and its random seed.

### Outputs

1. **Win/lose map:** team against GPT over `κ_B`, `φ`, the odds of GPT, and `T` up to 6.
2. **Value of the workers:** best plan of the team minus best plan of the lead alone, over `κ_B` and `T`. This is the comparison that we do not buy.
3. **Policy table:** points lost to the best plan, with 95% intervals over random teams.
4. **Wrong-model test:** repeat outputs 1 and 3 when tests by one model repeat their mistakes, and when a repair depends on the old program.

## 7. Real test

### Sides

| Side | What it does |
|---|---|
| **GPT alone** | GPT-6.1 Sol solves the problem with its own tests |
| **Team** | DeepSeek leads, Gemma and Qwen are workers |
| **Team with advice** | The same, and DeepSeek gets one line of advice from the RL rule at the start, after each `save` and after each `ask` |

Two comparisons answer our questions. *Team minus GPT* shows if the team wins. *Team with advice minus team* shows if RL helps.

### Problems

Take the problems of [LiveOIBench](https://liveoibench.github.io/) that meet all these conditions: difficulty of at least 24, from 2024 or 2025, batch type, no grader file, no special checker, and 3 to 8 scored subtasks. There are 33.

- **Main test:** 20 problems. Take 2025 first, then 2024, each from high to low difficulty. Break ties by problem name.
- **Pilot:** 4 problems at places 3, 9, 15 and 21 of this order, so that they are as hard as the main problems. The main test takes the first 20 of the rest.
- **Before use:** a correct reference solution from the organisers must get full points on this Mac. If this fails, or if no such solution is available, take the next problem.

The models can know these problems, because they are older than the models. This is true for all sides, but not equally. The report says so.

### Rules of one run

- The agent gets the problem statement, with its examples and limits. It does not get the subtask results, the official tests, the source or the name of the contest.
- A run ends when the agent submits, or at $0.50, or after 60 minutes. If the agent stops without `submit`, the runner tells it up to three times to go on. The last saved program counts. If there is none, the score is 0.
- All agents can run C++17 and Python in a sandbox on the Mac: no network, writes only in a temporary folder, at most 30 seconds and the memory of the problem for each command. Output is cut to 4,000 characters.
- The final program is in C++17.
- Before each call, the runner lowers the token limit of the answer so that the call cannot pass $0.50. The normal limit is 32,000 tokens, with thinking. An agent stops when the money left pays for less than 1,000 tokens.
- The 60 minutes include model calls and code runs. A run that fails because of a network or provider error is repeated. The cost of the failed run counts in the $100, but not in the $0.50 of the new run. A failed call reports no usage, so it counts at the highest price that it could have.

### How agents act

Each agent is one process of [pi](https://github.com/earendil-works/pi), a coding agent with an open source. pi sends the calls, keeps the messages and runs the tools `read`, `write` and `edit`. The [runner](../src/cheap_teams/team.py) owns all rules of the test: limits, team tools, advice and log. pi asks the runner before each call. No side gets the skills, files or settings that pi finds on the Mac.

| Tool | Who | Effect |
|---|---|---|
| `bash` | All | Runs a command in the sandbox, and returns the output |
| `save` | GPT, DeepSeek | Makes a program the current program, if it compiles |
| `submit` | GPT, DeepSeek | Ends the run |
| `ask` | DeepSeek | Gives one task each to one or two workers: the kind of the task (`test`, `write` or `other`), the task text, the files, and if a found bug must be explained. Both work at the same time, and DeepSeek waits. |
| `report` | Workers | Ends the task, and sends text and files to DeepSeek |

- A worker has at most 20 calls per task, with at most 16,000 tokens each. In its last two calls, it can only use `report`. It sees only the problem and what DeepSeek sends.
- GPT and DeepSeek get the same instructions. Only the part about workers is different.
- A test ends with a verdict: `bug` or `no_bug`. A worker gives it in `report`. GPT and DeepSeek give it for their own tests in a field of `save`, `ask` and `submit`. In `save`, this field is about the new program, and a second field tells if they found a bug in the old one. For the model, a report is F if the lead asked for an explanation. If one model tests the same program again, each verdict is one test.
- A program of a worker becomes a write only when DeepSeek saves it. The log stores who wrote it.
- **Advice.** The runner maps the log of the run to the input of the RL rule: a `save` is a write, and a verdict is a report. The advice names one action, for example: "Advisor: ask Gemma and Qwen to test the current program. If they find a bug, ask for an explanation." The instructions say that the advisor learned in a simulator, and that DeepSeek decides.

### Thinking levels

All models use `high`. If the money limit cuts off more than a quarter of GPT's answers in the pilot, GPT uses `medium`.

### Money

Count tokens from the usage that the API reports, at the prices in the [roadmap](roadmap.md#models). Cached input counts at the cached price. A team run pays for all three models.

The three sides with 5 repeats are 300 runs, which could cost $150. So run complete blocks. One block is one run of each side on all 20 problems, and costs at most $30.

1. **Pilot:** 4 problems. Each gets 1 GPT run, 2 runs of the team and 1 of the team with advice. At most $8.
2. **Blocks:** start a block only if the money left is at least 1.25 times the cost of the most expensive block so far. Before the first block, use $30. Stop after 5 blocks. If every run uses its full $0.50, only 3 blocks fit.
3. At $100 the runner stops all calls. An incomplete block does not count in the main comparison.

### Time on the Mac

- **Runs:** 12 at the same time. One block takes at most 5 hours, and 5 blocks at most 25 hours. The Mac mostly waits for the API. Blocks can run on different days.
- **Final scores:** 300 programs, at most about 4 hours with 4 at the same time.
- **Saved programs that were not submitted:** score them after the final scores, with a limit of 12 hours. If time runs out, score an equal number of runs from each side.
- A finished run is stored at once. After a stop, only the unfinished runs start again.

### Scorer

Use the [LiveOIBench evaluator](https://github.com/LiveOIBench/LiveOIBench-Evaluation) (Apache-2.0) with three changes for macOS: no static linking, a `bits/stdc++.h` file, and no `RLIMIT_AS`. The changed evaluator gave the right scores for five official solutions and five bad programs of a COCI contest. Without `RLIMIT_AS`, stop a program that uses more than the memory limit. Run all programs without network.

Download the test files of 2024 and 2025 once (23 GB) to a folder that Git ignores.

### Pilot decisions

The pilot can change only these points, before the main test:

- **GPT is too good:** if it gets full points on all 4 problems, stop and ask the user. These are already the hardest problems of the two years.
- **The time limit:** change the 60 minutes, equally for all sides, only if more than a quarter of the runs reach it.
- **The thinking level of GPT**, as above.
- **The ranges** of the simulation, and then the final training of the RL rule.

### Analysis

- **Score:** official points divided by the maximum, from 0 to 100. Average over repeats, then over problems.
- **Main numbers:** the two differences above, with 95% intervals from a paired bootstrap over problems. Also money and minutes per run.
- **Win:** the [rule of the project](research-question.md) stays the same. The team wins if its score is at least as good, it uses no more money and no more time, and it is strictly better on one of them.
- **Fit:** the scores of all saved programs show which programs were right. From this, estimate `a`, `t`, `φ`, `g` and the `κ` values with a likelihood over the hidden bug kinds. Give intervals.
- **H11:** fit on 10 problems, predict the other 10, then swap. Compare with "GPT always wins" and "the team always wins".
- **Advice:** report how often DeepSeek followed the advice. In the side without advice, compute what the rule would have said, and compare.
- **Data:** store runs, calls, actions and scores in `results/results.sqlite`. Store no keys and no copy of the problem statements.

### What the test cannot show

- **Small differences.** The typical error of a difference is about 7 points with 5 repeats and 8 with 3. So a difference is clear from about 14 to 17 points. An effect of RL can easily be smaller than this.
- **The cause of a win.** The test has no run of DeepSeek alone. DeepSeek V4.1 Flash is strong for its price, so a win can come from the lead and not from the teamwork.
- **Other teams.** The result is for this lead, these workers and these problems.

## 8. Work and order

| Step | Deliverable | Finish by |
|---|---|---|
| 1. Model and theory | L1 to L5 in the method and the proofs, with numerical checks | Dec 27 |
| 2. Simulator and best plan | Tested code, outputs 1 and 2 | Dec 28 |
| 3. Agents, sandbox and scorer | Runner with pi and mocked tests, a small test of the three OpenRouter models, 24 checked problems | Dec 30 |
| 4. PPO | Trained rule, outputs 3 and 4 | Dec 31 |
| 5. Pilot | Real cost, time and first values. Final training. **It uses GPT and up to $8: ask the user before the start.** | Jan 1 |
| 6. Main test | 3 to 5 blocks, scores | Jan 4 |
| 7. Fit and analysis | H8 to H11 answered | Jan 6 |
| 8. Report and slides | Final submission | Jan 10, 22:59 |

Steps 2 and 3 can run in parallel. If step 4 is late, start blocks only when the rule is ready, and run fewer blocks.

**Reviews.** Codex reviews the theory and the code once, after steps 1 to 4.

### Left to the builder

The network size, the optimizer for the fit, and the plots.
