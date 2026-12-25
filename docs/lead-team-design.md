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

One round is one step that changes what the lead knows about the current program: a new program, or one test step. In a real run, a round is one saved program, one own test of the lead, or one `ask`. Two workers that test at the same time are one round, as in the model. Reading, planning and broken answers are not rounds, but they cost money and time.

The pilot measures the mean minutes and the mean money of one round for each side. Then `rounds left` is the smaller of `minutes left / minutes per round` and 20. So the two sides can have different `T`. Money probably limits GPT: $0.50 pays for about two long answers. Time probably limits the team: $0.50 pays for about 78.

## 5. New assumptions to test

| # | Assumption | Evidence that supports it | If it is false |
|---|---|---|---|
| **H8** | With a hidden score, there are realistic values where the team gets a higher score than GPT. | The map has a team region that contains the values that fit the real runs | We show how far the team is from a win, and what stops it |
| **H9** | Workers help more because they find bugs that the lead misses than because they are cheap. | In simulation, on the same random teams, the gain of the workers falls more when the lead can find the bugs of kind B too than when the workers cost as much as the lead. The 95% interval of the difference is above 0. | We report what drives the gain |
| **H10** | RL advice improves the real team. | The team with advice has a higher average score, and the 95% interval is above 0 | We report the size of the difference and how often DeepSeek followed the advice |
| **H11** | The model predicts the mean score difference *team minus GPT* on problems that it has not seen. | We fit the values on half of the problems. On the other half, the prediction has a smaller error than the simple guess, which is the mean difference of the first half. Then we swap the halves. | We report where the model is wrong |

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
| `t` | 0.1–0.8, and always above `φ` |
| `φ` | 0–0.3 |
| `κ_A`, `κ_B`, `κ_C` | Uniform over all splits |
| `g_R`, and `g_F / g_R` | 1–3, and 0.7–2.5 |
| Weights of the difficulties | Uniform over all splits |
| `T` | 3–20 rounds |

Money costs come from the [price table](roadmap.md#models) and the tokens. To read a report, the lead pays for 1K input tokens in format R, and 1K to 6K in format F.

### Policies

| Policy | Knows the values? | Role |
|---|---|---|
| **Best plan** | Yes | Upper limit. It solves the [value equation](method.md#belief) backwards over all reachable beliefs. |
| **RL rule (PPO)** | No. It sees only what happened in this run. | The rule that we use in the real test |
| **Fixed routines**: write and submit; write, lead tests, repeat; write, both workers test one, two or three times, or as long as the limits allow, repeat | No | Simple baselines |
| **Lead alone, best plan** | Yes | Shows the value of the workers |
| **GPT alone, best plan** | Yes | The opponent |

The [best plan](../src/cheap_teams/lead.py) gets slower with each round, because the number of histories grows. Use it to at most 6 rounds. For longer runs, compare PPO with the fixed routines only.

### PPO

- **One episode** is one run with a randomly drawn team. The rule does not see the values of the team.
- **Input:** money left, rounds left, number of programs written, and for the current program: reports with and without a bug from each tester, the last report and its format. Also prices, and the number of reported bugs in earlier programs.
- **Choices:** write (lead, Gemma, Qwen), test (the lead alone, or one or two workers with R or F), submit. Choices that the money or time left cannot pay are masked.
- **Reward:** the final reward of the [method](method.md#costs-limits-and-reward), minus 0.01 times the share of money used. So the full budget costs one point.
- **Code:** NumPy only, as before.
- **Check:** for at most 6 rounds, report the points lost to the best plan. Freeze the trained rule before the main test. Store its weights and its random seed.

### Outputs

1. **Win/lose map:** team against GPT over `κ_B`, `φ`, the odds of GPT, and `T` up to 6.
2. **Value of the workers:** best plan of the team minus best plan of the lead alone, over `κ_B` and `T`. This is the comparison that we do not buy.
3. **Policy table:** points lost to the best plan, with 95% intervals over random teams.
4. **Wrong-model test:** repeat the comparison when a tester repeats its first verdict with chance 0 to 1, when a new program after a false alarm can keep a right program right, when a false alarm gives no repair factor, when the partial score depends on the bug kind, and when there are bugs that only the lead can find.
5. **Win on all three measures:** score, money and rounds of both sides, and how often each side wins by the [rule of the project](research-question.md).

## 7. Real test

### Sides

| Side | What it does |
|---|---|
| **GPT alone** | GPT-6.1 Sol solves the problem with its own tests |
| **Team** | DeepSeek leads, Gemma and Qwen are workers |
| **Team with advice** | The same, and DeepSeek gets one line of advice from the RL rule at the start, after each `save` and after each `ask` |

Two comparisons answer our questions. *Team minus GPT* shows if the team wins. *Team with advice minus team* shows if RL helps.

### Problems

Take the problems of [LiveOIBench](https://liveoibench.github.io/) that meet all these conditions: difficulty of at least 24, from 2024 or 2025, batch type, no grader file, no special checker, and 3 to 8 scored subtasks. There are 33. For 24 of them, the tests accept only right programs and a reference solution gets full points here. The reasons for the other 9 are in [select_problems.py](../scripts/select_problems.py), and the 24 are in [problems.csv](../data/problems.csv).

- **Main test:** 20 problems. Take 2025 first, then 2024, each from high to low difficulty. Break ties by problem name.
- **Pilot:** 4 problems at places 3, 9, 15 and 21 of this order, so that they are as hard as the main problems. The main test takes the first 20 of the rest.
- **Before use:** a correct reference solution must get full points on this Mac. If this fails, if there is no such solution, or if the statement accepts several right answers, take the next problem. There are no problems left after these 24.

The models can know these problems, because they are older than the models. This is true for all sides, but not equally. The report says so.

### Rules of one run

- The agent gets the problem statement, with its examples and limits. It does not get the subtask results, the official tests, the source or the name of the contest.
- A run ends when the agent submits, or at $0.50, or after 60 minutes. If the agent stops without `submit`, the runner tells it up to three times to go on. The last saved program counts. If there is none, the score is 0.
- All agents can run C++17 and Python in a sandbox on the Mac: no network, reads and writes only in the own folder of the agent, at most 30 seconds and the memory of the problem for each command. Output is cut to 4,000 characters.
- The final program is in C++17.
- Before each call, the runner lowers the token limit of the answer so that the call cannot pass $0.50. The normal limit is 64,000 tokens, with thinking. If an answer is cut off, the model gets a message to think less and to save a simple program first. An agent stops when the money left pays for less than 1,000 tokens.
- The 60 minutes include model calls and code runs. A call that did not reach the provider costs nothing, and pi tries it again. If an answer is lost on the way, we cannot know its price. Then the call counts at its highest price, the run fails, and it is repeated, up to two times. The cost of the failed run counts in the $100, but not in the $0.50 of the new run. A failed run gets no score.

### How agents act

Each agent is one process of [pi](https://github.com/earendil-works/pi), a coding agent with an open source. pi sends the calls, keeps the messages and runs the tools `read`, `write` and `edit`. The [runner](../src/cheap_teams/team.py) owns all rules of the test: limits, team tools, advice and log. pi asks the runner before each call. No side gets the skills, files or settings that pi finds on the Mac.

| Tool | Who | Effect |
|---|---|---|
| `bash` | All | Runs a command in the sandbox, and returns the output |
| `save` | GPT, DeepSeek | Makes a program the current program, if it compiles |
| `submit` | GPT, DeepSeek | Ends the run |
| `ask` | DeepSeek | Gives one task each to one or two workers: the kind of the task (`test`, `write` or `other`), the task text, the files, and if a found bug must be explained. Both work at the same time, and DeepSeek waits. |
| `report` | Workers | Ends the task, and sends text and files to DeepSeek |

- A worker has at most 20 calls per task, with at most 16,000 tokens each. In its last two calls, it can only use `report`, without thinking. If it still sends no report, DeepSeek gets its last text. It sees only the problem and what DeepSeek sends.
- GPT and DeepSeek get the same instructions. Only the part about workers is different.
- A test ends with a verdict: `bug` or `no_bug`. A worker gives it in `report`. GPT and DeepSeek give it for their own tests in a field of `save` and `ask`. In `save`, this field is about the new program, and a second field tells if they found a bug in the old one. For the model, a report is F if the lead asked for an explanation. If one model tests the same program again, each verdict is one test.
- A program of a worker becomes a write only when DeepSeek saves it. The log stores who wrote it.
- **Advice.** The runner maps the log of the run to the input of the RL rule: a `save` is a write, and a verdict is a report. The advice names one action, for example: "Advisor: ask Gemma and Qwen to test the current program. If they find a bug, ask for an explanation." The instructions say that the advisor learned in a simulator, and that DeepSeek decides.

### Thinking levels

All models use `high`. If the money limit cuts off more than a quarter of GPT's answers in the pilot, GPT uses `medium`.

### Money

Count tokens from the usage that the API reports, at the prices in the [roadmap](roadmap.md#models). Cached input counts at the cached price. A team run pays for all three models.

The three sides with 5 repeats are 300 runs, which could cost $150. So run complete blocks. One block is one run of each side on all 20 problems, and costs at most $30.

1. **Pilot:** 4 problems. Each gets 1 GPT run, 2 runs of the team and 1 of the team with advice. At most $8.
2. **Blocks:** start a block only if the money left is at least 1.25 times the cost of the most expensive block so far. Before the first block, use $30. Stop after 5 blocks. If every run uses its full $0.50, only 2 blocks fit after the pilot.
3. At $100 the runner stops all calls. An incomplete block does not count in the main comparison.

### Time on the Mac

- **Runs:** 12 at the same time. One block takes at most 5 hours, and 5 blocks at most 25 hours. The Mac mostly waits for the API. Blocks can run on different days.
- **Final scores:** 300 programs, at most about 4 hours, one after another.
- **Saved programs that were not submitted:** score them after the final scores, with a limit of 12 hours. The sides take turns, so each side has about the same number of scored runs if time runs out.
- A run is stored before it starts, with its highest cost of $0.50. So a crash or a second process cannot pass the $100. After a stop, only the unfinished runs start again. The next block starts only when all 60 runs of the last block are finished.

### Scorer

Use the [LiveOIBench evaluator](https://github.com/LiveOIBench/LiveOIBench-Evaluation) (Apache-2.0) with changes for macOS: no static linking, a `bits/stdc++.h` file, and no `RLIMIT_AS`. The sandbox gives agents and scorer the same compiler, with a large stack and fast `std::cin`, because `std::cin` on macOS is about 7 times slower. A busy Mac can make a right program too slow. So if a program gets less than 100 points, score it again and keep the better score. Without `RLIMIT_AS`, stop a program that uses more than the memory limit. Run all programs without network. The official comparison accepts a small relative error (`1e-6`) if the answer is one number, also for whole numbers. We keep it, so full points do not always mean a right program.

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
- **Win:** the [rule of the project](research-question.md) stays the same. The team wins if its score is at least as good, it uses no more money and no more time, and it is strictly better on one of them. GPT wins by the reverse rule. In all other cases nobody wins, and we give the three differences.
- **Also report:** how often a program gets full points, the resource that ends each run, how often an answer is cut off, and the thinking level of GPT.
- **Fit:** the scores of all saved programs show which programs were right. First count what we can see: right programs for each writer, reported bugs for right and for wrong programs, repeated tests of the same program, and repairs for each format. Then estimate `a`, `t`, `φ`, `g` and the `κ` values with a likelihood over the hidden bug kinds.
- **Can we find the values?** One test of each program cannot separate `t` from the `κ` values. For example, `φ = 0.1` with 30% reported bugs on wrong programs fits `t = 0.5` with half of the bugs visible, and `t = 0.9` with a quarter visible. So first run the fit on simulated logs with known values. If the fit does not find a value again, use its full range in the win map.
- **H11:** fit on 10 problems, predict the mean difference of the other 10, then swap. The prediction uses the order of actions that the real leads used, not the best plan. Fix the halves and the method before the main test.
- **Advice:** report how often DeepSeek followed the advice. In the side without advice, compute what the rule would have said, and compare how often the lead took that action.
- **Data:** store runs, calls, actions and scores in `results/results.sqlite`. At the start, after each save and after each `ask`, store the state that the RL rule sees, for all sides. Git gets no keys and no copy of the problem statements.

### What the test cannot show

- **Small differences.** The typical error of a difference is about 7 points with 5 repeats and 8 with 3. So a difference is clear from about 14 to 17 points, and to find it with a chance of 80% it must be about 20 to 22 points. In simulation, RL gains about 2 points. So the real test gives the size of the RL effect with a wide interval, and it cannot show a small one.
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
| 6. Main test | 2 to 5 blocks, scores | Jan 4 |
| 7. Fit and analysis | H8 to H11 answered | Jan 6 |
| 8. Report and slides | Final submission | Jan 10, 22:59 |

Steps 2 and 3 can run in parallel. If step 4 is late, start blocks only when the rule is ready, and run fewer blocks.

**Reviews.** Codex reviews the theory and the code once, after steps 1 to 4.

### Left to the builder

The network size, the optimizer for the fit, and the plots.
