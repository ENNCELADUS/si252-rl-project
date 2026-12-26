# Design: an RL rule that directs three cheap models, and no visible score

Approved on 2026-12-25. The design of the first team is in Git at `bfec43b`. The [roadmap](roadmap.md) shows what is done.

## 1. Purpose

The [course project](project-brief.md) asks when a network of small models, with limited budgets and costly communication, can beat one large model. The [research question](research-question.md) gives our version, and what counts as a win.

In the first design, DeepSeek decided everything, and RL gave one line of advice. In 12 finished team runs:

- DeepSeek wrote all 13 saved programs, and in 3 runs it never called a worker.
- The workers sent 19 reports. 7 had no verdict, and the 4 reported bugs were all about programs with 100 points.
- DeepSeek had no call limit. In one run it made 61 calls before its first save. Its largest prompt had 169K tokens.

So three things change:

1. **An RL rule directs the team.** In each step it selects who works, on which job, who reads which messages, and when to submit. No model can overrule it.
2. **The models do all tests themselves**, as contestants do. The runner never compiles, runs or compares a program.
3. **Each job of the team has a call limit**, and each run has the same total limit on every side.

### What would make this part fail

- One side has a tool, a test result or a budget that another side does not have.
- An agent sees the official score, the official tests or the subtask results during a run.
- The simulator allows an action that the runner cannot do, or the reverse.
- The RL rule or the fixed routine is changed after the main test starts.

### Not in scope

- Training or fine-tuning the language models. RL learns only the decision rule.
- Free group chat. Models talk only through the messages that the controller gives to them.
- Workers that write full solutions. In the simulation of the first model, this helped 13 of 200 teams, by at most 0.6 points.
- Our own problems or our own scorer.

## 2. Decisions

| Topic | Decision | From |
|---|---|---|
| Strong side | GPT-6.1 Sol works alone | User |
| Team | DeepSeek V4.1 Flash 1017 writes the main program. Gemma 4 26B A4B and Qwen3.7 Flash are workers. | User |
| Who directs the team | The RL rule. We compare it with a fixed routine and with DeepSeek as the director. | User |
| Tests | Only by the models, with `bash`. No test harness in the runner. | User |
| Call limits | For each job and each model, DeepSeek included | User |
| Preparation | Qwen writes a slow and simple program, Gemma writes input generators, both only from the statement | User. The controller decides if and when. |
| Score | Hidden from every model, as in an exam | User |
| Problems | Hard problems of LiveOIBench, with its official tests | User |
| Limits of one run | $0.50 and 60 minutes, equal for all sides | User |
| Calls of one run | At most 80, equal for all sides | User |
| Total API cost | At most $100, with all earlier runs | [Roadmap](roadmap.md#small-test-on-real-models) |

**Who directs the team**

| Approach | For | Against |
|---|---|---|
| RL gives advice (first design) | DeepSeek decides | RL has almost no effect that we can measure |
| DeepSeek directs | Closest to a human team leader | It often left the workers out. It pays to read everything. |
| **The RL rule directs (selected)** | The effect of RL is direct, and it needs no API call to decide | It sees only results and budgets, not the text of the messages |

## 3. One run of the team

```
repeat:
  controller   sees budgets, files that exist, and verdicts
               selects one job for each model, or submits
  models       do their jobs alone and at the same time
  each model   ends its job with one post
```

### Jobs

| Job | Who | What the model gets | Result |
|---|---|---|---|
| **write** | DeepSeek | The statement | A new main program |
| **fix** | DeepSeek | The current program, the prepared files, and the posts of the workers about it: **short** or **full** | A new main program |
| **prepare** | Qwen: `slow.cpp`. Gemma: `small.py` and `large.py`. | Only the statement | Files for later tests |
| **test** | All | The current program and the prepared files | A verdict |
| **test and read** | Workers | The same, and the full posts about the current program | A verdict |
| **rest** | All | Nothing | No cost |

The controller decides all of this in every step, also in the first one. There is no fixed pipeline. For example, it can let all three start at the same time, let DeepSeek start alone, or call only Qwen for one more test.

**Rules of the runner.** A test or a fix needs a main program. A fix needs a reported bug, and a fix with full posts needs a bug that a worker reported. Nobody tests while DeepSeek writes or fixes, because the program is about to change. Each worker prepares at most once with success, and success needs all its files. If DeepSeek is sure that a bug report is wrong, it saves the same program again. This also ends the fix. During a test, a worker can correct its own prepared files, for example a wrong `slow.cpp` or a generator that prints invalid inputs. The new version replaces the old one from the next step on. Submit is always allowed. These rules leave 44 possible combinations of jobs, with submit. Most of them are not allowed at any one time.

### Posts

A post has these fields:

- `verdict`: `bug`, `no_bug` or `none`. `bug` needs an input, the expected output and the output of the program, each cut at 2,000 characters. The runner checks only that the fields are not empty.
- `summary`: at most 300 characters.
- `text`: at most 6,000 characters.

**Short** is the verdict and the summary, and for a bug also the input, the expected and the actual output. **Full** also has the text. DeepSeek does not get its own posts again, because it has them in its history. A model sees a post only if the controller gives it. So a tester that does not read is independent of the idea of DeepSeek.

### Memory

DeepSeek keeps its history during the run, as a model alone does. A worker starts each job with an empty history, and gets only what the table says. This keeps its tests independent, and its prompts short. Qwen costs about three times more above 32K tokens. Its largest prompt was 28K so far, in jobs of up to 20 calls.

### End

The last program that DeepSeek saved is the main program. It counts when the controller submits, or when a limit is reached. If there is none, `slow.cpp` counts, because it can earn partial points.

### The three controllers

All three select from the same combinations of jobs.

| Controller | How it decides | What it sees |
|---|---|---|
| **RL rule** | The trained network takes its best action | Budgets, files, verdicts. No API call. |
| **Fixed routine** | Step 1: DeepSeek writes, Qwen and Gemma prepare. Then both workers test. After a reported bug, DeepSeek fixes with full posts, and both test again. After two test steps without a reported bug, submit. | The same |
| **DeepSeek** | One call for each decision, with a list of the allowed jobs. After two invalid answers, the fixed routine decides this step. | The same, and all posts in full. It pays for this reading. |

The [simulation](results.md#controllers) compared 27 routines, with other testers, short or full posts, and one to three test steps. It also gives the reason for this choice.

## 4. Call limits

One API call is one answer of a model. A model usually needs one call for each command that it runs.

| Job | Calls | Last calls that can only save and post |
|---|---|---|
| write | 20 | 2 |
| prepare | 10 | 2 |
| fix, test, test and read | 8 | 1 |
| decision of DeepSeek as the director | 1, and 1 retry | – |

- **One run has at most 80 calls**, on every side. A combination of jobs is allowed only if its limits fit in the calls that are left. Calls that a job does not use come back.
- **Last calls of a worker.** Qwen uses `bash` even if only `save` and `post` are offered. So a worker must use one named tool: `save` if one written file is not saved, else `post`. Gemma can choose while its two files are not saved. A tester is told to use `none` if it is not sure, because a false report can damage a right program.
- **The tested program.** A tester cannot change `team/main.cpp`. If it replaces the file, its verdict is refused, and it gets the right file again.
- **Models alone** have no jobs and no limits inside the run. They save and submit when they want. Only the last 2 of the 80 calls are kept for `save` and `post`.
- **Tokens.** One answer has at most 64,000 tokens for GPT and DeepSeek, and 32,000 for the workers, with thinking. Before each call, the runner lowers this limit so that the call cannot pass $0.50. For this, it knows the tokens of the last call, and it counts one token for each new byte.
- If an answer is cut off, it counts as a call, and the model gets a message to think less. The next answer of a worker is then without thinking. In the first live run, with a limit of 16,000, Qwen was cut off in 6 answers, and this took 16 of its 24 minutes.

| Example | Calls at most |
|---|---|
| DeepSeek writes, both prepare | 40 |
| Then both test, no bug: submit | 56 |
| One bug: fix, and both test again | 80 |
| Any run | 80 |

The runs of the first design used 42 calls on average, and at most 64. In the four runs where we can count them, DeepSeek needed 10, 13, 18 and 61 calls before its first save. So 20 calls are enough for many problems, but not for all. The pilot shows how often a write job ends without a program.

## 5. Math model

The [method](method.md) defines the model and the results L1 to L6. It extends the first model, so the proofs of L1 to L4 stay. This table joins the model, the simulator and the runner. The runner logs each row in this form.

| Model | Runner |
|---|---|
| One step, with one job for each model | One round of parallel pi processes |
| `write`, `fix` with reading level R or F | write, fix with short or full posts |
| Prepared files `S` and `G` | `slow.cpp` of Qwen, and the generators of Gemma, are saved |
| Verdict bug, no bug, or no verdict | Field `verdict` of the post |
| No new program with chance `n_z` | The job ends without a saved file |
| Reading cost `h` | Tokens of the given posts, in all calls of the job |
| Limits on money, minutes and calls | The same three limits |
| Submit | The controller ends the run |

A test is always a paid action of a model, and its verdict can be wrong or missing. There is no free signal.

## 6. Assumptions to test

| # | Assumption | Evidence that supports it | If it is false |
|---|---|---|---|
| **H8** | There are realistic values where the team gets a higher score than GPT. | The map has a team region that contains the values that fit the real runs | We show how far the team is from a win, and what stops it |
| **H9** | Workers help more because they find bugs that the lead misses than because they are cheap. | In simulation, on the same random teams with 4 steps and the best plan, the gain of the workers falls more when the lead can find the bugs of kind B too than when the workers cost as much as the lead. The 95% interval of the difference is above 0. | We report what drives the gain |
| **H10** | A team that the RL rule directs is better than the same team with another controller. | *Simulation:* the RL rule has a higher objective than the best fixed routine, and the 95% interval is above 0. Some teams select the best routine, and other teams give the interval. *Real test:* the same for RL minus the fixed routine, and RL minus DeepSeek as the director. | We report the differences, and in which states the choices differ |
| **H11** | The model predicts the mean score difference *team minus GPT* on problems that it has not seen. | The two-halves test in [Analysis](#analysis) | We report where the model is wrong |
| **H12** | The team with the RL rule gets a higher score than DeepSeek alone. | The average difference in the real test is positive, and the 95% interval is above 0 | We report which jobs had no effect |

## 7. Simulation and RL

### Values

Draw random teams from wide ranges. After the pilot, move the centers to the pilot estimates, but keep the ranges wide, because the pilot is small. The [simulator](../src/cheap_teams/arena.py) has all ranges. These are new, compared with the first design:

| Value | First range | Reason |
|---|---|---|
| `φ` | 0–0.4 | In the first runs, 4 of 11 verdicts on programs with 100 points were false |
| `ν`, no verdict | 0–0.5 | 7 of 19 reports had none |
| `n_z`, no program: easy, medium, hard | 0–0.05, 0–0.2, 0.1–0.5 | Two hard runs had a very late program or none |
| Chance that a prepare job fails | 0–0.4 | Not known |
| `m_S`, `m_G`: gain of a test from prepared files (odds) | 1–4 each | Not known |
| `m_F`: gain of a test from reading (odds) | 0.7–2.5 | As for `g_F / g_R` |
| `ρ`: a reader copies the view of DeepSeek | 0–0.6 | Not known |
| `σ_z`: score of the slow program | Same as `s_z` | Partial points for small inputs |
| Calls used by a job | 50–100% of its limit | Call logs |
| Minutes: write, prepare, fix, test | 2–15, 1–6, 1–6, 1–6 | Call logs |
| Money for one call | 0.5–2 times the mean of the first runs: DeepSeek $0.0009, Gemma $0.0015, Qwen $0.0003 | Call logs |
| Money for one call of GPT | $0.004–0.0125, so one write costs $0.04–0.25 | No GPT run exists yet |

### PPO

- **One episode** is one run with a randomly drawn team. The rule does not see the values of the team.
- **Input:** money, minutes and calls left, prices, if there is a main program, the number of programs, which files are prepared, the verdicts of each model on the current program, the number of posts about it, and the reported bugs on earlier programs.
- **Output:** one of the 44 combinations. Those that the rules or the budgets do not allow are masked.
- **Reward:** the objective of the [method](method.md#costs-limits-and-reward): the score, minus up to 5 points for money and up to 5 points for time. Without a real price for time, the rule would always use its full budget.
- **Code:** the present network, optimizer and training loop in NumPy.
- **Check against the best plan**, on runs of at most 4 steps, before the rule is frozen:
  1. *Does PPO converge?* Train it on one fixed team, for several teams. It then has the same knowledge as the best plan, so it must lose at most 0.5 points on average.
  2. *What does it cost not to know the team?* Report the points that the general rule loses on random teams. The best plan knows their values, so this loss cannot be 0.
- **Freeze** the rule only after the first check passes, and before the main test. Store its weights and its random seed.

### Policies

| Policy | Role |
|---|---|
| **RL rule** | The controller of the real test |
| **Fixed routines** | The routine of section 3, with one or both testers, with short or full posts, and with one, two or three clean test steps. Also: write and submit. |
| **Best plan** | Knows all values. Exact for at most 4 steps, as an upper limit and a check of the simulator. |
| **DeepSeek alone, GPT alone** | Write, test and fix, with the best fixed routine for one model |

DeepSeek as the director has no reliable model, so it is only in the real test.

### Outputs

1. **Controllers:** RL rule against the fixed routines and the best plan. Also the share of steps in which the RL rule and a fixed routine select different jobs, for the best one and for the one of the real test. If this share is below 10%, RL has no real influence, and we report this.
2. **Win/lose map:** team against GPT over `κ_B`, `φ` and the odds of GPT. The color is the difference in the objective. The table `sim_win_map` also has score, money and minutes, for the win rule.
3. **Value of each decision:** take away one choice at a time from the rule: who works, who reads, prepare, and when to stop. Train each case with 4 seeds, and report the interval over teams and the range over seeds.
4. **Price of communication:** multiply the reading cost by 1 to 30, and show when the rule stops to give posts.
5. **Wrong model:** a tester repeats its first verdict with chance 0 to 1, and a fix after a false alarm keeps a right program with chance 0.5. The code has both switches.

**What to expect.** In the first model, the RL rule was 0.3 ± 0.2 points better than the best routine in runs of 6 rounds, and 2.3 ± 0.2 in runs of 20. Now it has more choices, but the gain can still be small.

## 8. Real test

### Sides

| Side | Director | Models |
|---|---|---|
| **GPT alone** | GPT | GPT |
| **DeepSeek alone** | DeepSeek | DeepSeek |
| **Team, fixed** | Fixed routine | All three |
| **Team, DeepSeek directs** | DeepSeek | All three |
| **Team, RL directs** | RL rule | All three |

| Difference | Question |
|---|---|
| RL team minus GPT | Does the team win? |
| RL team minus DeepSeek alone | Does the teamwork help? |
| RL team minus the two other teams | Does RL help? |

### Same tools for all

Each agent is one process of [pi](https://github.com/earendil-works/pi), a coding agent with an open source. Every agent on every side has these tools:

| Tool | Effect |
|---|---|
| `bash` | Runs a command in the sandbox, and returns the output. `g++` and `python3` are there. |
| `read`, `write`, `edit` | Files in the own folder |
| `save` | Stores a file. It does not compile it or test it. A program that does not compile gets 0 points. |
| `post` | Ends the job. For a model alone, it submits. |

- The [runner](../src/cheap_teams/team.py) owns only the limits, the files, the posts, the controller and the log. It gives no hint about the quality of a program.
- The rules about testing are the same text on all sides: test the examples, compare with a slow program on small inputs, and try large inputs. The team text adds only the job.
- There is one more tool, `direct`, only for DeepSeek as the director. It only names jobs or submits.
- No side gets the skills, files or settings that pi finds on the computer.

### Problems

Take the problems of [LiveOIBench](https://liveoibench.github.io/) that meet all these conditions: difficulty of at least 24, from 2024 or 2025, batch type, no grader file, no special checker, and 3 to 8 scored subtasks. There are 33. For 24 of them, the tests accept only right programs and a reference solution gets full points here. The reasons for the other 9 are in [select_problems.py](../scripts/select_problems.py), and the 24 are in [problems.csv](../data/problems.csv).

- **Main test:** 20 problems. Take 2025 first, then 2024, each from high to low difficulty. Break ties by problem name.
- **Pilot:** 4 problems at places 3, 9, 15 and 21 of this order, so that they are as hard as the main problems. The main test takes the first 20 of the rest.
- **Before use:** a correct reference solution must get full points on the computer of the real test. If this fails, if there is no such solution, or if the statement accepts several right answers, take the next problem. There are no problems left after these 24.

The models can know these problems, because they are older than the models. This is true for all sides, but not equally. The report says so.

### Rules of one run

- The agents get the problem statement, with its examples and limits. They do not get the subtask results, the official tests, the source or the name of the contest.
- A run ends at submit, at $0.50, after 60 minutes or after 80 calls. The current program counts, as in [End](#end).
- The sandbox has no network. Commands read and write only in the own folder of the agent, and use at most 30 seconds and the memory of the problem. The memory of the compiler does not count. Output is cut to 4,000 characters.
- The final program is in C++17.
- A call that did not reach the provider costs nothing, and pi tries it again. If the runner stops a call at a limit of the run, the run is valid, and the call counts only in the $100. If an answer is lost on the way, the call counts at its highest price, the run fails, and it is repeated, up to two times. Its cost counts in the $100, but not in the $0.50 of the new run. A failed run gets no score.

### Thinking levels

DeepSeek, Gemma and GPT use `high`. Qwen has a budget of 16,000 tokens for its thoughts, or half of the answer if the money limit makes the answer shorter. A worker does not think after a cut off answer and in its last calls.

We sent the 9 worker prompts that were cut off in the live runs again, 97 times in total:

| Model | Setting | Answers | Cut off | Longest answer |
|---|---|---|---|---|
| Qwen | `high` or `medium`, no budget | 28 | 0 | 29,011 tokens, 5.4 minutes |
| Qwen | budget 16,000 | 21 | 0 | 17,621 tokens, 3.3 minutes |
| Qwen | budget 8,000 | 28 | 0 | 10,947 tokens, 2.3 minutes |
| Gemma | `high`, `medium` or budget 8,000 | 20 | 7 | 17,412 tokens, or no end before the limit of 32,000 or 64,000 |

- OpenRouter lists no thinking levels for the workers, and `medium` had no clear effect. With `medium`, 2 of 6 answers of Gemma were cut off, and 3 of 6 with `high`.
- Qwen follows its budget, and then uses a tool. We asked 12 times for `slow.cpp` with each budget. With 16,000, 6 first versions solved the first example, and with 8,000 only 3.
- Gemma has no budget. Its answers ended before 18,000 tokens or not at all. So a limit above 32,000 would only take more time.
- With these limits, the live run 22 ended after 17.2 minutes with a post in all 10 jobs. No answer of Qwen was cut off (0 of 34), and one answer of Gemma was.

If the money limit cuts off more than a quarter of GPT's answers in the pilot, GPT uses `medium`.

### Money

Count tokens from the usage that the API reports, at the prices in the [roadmap](roadmap.md#models). A team run pays for all three models.

1. **Pilot:** 4 problems, 1 run of each side: 20 runs, at most $10. The runs of the first design do not count in the comparison.
2. **Blocks:** one block is one run of each side on all 20 problems: 100 runs, at most $50. The first block starts if $50 is left. Another block starts only if the money left is at least 1.25 times the cost of the most expensive block so far, and if it can end by January 4.
3. **Plan for 2 blocks. Stop after 3.** The team runs of the first design cost at most $0.065. If the new ones cost about the same, a block costs about $15: at most $10 for GPT, and about $5 for the other sides.
4. At $100 the runner stops all calls. An incomplete block does not count in the main comparison.

### Time on the computer

12 runs at the same time, so one block takes at most 9 hours. A run is stored before it starts, with its highest cost of $0.50. So a crash or a second process cannot pass the $100. After a stop, only the unfinished runs start again. The final programs are scored first, and then the other saved main programs, with a limit of 12 hours.

### Scorer

Use the [LiveOIBench evaluator](https://github.com/LiveOIBench/LiveOIBench-Evaluation) (Apache-2.0) with a few changes: it runs the compiler and the programs in our sandbox, limits the output, gives a stack of 256 MB, as contest servers do, and takes the CPU time from the kernel. A program cannot write files. A busy computer can make a right program too slow. So if a program gets less than 100 points, score it again and keep the better score. The official comparison accepts a small relative error (`1e-6`) if the answer is one number, also for whole numbers. We keep it, so full points do not always mean a right program.

Download the test files of 2024 and 2025 once (23 GB) to a folder that Git ignores.

### Pilot decisions

The pilot can change only these points, before the main test:

- **GPT is too good:** if it gets full points on all 4 problems, stop and ask the user.
- **Call limits of a job:** if more than a quarter of the write jobs end without a program, set write to 25 calls. If more than a quarter of the test jobs end without a verdict, set test and fix to 10. The 80 calls of a run stay.
- **The time limit:** change the 60 minutes, equally for all sides, only if more than a quarter of the runs reach it.
- **The thinking level of GPT**, as above.
- **The ranges** of the simulation, and then the final training of the RL rule. Fit the missing verdicts, the failed prepare jobs, the calls and the minutes for each worker, with the failed jobs included. In the first live run, Qwen needed 10.8 minutes for one job, and the range ends at 6.
- **Tests that come too late:** allow a test only if the calls that are left after it are enough for a fix. In simulation, the first RL rule orders such a useless test in 37% of its runs. This costs 0.16 ± 0.07 points.

### Analysis

- **Score:** official points divided by the maximum, from 0 to 100. Average over repeats, then over problems.
- **Main numbers:** the differences of the [sides](#sides) in score, money, minutes and objective, with 95% intervals from a paired bootstrap over problems.
- **Win:** the [rule of the project](research-question.md).
- **Controllers:** how often each one calls each model, gives posts, prepares and stops. For each step of the two other teams, store what the RL rule would select.
- **What each job added:** the official score of the first main program minus the final one, true and false verdicts of each model with and without reading, and jobs without a result.
- **Fit:** the scores of the saved programs show which were right. First count right programs, verdicts on right and wrong programs, repairs after short and full posts, and jobs without a result. Then estimate `a`, `t`, `φ`, `g` and `κ` with a likelihood over the hidden bug kinds. First test the fit on simulated logs. If it does not find a value again, use its full range.
- **H11:** fit on 10 problems, predict the mean difference of the other 10, then swap. The prediction must have a smaller error than the mean difference of the first half. Fix the halves and the method before the main test.
- **Data:** store runs, calls, events (jobs with their posts, and decisions with their states), program versions and scores in `results/results.sqlite`. Git gets no keys and no copy of the problem statements.

### What the test cannot show

- **Small differences.** With 2 or 3 repeats, a score difference is clear only from about 16 points or more. The effect of RL is probably smaller. So the simulation gives the main evidence for H10. The real test shows if the direction is the same, and compares money, minutes and choices.
- **Other teams.** The result is for these models and these problems.

## 9. Work and order

| Step | Deliverable | Finish by |
|---|---|---|
| 1. Model and theory | The new parts of the [method](method.md) in code, and numerical checks of L1 to L6 | Dec 27 |
| 2. Runner | Jobs, limits, controllers, mocked tests, and a live test of the three cheap models on two easier problems | Dec 28 |
| 3. Simulator and PPO | Outputs 1 to 5, the best fixed routine, a first rule that passes the check against the best plan | Dec 29 |
| 4. Review | Codex reviews the theory and the code once | Dec 30 |
| 5. Pilot | Real cost and first values. **It uses GPT and up to $10: ask the user before the start.** Then final training, and freeze. | Jan 1 |
| 6. Main test | 2 blocks, or 3 if they fit | Jan 4 |
| 7. Fit and analysis | H8 to H12 answered | Jan 6 |
| 8. Report and slides | Final submission. January 9 and 10 are reserve. | Jan 8 |

Step 2 runs in parallel with steps 1 and 3.

**If the work is late,** cut in this order: the third block, outputs 4 and 5, the fit of `κ` (then H11 uses only the counts), the side *Team, fixed* in the real test, and the second block. Do not cut the RL team, DeepSeek alone or GPT alone.

**What stays:** `sandbox.py`, `scorer.py`, `problems.csv`, the network and the training in `ppo.py`, the money rules and lost-call rules in `team.py`, and the proofs of L1 to L4. **What goes:** the tools `ask`, `report` and `submit`, the compile check in `save`, and the line of advice. Do not keep two versions.

### Left to the builder

The exact text of the instructions, the table layout, the network size, the optimizer for the fit, and the plots.
