# OI design: an RL rule that directs three cheap models, and no visible score

Approved on 2026-12-25. This is a simulation. Its real runner and its real runs are removed, and Git has them at `0f97a3e`: GPT got full points on all 24 olympiad problems ([results](results.md#earlier-real-runs)). The real test of the project is now the [SWE real test](../swe/real.md). Where the text says what the runner does, the simulator does the same.

## 1. Purpose

The [course project](../project-brief.md) asks when a network of small models, with limited budgets and costly communication, can beat one large model. The [research question](../research-question.md) gives our version, and what counts as a win.

The design has three principles:

1. **An RL rule directs the team.** In each step it selects who works, on which job, who reads which messages, and when to submit. No model can overrule it.
2. **The models do all tests themselves**, as contestants do. The runner never compiles, runs or compares a program.
3. **Each job of the team has a call limit**, and each run has the same total limit on every side.

### What would make this part fail

- One side has a tool, a test result or a budget that another side does not have.
- An agent sees the official score, the official tests or the subtask results during a run.
- The simulator allows an action that the runner cannot do, or the reverse.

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
| Who directs the team | The RL rule. The simulation compares it with fixed routines. | User |
| Tests | Only by the models, with `bash`. No test harness in the runner. | User |
| Call limits | For each job and each model, DeepSeek included | User |
| Preparation | Qwen writes a slow and simple program, Gemma writes input generators, both only from the statement | User. The controller decides if and when. |
| Score | Hidden from every model, as in an exam | User |
| Problems | Hard problems of LiveOIBench, with its official tests | User |
| Limits of one run | $0.50 and 60 minutes, equal for all sides | User |
| Calls of one run | At most 80, equal for all sides | User |
| Total API cost | At most $100, with all earlier runs | [Roadmap](../roadmap.md#small-test-on-real-models) |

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

The runs of the first design used 42 calls on average, and at most 64. In the four runs where we can count them, DeepSeek needed 10, 13, 18 and 61 calls before its first save. So 20 calls are enough for many problems, but not for all.

## 5. Math model

The [theory](theory.md) defines the model and the results L1 to L6. This table joins the model, the simulator and the runner.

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
| **H10** | A team that the RL rule directs is better than the same team with another controller. | *Simulation:* the RL rule has a higher objective than the best fixed routine, and the 95% interval is above 0. Some teams select the best routine, and other teams give the interval. | We report the differences, and in which states the choices differ |
| **H11** | The model predicts the mean score difference *team minus GPT* on problems that it has not seen. | Not tested: the real runs of this design ended | – |
| **H12** | The team with the RL rule gets a higher score than DeepSeek alone. | Not tested: the real runs of this design ended | – |

## 7. Simulation and RL

### Values

Draw random teams from wide ranges. The [simulator](../../src/cheap_teams/arena.py) has all ranges. The most important ones are:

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
| Money for one call of GPT | $0.004–0.0125, so one write costs $0.04–0.25 | 24 real runs: $0.0134 for one call, and $0.05–0.33 for one problem ([results](results.md#earlier-real-runs)) |

### PPO

- **One episode** is one run with a randomly drawn team. The rule does not see the values of the team.
- **Input:** money, minutes and calls left, prices, if there is a main program, the number of programs, which files are prepared, the verdicts of each model on the current program, the number of posts about it, and the reported bugs on earlier programs.
- **Output:** one of the 44 combinations. Those that the rules or the budgets do not allow are masked.
- **Reward:** the objective of the [theory](theory.md#costs-limits-and-reward): the score, minus up to 5 points for money and up to 5 points for time. Without a real price for time, the rule would always use its full budget.
- **Check against the best plan**, on runs of at most 4 steps, before the rule is frozen:
  1. *Does PPO converge?* Train it on one fixed team, for several teams. It then has the same knowledge as the best plan, so it must lose at most 0.5 points on average.
  2. *What does it cost not to know the team?* Report the points that the general rule loses on random teams. The best plan knows their values, so this loss cannot be 0.
- **Freeze** the rule only after the first check passes. Store its weights and its random seed.

### Policies

| Policy | Role |
|---|---|
| **RL rule** | The trained controller |
| **Fixed routines** | The routine of section 3, with one or both testers, with short or full posts, and with one, two or three clean test steps. Also: write and submit. |
| **Best plan** | Knows all values. Exact for at most 4 steps, as an upper limit and a check of the simulator. |
| **DeepSeek alone, GPT alone** | Write, test and fix, with the best fixed routine for one model |

DeepSeek as the director has no reliable model, so it is not in the simulation.

### Outputs

1. **Controllers:** RL rule against the fixed routines and the best plan. Also the share of steps in which the RL rule and a fixed routine select different jobs, for the best one and for the one of the runner. If this share is below 10%, RL has no real influence, and we report this.
2. **Win/lose map:** team against GPT over `κ_B`, `φ` and the odds of GPT. The color is the difference in the objective. The table `sim_win_map` also has score, money and minutes, for the win rule.
3. **Value of each decision:** take away one choice at a time from the rule: who works, who reads, prepare, and when to stop. Train each case with 4 seeds, and report the interval over teams and the range over seeds.
4. **Price of communication:** multiply the reading cost by 1 to 30, and show when the rule stops to give posts.
5. **Wrong model:** a tester repeats its first verdict with chance 0 to 1, and a fix after a false alarm keeps a right program with chance 0.5. The code has both switches.
