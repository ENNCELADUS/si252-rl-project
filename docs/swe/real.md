# SWE real test: the trained policies direct real models

Approved on 2027-01-01. The trained policies of the [SWE simulation](design.md) direct three real small models on real software tasks. The world is the same code as in the simulation. Only three things are real: what a job gives, how long it takes and what it costs.

## 1. Purpose

**Question.** Does a policy that learned only in simulation direct a real team better than a greedy rule? And is the team better than one strong model, or one small model alone, with the same money and time?

**What would make this part fail**

- The policy sees other information, or other units, than in its training.
- One side has a limit, a tool or a test result that another side does not have.
- The plan misses files that the task needs, so that the team cannot win.
- A value of the main tasks is used to change the simulation, the plan or the policy.

**Not in scope:** training on real runs, training of language models, and our own tasks or tests.

### Approaches

| Approach | For | Against |
|---|---|---|
| **A real version of `World` (selected, by the user).** [RealWorld](../../src/cheap_teams/swe_real.py) is a subclass that replaces the random draws. | The view, the belief, the rules and the orders are the same code. | The real project must fit the tables of the simulation |
| A new runner that builds the same view | Free choice of the jobs | Two versions of each rule, which can differ |
| Play the orders of a simulated run | Simplest | The policy does not see what really happened |

## 2. From the simulation to a real task

| Simulation | Real task |
|---|---|
| Project | One task of [DeepSWE](https://github.com/datacurve-ai/deep-swe): a change of an open-source project, with hidden tests |
| Module graph | A plan that one model writes before the run, see [section 3](#3-the-plan) |
| Value of a module | The same for all modules, because the official result needs all of them |
| Worker | One of three agents with DeepSeek V4.1 Flash, each with its own history. Three is a team size of the training, and the model is tier 1. |
| Candidate | A patch of the files of one module. A module has at most 3. |
| Draft, fix | The worker changes `/app`, and saves the patch |
| Prepare | The worker writes `check.sh`: tests of one module, with stand-ins for the modules that it needs |
| Unit test | The shared project together with one candidate. The worker gives a verdict. |
| Integration test | The shared project. The worker gives a verdict about one module. |
| Message | Bit: the verdict. Summary: one or two sentences. Full: also the proof and the text. |
| Compact | The worker writes notes, and starts a new history with them |
| Integrate | The patch of the candidate goes into the shared project |
| Deliver | The run ends. All patches of the shared project together are the result. |
| Out of date | The same rule: a parent changed after the start of a version |
| Right or wrong | Nobody knows it. The director sees only verdicts, as in the simulation. |

**Rules of a job**

- Each job has a new container without network, from the image of the task, with 2 processors and 4 GB of memory. One reference solution needs 3.5 GB.
- Each job has a limit of turns (draft 60, fix 40, tests and prepare 30, compact 2) and of minutes (24 for a draft, and the shares of the simulation for the others). Near the limit, the worker can only save and post.
- A file belongs to one module. A worker cannot save a change of a file of another module. A file that no module has belongs to the first module that changes it, and the run logs it as missed by the plan.
- A verdict is refused if the worker changed the project, or if a bug has no proof.
- A job without a saved patch or without a verdict gives no result, as in the simulation. A lost call also ends only its job.
- At most 8 commands run at the same time, and only while 5 GB of memory are free. The run logs how long each job waited.

## 3. The plan

DeepSeek V4.1 Flash reads the task and the project, and writes 8 to 16 modules: files, task, interface, at most 3 parents, and the difficulty. The code checks the form: no cycle, at most 6 layers, and each file in one module only. Then the plan is fixed, and both teams use the same one. Its money and its minutes count in the limits of the teams.

It never sees the reference solution or the hidden tests. Afterwards we compare the files of the plan with the files of the reference solution.

## 4. Units

The policy learned with a limit of $6 to $200 in the dollars of the simulation, where the first draft of the best small model costs $0.108. So one dollar of the simulation is `u` = (the real price of a first draft of DeepSeek Flash) / 0.108 real dollars. **The real limit is 8·`u`**, as tight as $8 in the simulation, and the policy sees $8.

- **Time** is one to one. An hour costs 5 points, which is inside the range of the training (0.7 to 20).
- **Context.** One real token counts so that a first real draft leaves as much in the history as in the simulation, 22,000 tokens.
- **Price.** The workers have the price of the best small model in the simulation, because `u` comes from their drafts.

The command `calibrate` measures these values on the tasks of the pilot. A worker writes one module, others test it alone and integrated, and repair it.

## 5. Sides and limits

| Side | Who | Question |
|---|---|---|
| **rl** | The team, directed by the trained policy. The two seeds take turns. | |
| **greedy** | The same team and plan, directed by the best heuristic of the simulation | Does RL help? |
| **gpt** | GPT-6.1 Sol alone, once for each task | Does the team beat a strong model? |
| **flash** | DeepSeek V4.1 Flash alone | Does the teamwork help? |

All sides have the same limit of real money and the same 180 minutes, and the same tools: `bash`, `save` and `post`. A model alone sees after each command what is left.

## 6. Tasks and score

[select_deepswe.py](../../scripts/select_deepswe.py) takes the tasks whose reference solution changes at least 10 source files. There are 22, and all pass the check on our computer: the reference solution passes, and the unchanged project fails. The 17 tasks with at least 8 files of 10 or more new lines are the main test. The other 5 are the pilot. The list is in [deepswe_tasks.csv](../../data/deepswe_tasks.csv).

- **Main score:** the task is solved, so all hidden tests pass.
- **Second score:** the share of the new hidden tests that pass (`f2p`), and of the old ones (`p2p`).
- **Course of a run:** the same scores after each integration, and each order with its belief, each job with its money, minutes, turns and waiting time.

With 17 tasks and 3 repeats, a difference of about 24 to 33 points in solved tasks is clear.

## 7. Order

1. **Plans and calibration** on the 5 pilot tasks.
2. **Pilot:** 4 sides on the 5 tasks, with the policies as they are. It answers four questions:
   1. Is the plan good enough? If it misses files that the task needs, a better model writes all plans.
   2. Do the minutes agree with the simulation, and do the workers wait for the computer?
   3. Does the policy leave modules out, and so lose the whole task?
   4. What are the real prices of GPT and Flash, and how many tasks does Flash alone solve?
3. **If the simulation is clearly different from the pilot:** fit its values and its final reward to the pilot tasks only, and train the two policies further in the new simulation with some random variation. The real runs are never used for training.
4. **Main test:** 17 tasks, 4 sides, 3 repeats, and GPT once. Nothing changes after its first run.

## 8. Measured so far

From the 5 pilot tasks, on 2027-01-01 (runs 1 to 10 in `results/results.sqlite`). The pilot itself has no finished run yet, because the credit at OpenRouter ended.

**Units.** A first draft of Flash costs $0.0147, so `u` = $0.136 and the limit of each side is **$1.09**.

| | DeepSeek V4.1 Flash | MiMo V2.6 Flash | Hy4 Flash |
|---|---|---|---|
| Price of a draft in the simulation: real, and the range of its tier | $0.12, $0.08–0.20 | $0.025, $0.05–0.075 | $0.088, $0.018–0.027 |
| Minutes of a draft, median | 3.9 | 16.7 at Xiaomi | 4.4 |
| Jobs without a result | 1 of 16 | 10 of 22 at Xiaomi | 0 of 17 |

MiMo was slow because of its provider, with 36 tokens for each second. It now runs at Venice, which gave 72 tokens for each second in a short test. Its price above is the price there.

**Plans.** They cost $0.02 to $0.04 and 3 to 7 minutes each, and have 10 to 15 modules in 3 to 5 layers. They name 50 of the 58 old files that the reference solutions change. The 8 missed files have 48 of the 3,150 new lines, and a worker can still change them. So Flash stays the planner. Only the team runs can show if its interfaces are good.

**Waiting.** With at most 5 commands at the same time, jobs waited 5.4% of their time, and 11% on one Go project. So the limit is now 8.

**Real small models are better than the simulated ones.** In one calibration run, only 10 of 15 modules of `helm-array-merge-strategies` were integrated. 64% of the new hidden tests passed already, but the last module broke 8% of the old tests. In the other run, 6 of 13 modules of `dynamodb-toolbox-lazy-recursive-schemas` gave 0%.

**The policies leave modules out, also in the simulation.** Ten small models, modules of equal value, 400 to 1,000 projects:

| Director, limit, value of an hour | Modules delivered | All modules delivered | All modules right |
|---|---|---|---|
| Policy, $8, 5 points | 46% | 1.5% | 0% |
| Policy, $50, 5 points | 47% | 2.8% | 0% |
| Policy, $8, 1 point | 71% | 18.2% | 0% |
| Greedy, $8, 1 point | 41% | 0% | 0% |
| Greedy, $50, 5 points | 43% | 0% | 0% |

The simulation pays for each right module, but a real task is solved only if everything is right. Equal values do not repair this, and more money does not either. So step 3 of the [order](#7-order) needs a new final reward: points for the whole project.

**Claude Fable 5.2 cannot run from here.** OpenRouter refuses it: "This model is not available in your region."
