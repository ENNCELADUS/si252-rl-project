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

The pilot has a fifth side, **fixed**: the same team and plan with a plain workflow. Each module gets a draft, a unit test by another worker and up to 2 repairs, and then it is integrated. It shows what complete team runs cost and how often they are right. The new simulator uses this.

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

## 8. Results of the pilot

5 tasks, each side once, on 2027-01-02 (phase `pilot`, runs 36 to 63 in `results/results.sqlite`). The policies and the greedy settings came from the old simulator.

**Units.** A first draft costs $0.0097, so `u` = $0.0899 and the limit of each side is **$0.72**.

| Side | Solved | Mean share of new tests | Mean cost | Mean minutes |
|---|---|---|---|---|
| flash, alone | 5 of 5 | 100% | $0.058 | 9 |
| gpt, alone | 4 of 5 | 100% | $0.562 | 13 |
| fixed, team | 4 of 5 | 100% | $0.264 | 38 |
| greedy, team | 1 of 5 | 60% | $0.305 | 32 |
| rl, team | 0 of 5 | 17% | $0.060 | 5 |

The two failures of gpt and fixed are on the same task. Both fail the same two strict old tests there, and a second scoring gave the same result.

**The four questions**

1. **The plan is good enough.** The plans name 49 of the 58 old files that the reference solutions change. The fixed workflow solves 4 of 5 tasks with them. So Flash stays the planner.
2. **The minutes agree after a correction.** A job takes 1.5 to 3 minutes, and the old simulator had 3 to 20. Jobs waited 0.1% of their time for the computer. The real bottleneck is the school service, with about 48 requests for each minute. So at most two teams play at the same time.
3. **The policy leaves modules out.** It integrated 26 of 61 modules, made almost no tests and then delivered. The old reward pays for each right module, but a real task is solved only if everything is right.
4. **One Flash agent is enough for these tasks.** It solves all 5 and costs a tenth of GPT and a quarter of the fixed team. The main test must show if this is also true for the 17 larger tasks.

## 9. The simulator with the values of the pilot

[swe_pilot.py](../../src/cheap_teams/swe_pilot.py) changes the values of the simulator and of the belief. Only the 5 pilot tasks gave them, and the ranges are wider than the measurements.

| | Old simulator | New simulator |
|---|---|---|
| Team | 2 to 20 workers of three tiers | 3 equal workers |
| Right first draft: easy, medium, hard | 90–98%, 32–75%, 1–13% | 96–99.8%, 92–99.5%, 84–98.5% |
| Minutes of a draft | 3–20 | 1–5 |
| False alarms, found bugs | 10–30%, 20–50% | 1–10%, 50–95% |
| Price of a job | the list price | 0.3 to 3 times the list price, different for each project. The director sees it when the job ends. |
| Limit, hour | $6–200, 0.7–20 points | $6–9, 3–8 points |
| Longest time | 24 hours | 175 minutes |
| Final reward | points for each right module | points only if all modules are right |

The fixed workflow in both worlds:

| | New simulator | Pilot |
|---|---|---|
| Cost, in dollars of the simulation | 3.97 | 2.94 |
| Minutes | 40 | 38 |
| Modules delivered | 97% | 100% |
| Tests that report a bug | 8% | 12% |
| Solved | 52% | 4 of 5 |

[train_pilot.py](../../scripts/train_pilot.py) tunes the heuristics and trains both policies further in this simulator.

Results on 2,000 new simulated projects (tables `swe_pilot_training` and `swe_pilot_tuned`):

| Director | Objective | Solved | Cost | Minutes |
|---|---|---|---|---|
| RL, seed 0: before, after | 0.38, **0.69** | 41%, **77%** | $2.9, $6.5 | 25, 88 |
| RL, seed 1: before, after | 0.19, **0.69** | 21%, **76%** | $2.7, $6.4 | 26, 80 |
| Greedy, tuned | 0.59 | 67% | $5.7 | 84 |
| Adaptive, tuned | 0.56 | 66% | $5.7 | 103 |
| Fixed, as in the pilot (the tuning found nothing better) | 0.48 | 52% | $4.0 | 40 |

A first training with a small learning rate and little exploration stayed at 0.49, because its policy almost never tested.

## 10. The new directors on the pilot tasks

The same 5 tasks and plans, with the new policy (seed 0) and the tuned greedy director (phase `pilot-2`, runs 81 to 130).

| | Solved | Modules delivered | Mean cost | Mean minutes |
|---|---|---|---|---|
| RL before | 0 of 5 | 26 of 61 | $0.060 | 5 |
| **RL after** | **4 of 5** | 61 of 61 | $0.662 | 73 |
| Greedy, tuned | 3 of 4, one run is not finished | 50 of 50 | $0.626 | 81 |

So the new simulator closes the gap. Both directors miss only `helm-array-merge-strategies`, with the same two old tests as gpt and fixed. The teams now use almost the whole limit, as in the simulation ($6.5 of $8 there). One Flash agent alone is still much cheaper here.

Two complete runs (101 and 117) were lost because of a fault in the runner: it took the end of the money for a dead service. It is repaired, and the runs were repeated.
