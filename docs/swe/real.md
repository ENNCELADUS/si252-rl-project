# SWE real test: the trained policies direct real models

Approved on 2027-01-01. The trained policies of the [SWE simulation](design.md) direct ten real small models on real software tasks. The world is the same code as in the simulation. Only three things are real: what a job gives, how long it takes and what it costs.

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
| Worker | One agent with its own history: 3 DeepSeek V4.1 Flash, 4 MiMo V2.6 Flash and 3 Hy4 Flash, in the places of the three tiers |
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
- **Prices** of the workers are the measured prices of their drafts, divided by `u`.

The command `calibrate` measures these values on the tasks of the pilot. A worker writes one module, others test it alone and integrated, and repair it.

## 5. Sides and limits

| Side | Who | Question |
|---|---|---|
| **rl** | The team, directed by the trained policy. The two seeds take turns. | |
| **greedy** | The same team and plan, directed by the best heuristic of the simulation | Does RL help? |
| **fable** | Claude Fable 5.2 alone | Does the team beat a strong model? |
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
   4. What are the real prices of Fable and Flash, and how many tasks does Flash alone solve?
3. **If the simulation is clearly different from the pilot:** fit its values and its final reward to the pilot tasks only, and train the two policies further in the new simulation with some random variation. The real runs are never used for training.
4. **Main test:** 17 tasks, 3 repeats, 4 sides. Nothing changes after its first run.
