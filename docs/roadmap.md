# Roadmap

What work is left, and what each item delivers. The [research question](research-question.md) explains how the SWE theory and the OI experiment belong together. The [SWE design](swe/design.md) and the [OI design](oi/design.md) give the assumptions, the experiments, and what to cut if the work is late.

The first design of the OI experiment had RL only as advice, and DeepSeek without a call limit. It is in Git at `bfec43b`, with its simulation, its RL rule and 12 finished team runs. The items below are for the new design.

## Work items

### SWE theory

The [design](swe/design.md) of 2026-12-28 replaces an earlier setup, and everything ran again. The earlier setup with its results is in Git at `5bca4db`. The [plan](swe/plan.md) has the tasks.

- [x] **World and theory.** One price list, the same money limit for both sides, no deadline, a stated value of an hour, the formal problem, and T1 to T4 with the new numbers (tasks 1 to 4).
  - The [world](../src/cheap_teams/swe_dag.py) has all of this, and its [tests](../tests/test_swe_dag.py) pass. The [theory](swe/theory.md) has the formal problem, a new T2, and examples with the new numbers.
- [x] **Baselines.** A planned end, mocks and larger grids. All baselines tuned for each team in each of the 12 cases (tasks 5 and 6).
  - 404 settings are in `swe_tuned`. The simple greedy rule is better than the adaptive heuristic for each team ([results](swe/results.md#room-for-a-better-director)).
- [x] **Review.** One review of the changed model by Codex, before the long runs (task 7).
  - It made 23 findings, and 19 of them led to a change, in `aab98d8`. The worst one: a price of 0 for the money switched the heuristics off in 24 of 64 trials. Four rules stay: the random draws of a project depend on its batch, 3 of 10,000 projects have no hub, a job can pass 128K tokens once, and a last test needs money for a fix.
- [x] **Check of the room.** The speed of long projects, the tuning run, the grid edges, and the share of projects without a job (task 8).
  - There is room, so the world stays: with ten small models, the adaptive heuristic is 4.2 points better than the best fixed workflow, and the informed one 6.0 ([results](swe/results.md#room-for-a-better-director)). The tunings add up to about 20 hours for one process, and we ran two on one card. A training needs about 3 hours for each seed.
- [x] **Policy and PPO.** One policy for all teams, limits and values of time, with 2 seeds (tasks 9 and 10).
  - Both trainings ended without a warning: `results/swe_policy_seed_0.pt` and `results/swe_policy_seed_1.pt`, with their checks in `swe_training`.
- [x] **Full run.** All outputs with the mechanism and stress checks, and the results. Settles H13 to H17 (tasks 11 and 12).
  - H13 to H17 all hold in simulation ([results](swe/results.md)). RL is 1.6 to 2.6 points better than the best heuristic for ten and twenty small models. Ten small models beat one Fable in score with $8 at 1 and 5 points for an hour, and lose above $20.

### OI experiment

- [x] **Theory.** The model in code, and [L1 to L6](oi/theory.md) with proofs and numerical checks.
  - The [model](../src/cheap_teams/lead.py) has all jobs of the runner, and the [tests](../tests/test_lead.py) check each result and the planner.
- [x] **Runner.** Jobs, call limits, three directors, and no test of a program by the runner. A live test of the three cheap models on two easier problems.
  - The [runner](../src/cheap_teams/team.py) works with the three real models, in 4 runs on 2 problems for $0.16 (runs 18 to 21 in `results/results.sqlite`). The first RL run showed that the workers lost most of their work. After the [fixes](oi/design.md#4-call-limits), all 6 finished jobs of Qwen ended with a post, before 0 of 4. One run failed because a provider did not answer.
- [x] **Simulation and RL.** The simulator with the jobs of the runner, the best fixed routine, a rule trained by PPO, the win/lose map, and the price of communication. Settles H9, and H10 in simulation.
  - Both hold, but the gain of RL is small: 0.3 ± 0.3 points more than the best routine ([results](oi/results.md)).
- [x] **Review.** Codex reviews the theory and the code once, after the theory, the runner and the simulation.
  - It made 35 findings in two rounds, and the fixes are in `981fb03` and `d824047`. Two limits stay: the disk use of a run has no limit, and the money reserve can be a few tokens too low.
- [x] **GPT on olympiad problems.** GPT alone, once on each of the 24 problems.
  - It got full points on all of them ([results](oi/results.md#real-runs-gpt-alone)). So the real test moved to [software tasks](oi/design.md#9-real-test-on-software-tasks).
- [ ] **Pilot on software tasks.** 4 tasks of DeepSWE, each once with GPT, DeepSeek Flash, DeepSeek V4 Pro and the RL team. Then the final training, and the rule is frozen.
  - Now: the 4 tasks are played, V4 Pro has only 2 runs ([results](oi/results.md#pilot-on-software-tasks)). In [wave 2](oi/results.md#wave-2-on-software-tasks), 6 new tasks with more calls and with Kimi, the testers changed no result. Next is the decision about the team, then the training of the rule.
- [ ] **Main test on software tasks.** 20 tasks, each side once, with scores. Settles H12.
- [ ] **Fit and analysis.** First show on simulated logs which values the fit can find. Then the model against the real runs. Settles H8 and H11.

### Delivery

- [ ] **Report and slides.** Due 22:59 on January 10, 2027. Our own date is January 8.

## Small test on real models

The API cost of all real tests together is at most **$100**, at the list prices below. The [design](oi/design.md#money) gives the rules.

## Models

The [design](oi/design.md#money-and-time) tells which models play in which test. Prices are list prices per 1M tokens on 2026-12-24. One attempt is 5K input and 3K output tokens, with thinking included.

| Role | Model | Input / output | Cached input | Per attempt | Price ratio `r` |
|---|---|---|---|---|---|
| Strong | [GPT-6.1 Sol](https://openai.com/index/introducing-gpt-6-1-sol/) | $2 / $10 | $0.10 | $0.0400 | 1 |
| Lead | [DeepSeek V4.1 Flash 1017](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) from DeepInfra (FP8) | $0.098 / $0.294 | $0.0029 | $0.0014 | 29 |
| Alone | [DeepSeek V4 Pro 0813](https://openrouter.ai/deepseek/deepseek-v4-pro-0813) from Alibaba | $0.581 / $1.742 | $0.0581 | $0.0081 | 5 |
| Worker | [Gemma 4 26B A4B](https://openrouter.ai/google/gemma-4-26b-a4b-it) from NextBit (FP4) | $0.075 / $0.225 | $0.0375 | $0.0011 | 38 |
| Worker | [Qwen3.7 Flash](https://openrouter.ai/qwen/qwen3.7-flash) from Alibaba | $0.03 / $0.13 | $0.006 | $0.0005 | 74 |

`kimi` from the gateway of the school counts at the public price of [Kimi K3.1 Pro](https://openrouter.ai/moonshotai/kimi-k3.1-pro): $0.30 / $8.00, cached input $0.15.

Qwen costs more if a prompt has more than 32K tokens: $0.10 / $0.40.
