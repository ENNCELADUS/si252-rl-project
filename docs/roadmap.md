# Roadmap

What work is left, and what each item delivers. The [research question](research-question.md) explains how the SWE theory and the OI experiment belong together. The [SWE design](swe/design.md) and the [OI design](oi/design.md) give the assumptions, the experiments, and what to cut if the work is late.

The first design of the OI experiment had RL only as advice, and DeepSeek without a call limit. It is in Git at `bfec43b`, with its simulation, its RL rule and 12 finished team runs. The items below are for the new design.

## Work items

### SWE theory

The [plan](swe/plan.md) has the tasks of the first two items.

- [x] **Theory.** T1 to T4 with proofs, and their formulas and numerical checks in code (task 1).
  - [T1 to T4](swe/theory.md) hold in all [checks](../tests/test_swe_theory.py).
- [x] **World and baselines.** The simulator, the baselines, and the check of the room (tasks 2 to 7).
  - There is [enough room](swe/results.md#the-room-above-the-best-fixed-workflow): with 10 workers, a heuristic that adapts is 2.5 points better than the best fixed workflow, and 3 points if it knows the workers.
- [x] **Policy and PPO.** Starts only after the check of the room. Settles H13 to H16.
  - With 10 and 20 workers, RL is [5 to 6 points better](swe/results.md#answers) than the best fixed workflow and 3 to 4 points better than the best heuristic, for both seeds. H13, H14 and H15 hold. H16 holds only for RL: broadcast does not fall.
- [x] **Outputs and review.** The outputs and figures of the [design](swe/design.md#9-outputs), and one review by Codex.
  - The [results](swe/results.md) have all outputs. A cheap team loses against one strong model on score, and wins only with 20 workers, 8 times the money and few false alarms. Codex made 20 findings, and the fixes are in `65dd664`. The optional mixed team is not built.

### OI experiment

- [x] **Theory.** The model in code, and [L1 to L6](oi/theory.md) with proofs and numerical checks.
  - The [model](../src/cheap_teams/lead.py) has all jobs of the runner, and the [tests](../tests/test_lead.py) check each result and the planner.
- [x] **Runner.** Jobs, call limits, three directors, and no test of a program by the runner. A live test of the three cheap models on two easier problems.
  - The [runner](../src/cheap_teams/team.py) works with the three real models, in 4 runs on 2 problems for $0.16 (runs 18 to 21 in `results/results.sqlite`). The first RL run showed that the workers lost most of their work. After the [fixes](oi/design.md#4-call-limits), all 6 finished jobs of Qwen ended with a post, before 0 of 4. One run failed because a provider did not answer.
- [x] **Simulation and RL.** The simulator with the jobs of the runner, the best fixed routine, a rule trained by PPO, the win/lose map, and the price of communication. Settles H9, and H10 in simulation.
  - Both hold, but the gain of RL is small: 0.3 ± 0.3 points more than the best routine ([results](oi/results.md)).
- [x] **Review.** Codex reviews the theory and the code once, after the theory, the runner and the simulation.
  - It made 35 findings in two rounds, and the fixes are in `981fb03` and `d824047`. Two limits stay: the disk use of a run has no limit, and the money reserve can be a few tokens too low.
- [ ] **Pilot.** 12 runs on 4 problems. Then the final training, and the rule is frozen.
  - Now: the GPT runs wait for the permission of the user.
- [ ] **Main test.** 2 or 3 blocks of 60 runs on 20 problems, with scores. Settles H12.
- [ ] **Fit and analysis.** First show on simulated logs which values the fit can find. Then the model against the real runs. Settles H8 and H11.

### Delivery

- [ ] **Report and slides.** Due 22:59 on January 10, 2027. Our own date is January 8.

## Small test on real models

The API cost of all real tests together is at most **$100**, at the list prices below. The [design](oi/design.md#money) gives the rules.

## Models

Prices are list prices per 1M tokens on 2026-12-24. One attempt is 5K input and 3K output tokens, with thinking included.

| Role | Model | Input / output | Cached input | Per attempt | Price ratio `r` |
|---|---|---|---|---|---|
| Strong | [GPT-6.1 Sol](https://openai.com/index/introducing-gpt-6-1-sol/) | $2 / $10 | $0.10 | $0.0400 | 1 |
| Lead | [DeepSeek V4.1 Flash 1017](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) from DeepInfra (FP8) | $0.098 / $0.294 | $0.0029 | $0.0014 | 29 |
| Worker | [Gemma 4 26B A4B](https://openrouter.ai/google/gemma-4-26b-a4b-it) from NextBit (FP4) | $0.075 / $0.225 | $0.0375 | $0.0011 | 38 |
| Worker | [Qwen3.7 Flash](https://openrouter.ai/qwen/qwen3.7-flash) from Alibaba | $0.03 / $0.13 | $0.006 | $0.0005 | 74 |

Qwen costs more if a prompt has more than 32K tokens: $0.10 / $0.40.
