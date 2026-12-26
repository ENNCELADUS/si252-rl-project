# Roadmap

What work is left, and what each item delivers. The [research question](research-question.md) explains the two parts. The design of [Part I](spec/oi-design.md) and of [Part II](spec/swe-design.md) give the assumptions, the experiments, and what to cut if the work is late.

The first design had RL only as advice, and DeepSeek without a call limit. It is in Git at `bfec43b`, with its simulation, its RL rule and 12 finished team runs. The items of Part I are for the new design.

## Work items

### Part I: experiment on olympiad problems

- [x] **1. Theory.** The [method](method.md) in code, and L1 to L6 with [proofs](proofs.md) and numerical checks.
  - The [model](../src/cheap_teams/lead.py) has all jobs of the runner, and the [tests](../tests/test_lead.py) check each result and the planner.
- [x] **2. Runner.** Jobs, call limits, three directors, and no test of a program by the runner. A live test of the three cheap models on two easier problems.
  - The [runner](../src/cheap_teams/team.py) works with the three real models, in 4 runs on 2 problems for $0.16 (runs 18 to 21 in `results/results.sqlite`). The first RL run showed that the workers lost most of their work. After the [fixes](spec/oi-design.md#4-call-limits), all 6 finished jobs of Qwen ended with a post, before 0 of 4. One run failed because a provider did not answer.
- [x] **3. Simulation and RL.** The simulator with the jobs of the runner, the best fixed routine, a rule trained by PPO, the win/lose map, and the price of communication. Settles H9, and H10 in simulation.
  - Both hold, but the gain of RL is small: 0.3 ± 0.3 points more than the best routine ([results](results.md)).
- [x] **4. Review.** Codex reviews the theory and the code once, after items 1 to 3.
  - It made 35 findings in two rounds, and the fixes are in `981fb03` and `d824047`. Two limits stay: the disk use of a run has no limit, and the money reserve can be a few tokens too low.
- [ ] **5. Pilot.** 12 runs on 4 problems. Then the final training, and the rule is frozen.
  - Now: the GPT runs wait for the permission of the user.
- [ ] **6. Main test.** 2 or 3 blocks of 60 runs on 20 problems, with scores. Settles H12.
- [ ] **7. Fit and analysis.** First show on simulated logs which values the fit can find. Then the model against the real runs. Settles H8 and H11.

### Part II: theory of a software project

The [plan](spec/swe-plan.md) has the tasks of items 9 and 10.

- [ ] **9. Theory.** T1 to T4 with proofs, and their formulas and numerical checks in code (task 1).
  - Now: the [statements and proofs](swe-theory.md) exist. The code does not.
- [ ] **10. World and baselines.** The simulator, the baselines, and the check of the room (tasks 2 to 7).
- [ ] **11. Policy and PPO.** Starts only after the check of the room. Settles H13 to H16.
- [ ] **12. Outputs and review.** The outputs and figures of the [design](spec/swe-design.md#9-outputs), and one review by Codex.

### Both parts

- [ ] **8. Report and slides.** Due 22:59 on January 10, 2027. Our own date is January 8.

## Small test on real models

The API cost of all real tests together is at most **$100**, at the list prices below. The [design](spec/oi-design.md#money) gives the rules.

## Models

Prices are list prices per 1M tokens on 2026-12-24. One attempt is 5K input and 3K output tokens, with thinking included.

| Role | Model | Input / output | Cached input | Per attempt | Price ratio `r` |
|---|---|---|---|---|---|
| Strong | [GPT-6.1 Sol](https://openai.com/index/introducing-gpt-6-1-sol/) | $2 / $10 | $0.10 | $0.0400 | 1 |
| Lead | [DeepSeek V4.1 Flash 1017](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) from DeepInfra (FP8) | $0.098 / $0.294 | $0.0029 | $0.0014 | 29 |
| Worker | [Gemma 4 26B A4B](https://openrouter.ai/google/gemma-4-26b-a4b-it) from NextBit (FP4) | $0.075 / $0.225 | $0.0375 | $0.0011 | 38 |
| Worker | [Qwen3.7 Flash](https://openrouter.ai/qwen/qwen3.7-flash) from Alibaba | $0.03 / $0.13 | $0.006 | $0.0005 | 74 |

Qwen costs more if a prompt has more than 32K tokens: $0.10 / $0.40.
