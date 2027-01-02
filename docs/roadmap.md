# Roadmap

What work is left, and what each item delivers. The [research question](research-question.md) explains how the parts belong together. The [SWE design](swe/design.md) and the [OI design](oi/design.md) give the assumptions, the experiments, and what to cut if the work is late.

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
  - The runner, in Git at `0f97a3e`, worked with the three real models, in 4 runs on 2 problems for $0.16. The first RL run showed that the workers lost most of their work. After the [fixes](oi/design.md#4-call-limits), all 6 finished jobs of Qwen ended with a post, before 0 of 4. One run failed because a provider did not answer.
- [x] **Simulation and RL.** The simulator with the jobs of the runner, the best fixed routine, a rule trained by PPO, the win/lose map, and the price of communication. Settles H9, and H10 in simulation.
  - Both hold, but the gain of RL is small: 0.3 ± 0.3 points more than the best routine ([results](oi/results.md)).
- [x] **Review.** Codex reviews the theory and the code once, after the theory, the runner and the simulation.
  - It made 35 findings in two rounds, and the fixes are in `981fb03` and `d824047`. Two limits stay: the disk use of a run has no limit, and the money reserve can be a few tokens too low.
- [x] **GPT on olympiad problems.** GPT alone, once on each of the 24 problems.
  - It got full points on all of them ([results](oi/results.md#earlier-real-runs)). So the real test moved to software tasks.

The earlier real runs on software tasks, with one lead and two testers, are in Git at `0f97a3e` ([summary](oi/results.md#earlier-real-runs)). The SWE real test replaces them, and H8, H11 and H12 are not tested.

### SWE real test

The [design](swe/real.md) lets the trained policies direct three real small models.

- [x] **Runner.** The simulated world with real jobs, the plan, the calibration, four sides, and the score after each integration.
  - [RealWorld](../src/cheap_teams/swe_real.py) is a subclass of the simulated world. The [tests](../tests/test_deepswe.py) play a whole team with real containers and a fake provider.
- [x] **Pilot.** Plans and units, then 5 sides on 5 tasks, and the four questions of the [design](swe/real.md#7-order).
  - The old policies finish no project and solve 0 of 5 tasks. A plain workflow with the same team solves 4, GPT-6.1 Sol 4, and one DeepSeek V4.1 Flash alone all 5 ([results](swe/real.md#8-results-of-the-pilot)).
- [x] **New simulation, because the pilot shows a clear difference.** Values and final reward from the pilot only, then more training of both seeds.
  - The [new policies](swe/real.md#9-the-simulator-with-the-values-of-the-pilot) solve 76% and 77% of the simulated projects, and 21% and 41% before. On the real pilot tasks, seed 0 now solves [4 of 5](swe/real.md#10-the-new-directors-on-the-pilot-tasks), and 0 before.
- [ ] **Main test.** 17 tasks, 3 repeats, 4 sides.
  - Now: it runs since January 2, 2027. GPT is complete with 11 of 16 tasks solved, and one of its runs failed because of the request limit. The teams need about 3 days.

### Delivery

- [ ] **Report and slides.** Due 22:59 on January 10, 2027. Our own date is January 8.

## Small test on real models

The user removed the limit of $100 for all real tests on 2027-01-01. Each run has its own money limit ([design](swe/real.md#4-units)), and it is stored with its highest cost before it starts. The earlier real runs cost $32.67.

## Models

Both run on gateways of the school. We count public prices per 1M tokens, read on OpenRouter on 2027-01-01. For DeepSeek, it is the price of DeepInfra.

| Role | Model | Input / output | Cached input |
|---|---|---|---|
| Strong | [GPT-6.1 Sol](https://openai.com/index/introducing-gpt-6-1-sol/) | $2 / $10 | $0.10, and $2.50 to write the cache |
| Team of three, and alone | [DeepSeek V4.1 Flash](https://openrouter.ai/deepseek/deepseek-v4.1-flash) | $0.098 / $0.294 | $0.0029 |
