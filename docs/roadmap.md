# Roadmap

What work is left, and what each item delivers. The [design](lead-team-design.md) gives the assumptions H8 to H11, the experiments and the dates. The numbers of the assumptions continue those of an earlier design, which is in Git at `d7c249f`.

## Work items

- [x] **1. Theory.** The [method](method.md) with L1 to L5, and the [proofs](proofs.md) with numerical checks.
  - Answer: a hidden score sets a ceiling. Workers raise it if they find bugs that the lead cannot find, or if their explanations give better repairs.
- [x] **2. Simulation.** Simulator, best plan, win/lose map, and the value of the workers. Settles H9 in simulation, and shows where H8 can hold.
  - Answer: the team often gets a higher score for less money, but it needs more rounds, so it seldom wins on all three measures. H9 holds. H8 needs the values of the real runs. See the [results](results.md).
- [x] **3. RL.** A rule trained by PPO, compared with the best plan and the fixed routines.
  - Answer: it gains 2.3 points over the best fixed routine in runs of 20 rounds, and almost nothing in short runs or if a second test only repeats the first. See the [results](results.md#does-the-rl-rule-improve-the-teamwork).
- [x] **4. Real team.** Runner with pi, sandbox, official scorer and checked problems. A small live test of the three OpenRouter models.
  - Answer: the three models work together through the [runner](../src/cheap_teams/team.py). Ten runs on four easier problems (difficulty 13 to 21) cost $0.01 to $0.06 each and took 4 to 17 minutes. Seven got 100 points, two got 29 and one got 0. The 24 problems of the main test are in [problems.csv](../data/problems.csv).
- [x] **5. Review.** Codex reviews the problem, the theory and the code once, after items 1 to 4.
  - Answer: the problem fits the course and real coding agents. We corrected the conditions of L2 to L5, the comparison on all three measures, the limits on money, the sandbox and the scoring of failed runs.
- [ ] **6. Pilot.** Real cost, time and first values. Final training of the rule.
  - Now: 2 of 16 runs are done, both by the team: 100 points on `five` and 44 on `boi`. The GPT runs wait for the permission of the user.
- [ ] **7. Main test.** 2 to 5 blocks on 20 problems, with scores. Settles H10.
- [ ] **8. Fit and analysis.** First show on simulated logs which values the fit can find. Then the model against the real runs. Settles H8 and H11.
- [ ] **9. Report and slides.** Due 22:59 on January 10, 2027.

## Small test on real models

The API cost of all real tests together is at most **$100**, at the list prices below. The [design](lead-team-design.md#money) gives the rules.

## Models

Prices are list prices per 1M tokens on 2026-12-24. One attempt is 5K input and 3K output tokens, with thinking included.

| Role | Model | Input / output | Cached input | Per attempt | Price ratio `r` |
|---|---|---|---|---|---|
| Strong | [GPT-6.1 Sol](https://openai.com/index/introducing-gpt-6-1-sol/) | $2 / $10 | $0.10 | $0.0400 | 1 |
| Lead | [DeepSeek V4.1 Flash 1017](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) from DeepInfra (FP8) | $0.098 / $0.294 | $0.0029 | $0.0014 | 29 |
| Worker | [Gemma 4 26B A4B](https://openrouter.ai/google/gemma-4-26b-a4b-it) from NextBit (FP4) | $0.075 / $0.225 | $0.0375 | $0.0011 | 38 |
| Worker | [Qwen3.7 Flash](https://openrouter.ai/qwen/qwen3.7-flash) from Alibaba | $0.03 / $0.13 | $0.006 | $0.0005 | 74 |

Qwen costs more if a prompt has more than 32K tokens: $0.10 / $0.40.
