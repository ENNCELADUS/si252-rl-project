# Roadmap

What work is left, and what each item delivers. The [design](lead-team-design.md) gives the assumptions H8 to H11, the experiments and the dates. The numbers of the assumptions continue those of an earlier design, which is in Git at `d7c249f`.

## Work items

- [ ] **1. Theory.** The [method](method.md) with L1 to L5, and the [proofs](proofs.md) with numerical checks.
- [ ] **2. Simulation.** Simulator, best plan, win/lose map, and the value of the workers. Settles H8 and H9 in simulation.
- [ ] **3. RL.** A rule trained by PPO, compared with the best plan and the fixed routines.
- [ ] **4. Real team.** Runner with pi, sandbox, official scorer and checked problems. A small live test of the three OpenRouter models.
- [ ] **5. Review.** Codex reviews the theory and the code once, after items 1 to 4.
- [ ] **6. Pilot.** Real cost, time and first values. Final training of the rule.
- [ ] **7. Main test.** 3 to 5 blocks on 20 problems, with scores. Settles H10.
- [ ] **8. Fit and analysis.** The model against the real runs. Settles H8 and H11.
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
