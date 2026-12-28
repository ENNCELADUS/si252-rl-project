# Literature review

Search dates: December 22 to 24, 2026. For each paper we read the abstract and some sections, but not the full paper. **†** means that only the abstract was read. The notes of the first search are in [`literature-review.sqlite`](literature-review.sqlite). They were written for an earlier question, where the team sees the score. The papers are in the Zotero collection *SI252 RL Project*. The last notes there, of December 28, are about the sources of the [SWE theory](swe/theory.md). These five papers are not in Zotero.

## Self-made tests when the score is hidden

| Paper | What it shows | What it means for us |
|---|---|---|
| [Code Monitor Red Teaming for Public-Test-Passing Code](https://arxiv.org/abs/2607.20852)† | About half of 43,677 programs that pass public tests fail hidden tests. Weak verifiers miss most hidden bugs at 5% false alarms. | `t` can be small, and `φ` matters. A worker with a low price can be a weak tester. |
| [Selection Without Signal, Recovery Through Expression](https://arxiv.org/abs/2606.16999)† | For frozen models of at most 1.5B parameters, none of 26 ways to select or repair programs beats best-of-N at equal compute. | It supports a blind share `β`: some failures are systematic. Our models are larger. |
| [You Don't Need Public Tests to Generate Correct Code](https://arxiv.org/abs/2604.21598)† | Trust in public tests makes agents too confident. Hidden tests then fail. | The examples of the statement are not enough. |
| [A Theoretical Analysis of Test-Driven Code Generation](https://arxiv.org/abs/2602.06098)† | Models feedback loops as Thompson sampling, with a regret that cannot be removed if the task text is not clear. | The nearest theory. It has no team, prices or stop decision. Our ceiling L2 has another cause: blind testers. |

## Cheap teams against a stronger model

| Paper | What it shows | What it leaves open |
|---|---|---|
| [Parallel Agent Teams](https://arxiv.org/abs/2611.09798) | Teams of one cheap model beat a frontier model at equal dollars on half of the tasks. A verifier scores every attempt. | Hidden score, different members, equal time |
| [DiVE](https://arxiv.org/abs/2611.28420) | Five different small models beat a 70B model and come near a 122B model. | Strong opponent at equal money, hidden score |
| [Squeeze Evolve](https://arxiv.org/abs/2604.07725) | Mixing cheap and expensive models cuts cost. | A team with no expensive member |
| [Simple Baselines are Competitive with Code Evolution](https://arxiv.org/abs/2602.16805) | Simple sampling often matches complex search at equal money. | So we need fixed routines as baselines |
| [Correlated Errors in Large Language Models](https://arxiv.org/abs/2506.07962) | Models often fail on the same problems. | So all models share the difficulty `z` in our model |

## Who works, and what to share

| Paper | What it shows | What it leaves open |
|---|---|---|
| [Give Up to Get More](https://arxiv.org/abs/2611.06372) | With a verifier, good knowledge about the problems matters more than the rule. Without it, no tested rule beats equal turns. | Hidden score, tests as a decision |
| [BALLAD](https://arxiv.org/abs/2611.17241) | A bandit chooses the model in scored search and cuts cost. | Hidden score, reports |
| [AB-MCTS](https://arxiv.org/abs/2503.04412) | Thompson sampling chooses the model, and a new answer or a repair. | Cheap team, money limit |
| [OSC](https://arxiv.org/abs/2509.04876) | PPO chooses message content with a communication cost. | Coding with a hidden score |
| [PACT](https://arxiv.org/abs/2606.05304) | No fixed message content is always best. | So the lead chooses the format |
| [Think More or Read More?](https://arxiv.org/abs/2610.23246) | Reading other agents uses up room for reasoning. | So a report has a reading cost |
| [Attention Tax, Handoff Tax](https://arxiv.org/abs/2610.06069) | A condition for a team win with identical agents. | Different members, a lead, hidden score |

## The benchmark

[LiveOIBench](https://arxiv.org/abs/2510.09595) has 403 olympiad problems from 2023 to 2025 with official tests and subtasks. GPT-5 reaches the 82nd percentile of human contestants. So hard problems leave room for a difference between the sides.
