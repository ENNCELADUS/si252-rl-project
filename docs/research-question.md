# Research question

> Under what conditions does a team of cheap, different models beat one expensive model at equal money and time, and how should what they share change with the budget?

**Win.** The team wins if its quality is at least as good, it uses no more money and no more time, and it is strictly better on at least one of the three. Quality is the average share of stages passed.

**Why this question.** An expensive model costs more per attempt than a cheap model. When a scorer can check every attempt, a team can throw away bad attempts and keep good ones. The team can then use its lower price to try more often, and its different members to cover each other's weak points. Sharing moves everyone forward, but reading costs money, and it can make everyone think alike.

**A clear "the team loses here" is also a good result.** The goal is to find the boundary.

## Goals

1. Give conditions for a win in a small mathematical model with realistic pass chances.
2. Compute the win/lose map over budget, price, overlap and skill.
3. Find how the best share level changes with the budget.
4. Compare policies for a team with unknown skills: a simple rule, PSRL and PPO.
5. Check the predictions on public data and on a small set of real model attempts.

## Not in scope

- A large live competition between real models.
- Training or fine-tuning the language models.
- Free conversation between agents. Agents communicate only through shared results and shared reasoning.
- Tasks that have no automatic scorer.

## What would make the project fail

- The team wins only because it spends more than the expensive model.
- The expensive model is not allowed to retry or to use its own earlier results.
- The simulator uses values that no real model shows.
- A win is credited to diversity, but the best single cheap model does as well.

## Related work

The full review is in the [literature review](literature-review.md). The papers are in the Zotero collection *SI252 RL Project*.

### The gap

Teams of copies of **one** cheap model already beat a frontier model at equal dollars on 4 of 8 scored tasks ([Wang et al.](https://arxiv.org/abs/2611.09798)). So the broad question is no longer open. We found no paper that does any of these:

1. Tests **different** cheap models against a true frontier model at equal money **and** equal time.
2. Predicts from a few measured values when the team wins, and then checks the prediction on other problems.
3. Decides **together** who works next and what to share, under a hard budget.
4. Compares sharing results only with sharing results and reasoning, on scored tasks at several budgets.

The five nearest papers appeared between October and December 2026. Repeat the search before the report is final. We study points 1, 3 and 4 in theory and simulation, and points 2 and 4 with a small test on real attempts.

### Cheap teams against a stronger model

| Paper | What it shows | What it leaves open |
|---|---|---|
| [Parallel Agent Teams](https://arxiv.org/abs/2611.09798) | Teams of one cheap model beat a frontier model at equal dollars on 4 of 8 tasks. | Different members, equal time, sharing as a decision |
| [DiVE](https://arxiv.org/abs/2611.28420) | Five different small models beat a 70B model and lose to a 122B model. They do not clearly beat their own best member. | Frontier model, equal dollars |
| [Squeeze Evolve](https://arxiv.org/abs/2604.07725) | Mixing cheap and expensive models cuts cost. | A team with no expensive member |
| [Simple Baselines are Competitive with Code Evolution](https://arxiv.org/abs/2602.16805) | Simple sampling often matches complex search at equal money. | Cheap teams against a frontier model |
| [Hill Sampling](https://arxiv.org/abs/2609.25510) | Independent edits of the best program are a strong method. | Teams, choice of model |

### Who works and what to share

| Paper | What it shows | What it leaves open |
|---|---|---|
| [BALLAD](https://arxiv.org/abs/2611.17241) | A bandit chooses the model in scored search and cuts cost by up to 65.6%. | Sharing choice, hard money limit |
| [AB-MCTS](https://arxiv.org/abs/2503.04412) | Thompson sampling chooses the model, and a new answer or a refinement. | Cheap-only team, money limit |
| [Compute Allocation for Self-Evolving LLMs](https://arxiv.org/abs/2605.29268) | A bandit allocates calls between search paths. | Several models, sharing |
| [Allocation with a verifier](https://arxiv.org/abs/2611.06372) | Without a good prior, no tested policy beats equal turns. | Overlap, sharing, several stages |
| [OSC](https://arxiv.org/abs/2509.04876) | PPO chooses message content with a communication cost. | Scored search, choice of model |
| [Scaling Discovery through Test-Time Communication](https://arxiv.org/abs/2609.21032) | Sharing helps on scored tasks and fails on small budgets. | Different models, results against reasoning |
| [Full Visibility Makes Agent Swarms Converge Prematurely](https://arxiv.org/abs/2612.10221) | Dense sharing leads early and falls behind later. | Results against reasoning |
| [Think More or Read More?](https://arxiv.org/abs/2610.23246) | Reading other agents uses up room for reasoning. | Scored search |
| [PACT](https://arxiv.org/abs/2606.05304) | No fixed message content is always best. | Dependence on budget |

### Theory and model behavior

| Paper | What it shows | What it leaves open |
|---|---|---|
| [Attention Tax, Handoff Tax](https://arxiv.org/abs/2610.06069) | A limit `ρ*` at equal budget for identical agents that sometimes copy one outcome. | Shared pass chances instead of shared outcomes, different members, prices, a stronger opponent that retries |
| [Phase Transition for Budgeted Multi-Agent Synergy](https://arxiv.org/abs/2601.17311) | Budget conditions for a team win. | Different agents, real models |
| [How Do Large Language Monkeys Get Their Power (Laws)?](https://arxiv.org/abs/2502.17578) | Pass chances vary widely between problems. | Several models with overlap |
| [Correlated Errors in Large Language Models](https://arxiv.org/abs/2506.07962) | Models often fail on the same problems. | Repeated attempts, scored search |
| [Greedy resource allocation](https://doi.org/10.1287/opre.34.6.909) | Greedy allocation is optimal for separate gains that shrink. P4 is a special case. | Overlap between models |
