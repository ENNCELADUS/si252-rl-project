# Results in simulation

**These numbers are from the first model**, in Git at `bfec43b`: one job in each round, and RL only as advice. [Work item 3](roadmap.md#work-items) replaces them.

What the [model](method.md) says about the three questions. All numbers here come from [simulate.py](../scripts/simulate.py), with values from the [ranges of the simulator](../src/cheap_teams/arena.py). They do not come from real models. One point is one percent of the full score. An interval is a 95% interval over random teams. A share of cases compares the mean result of each random team, not single runs. This mean is over 400 runs of each side, or it is the exact value for a best plan.

## Short answers

1. **Can the team beat GPT?** In score, often. On score, money and rounds together, rarely. With 6 rounds and the RL rule, the team has a higher score than GPT in 57% of 1,000 random cases, and wins on all three in 3%. With 20 rounds the numbers are 75% and 0%. GPT never wins on all three, because it costs more. So the usual result is a trade-off: the team is cheaper and often better, but it needs more rounds.
2. **When do the workers pay?** In all worlds that we tested. They add 8.5 ± 0.7 points to the best plan of the lead with 6 rounds. Exclusive bugs of the workers matter more than their low price, but they are not the main part of the gain.
3. **Does the RL rule help?** In long runs, if a repeated test brings new information. In runs of 3 to 6 rounds together, a simple routine is as good. With exactly 6 rounds, the rule is 0.3 ± 0.2 points better than the best routine. With 20 rounds, the rule is 2.3 ± 0.2 points better than the best routine. If testers repeat their verdicts often, this gain is gone.

## Team against GPT

### Score, money and rounds

The [win rule](research-question.md) uses score, money and time. Rounds are the only time in the model, and one round is equally long for both sides. The table shows 1,000 random cases. GPT uses "own test to the end", its best routine on average.

| Policy | Score, 6 rounds | Money | Rounds | Score, 20 rounds | Money | Rounds |
|---|---|---|---|---|---|---|
| **RL rule** | 65.6 | $0.024 | 5.2 | 72.4 | $0.073 | 19.1 |
| Workers test to the end, F | 65.3 | $0.024 | 5.2 | 67.4 | $0.090 | 19.3 |
| Workers test 3 times, F | 65.3 | $0.022 | 4.9 | 70.0 | $0.049 | 10.5 |
| Workers test, F | 62.6 | $0.014 | 3.1 | 64.5 | $0.017 | 3.9 |
| Lead alone, own test to the end | 58.7 | $0.020 | 5.1 | 61.2 | $0.075 | 19.1 |
| Write and submit | 53.4 | $0.004 | 1.0 | 53.4 | $0.004 | 1.0 |
| **GPT** | 63.9 | $0.296 | 2.9 | 64.2 | $0.319 | 3.4 |

GPT stops early because its $0.50 is gone. The next table shows the share of cases for each result. "Neither" means that one side is better in one of the three, and the other side in another.

| Team policy | Rounds | Higher score | Team wins on all three | GPT wins on all three | Neither |
|---|---|---|---|---|---|
| RL rule | 6 | 57% | 3% | 0% | 97% |
| RL rule | 10 | 66% | 2% | 0% | 98% |
| RL rule | 20 | 75% | 0% | 0% | 100% |
| Workers test, F | 6 | 45% | 13% | 0% | 87% |
| Workers test, F | 20 | 52% | 10% | 0% | 90% |

Short routines win on all three more often than the rule, because they use fewer rounds.

GPT writes better than the lead in 82% of the cases. The table splits the cases for the RL rule.

| Rounds | Odds of GPT | Higher score | Team wins on all three | Team minus GPT, points |
|---|---|---|---|---|
| 6 | below the lead | 91% | 9% | +10.7 ± 1.3 |
| 6 | above the lead | 50% | 1% | −0.4 ± 0.7 |
| 20 | below the lead | 97% | 0% | +17.3 ± 1.7 |
| 20 | above the lead | 71% | 0% | +6.1 ± 0.8 |

**Best plans.** The planner is exact, up to very small rounding of the computer. With 3 to 6 rounds, the best team plan has a higher score than the best GPT plan in 54% of 400 cases: 94% if the odds of GPT are below the lead, and 45% if they are above. The average difference is +0.6 ± 0.9 points. The lead alone has a higher score in 24%. The planner gives only the score, so money and rounds are not known for best plans.

### Where is the score of the team higher?

![Team minus GPT for three false alarm rates and three run lengths](figures/win-map.png)

Both sides use their best plan and know all values. The team has values near the middle of the ranges: `a` of the lead is 0.75, 0.35 and 0.1, `t = 0.45`, `κ_A = 0.4`, and `κ_B + κ_C = 0.6`. GPT misses half of its own bugs. One action of GPT costs $0.11, so its $0.50 pays for 4 actions.

The table shows the odds of GPT, compared with the lead, at which both sides have the same score (`φ = 0.15`). Below these odds, the score of the team is higher. The map has 9 values of the odds, and we interpolate between them on a log scale.

| Rounds | `κ_B = 0` | `κ_B = 0.3` | `κ_B = 0.6` |
|---|---|---|---|
| 3 | 1.2 | 1.5 | 1.7 |
| 4 | 1.2 | 1.5 | 1.8 |
| 5 | 1.4 | 1.8 | 2.3 |
| 6 | 1.5 | 1.9 | 2.7 |

- More rounds help the team. GPT has no money for them.
- False alarms make `κ_B` less valuable. With 6 rounds and `κ_B = 0.6`, the limit is 3.6 for `φ = 0.05`, and 1.9 for `φ = 0.3`.
- If GPT has 5 times the odds of the lead, the score of the team is lower everywhere on this map, by 4 to 18 points.

The map has a region where the score of the team is higher. H8 asks if realistic values are in it. Only the real runs can answer this.

## What are the workers worth?

![Points that the workers add, for each share of bugs that only they can find](figures/workers.png)

This is the best plan of the team minus the best plan of the lead alone (`φ = 0.15`). With 6 rounds, the workers add 3.8 points at `κ_B = 0` and 10.7 points at `κ_B = 0.6`.

To see why the workers help, we took 200 random teams with 6 rounds and removed one advantage at a time. The gain with all advantages is 8.5 ± 0.7 points.

| What we remove | Gain that is left | Fall of the gain |
|---|---|---|
| Nobody finds the bugs of kind B | 4.8 ± 0.6 | 3.7 ± 0.5 |
| The lead finds the bugs of kind B too | 5.6 ± 0.7 | 2.9 ± 0.4 |
| An explanation helps no more than a verdict | 5.7 ± 0.5 | 2.8 ± 0.4 |
| One of the two workers | 5.8 ± 0.7 | 2.7 ± 0.4 |
| The low price: workers cost as much as GPT | 7.3 ± 0.7 | 1.2 ± 0.2 |
| The low price: workers cost as much as the lead | 8.5 ± 0.7 | 0.0 |
| Workers never write programs | 8.5 ± 0.7 | 0.02 ± 0.01 |

**Exclusive bugs against price (H9).** This is a paired comparison on the same 200 teams. If the lead finds the bugs of kind B too, the workers have no exclusive bugs, and their gain falls by 2.9 points. If the workers cost as much as the lead, it does not fall. The difference is 2.9 ± 0.4 points. So exclusive bugs matter more than the low price. If the workers cost as much as GPT, the gain falls by 1.2 points, and the difference is 1.7 ± 0.4 points.

Exclusive bugs explain less than half of the gain. Two other advantages are almost as large: two workers test in one round, and their explanations make the next program better. In the model, workers should test and explain. It almost never helps if they also write programs: this makes the best plan better in 13 of the 200 teams, by at most 0.6 points.

## Does the RL rule improve the teamwork?

![Points lost to the best plan, and gain for longer runs](figures/policies.png)

The rule does not know the values of its team. The best plan knows them all. R is a verdict with the failed test, and F also explains the bug. "3 times" submits a program after three test rounds without a reported bug. "To the end" tests while money and rounds allow, and always keeps one round and the money for a repair. All routines write again after a reported bug.

**3 to 6 rounds, 400 random teams, 2,000 runs for each:**

| Policy | Score | Lost to the best plan |
|---|---|---|
| Best plan of the team | 65.3 | 0 |
| **RL rule** | 64.4 | 0.9 ± 0.2 |
| Workers test to the end, F | 64.4 | 0.9 ± 0.2 |
| Workers test 3 times, F | 64.4 | 0.9 ± 0.2 |
| Workers test twice, F | 64.2 | 1.1 ± 0.2 |
| Workers test, F | 62.8 | 2.5 ± 0.2 |
| Workers test, R | 61.2 | 4.1 ± 0.3 |
| Lead alone, own test to the end | 58.5 | 6.8 ± 0.5 |
| Lead alone, best plan | 58.4 | 6.9 ± 0.5 |
| Write and submit | 54.2 | 11.1 ± 0.6 |

The best plans are exact values. The other scores are means of random runs, so a routine can be 0.1 points above the best plan of the lead.

**For short runs, a simple routine is as good as the rule.** Over 3 to 6 rounds, the rule minus "to the end" is 0.0 ± 0.1.

**Longer runs, 1,000 random teams.** The table shows the RL rule minus each routine. The best plan is too slow for these runs.

| Rounds | Workers test, F | Twice, F | 3 times, F | To the end, F |
|---|---|---|---|---|
| 3 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4 | +1.7 ± 0.2 | 0.0 | 0.0 | 0.0 |
| 6 | +2.9 ± 0.2 | +0.8 ± 0.2 | +0.3 ± 0.2 | +0.3 ± 0.2 |
| 8 | +4.1 ± 0.2 | +1.3 ± 0.2 | +1.1 ± 0.2 | +1.2 ± 0.2 |
| 10 | +5.0 ± 0.3 | +1.8 ± 0.2 | +1.7 ± 0.2 | +2.0 ± 0.2 |
| 15 | +6.7 ± 0.3 | +2.7 ± 0.2 | +2.0 ± 0.2 | +4.0 ± 0.3 |
| 20 | +7.8 ± 0.3 | +3.3 ± 0.2 | +2.3 ± 0.2 | +4.9 ± 0.3 |

**For long runs, more tests alone do not explain the gain.** "To the end" uses as many rounds as the rule and gets fewer points. Each extra test can give a false alarm, and this routine then throws away a right program. "3 times" stops before this happens often. The rule uses all reports on a program, not only the last one.

*Training:* 1,500 updates with 8,192 runs each, with a new random team for each run.

## What if the model is wrong?

The policies are the same in all worlds. They do not know that the world is different.

### Repeated tests

With chance `ρ`, a tester repeats its first verdict on the same program. In the model, `ρ = 0`.

![Gain of the RL rule over three routines, for each chance of a repeated verdict](figures/repeated-tests.png)

RL rule minus routine, 20 rounds:

| `ρ` | Workers test, F | 3 times, F | To the end, F |
|---|---|---|---|
| 0 | +7.8 ± 0.3 | +2.3 ± 0.2 | +4.9 ± 0.3 |
| 0.25 | +7.1 ± 0.3 | +2.1 ± 0.2 | +3.7 ± 0.3 |
| 0.5 | +5.9 ± 0.2 | +2.0 ± 0.2 | +1.8 ± 0.2 |
| 0.75 | +4.0 ± 0.2 | +1.9 ± 0.2 | −0.6 ± 0.2 |
| 1 | 0.0 ± 0.2 | 0.0 ± 0.2 | +0.1 ± 0.2 |

At `ρ = 0.75`, the simple routine "to the end" is better than the rule. At `ρ = 1`, one test by both workers is enough. So the pilot must measure how often a second test of the same program finds a bug that the first one missed.

### Other worlds

- **Repairs can keep:** a new program after a false alarm keeps a right program right with chance 0.5.
- **Only true reports help:** a report improves the next program only if its tester can find the bug. A false alarm gives no repair factor.
- **Partial score by kind:** a wrong program has a different partial score for each bug kind, with the same mean. In one world hidden bugs (kind C) score high, and in the other they score low.
- **Bugs that only the lead finds:** half of the bugs of kind A.

"Higher score" is the share of cases where the RL rule scores higher than GPT. "Workers" is the best policy with workers minus the best routine of the lead alone. "RL" is the rule minus the best routine in this world. Each pair is for 6 and 20 rounds.

| World | Higher score | Workers | RL |
|---|---|---|---|
| The model | 57%, 75% | +6.9, +11.2 | +0.3, +2.3 |
| Tests repeat, `ρ = 0.5` | 57%, 73% | +7.1, +9.6 | +0.1, +1.8 |
| Tests repeat, `ρ = 1` | 49%, 56% | +6.4, +8.1 | 0.0, 0.0 |
| Repairs can keep | 65%, 84% | +7.8, +9.5 | −0.2, +1.8 |
| Only true reports help | 47%, 68% | +5.6, +11.5 | +0.1, +1.8 |
| Hidden bugs score high | 58%, 78% | +6.8, +11.8 | +0.2, +2.3 |
| Hidden bugs score low | 57%, 71% | +7.0, +10.5 | +0.2, +2.4 |
| Bugs that only the lead finds | 51%, 65% | +5.2, +7.5 | +0.2, +2.3 |

The 95% intervals are about ± 3 points for the shares, ± 0.4 to 0.6 for the workers and ± 0.2 for RL.

- **Question 1:** the team wins on all three in at most 4% of the cases with 6 rounds, and in none with 20 rounds. The share with a higher score falls most if tests always repeat: from 75% to 56% with 20 rounds.
- **Question 2:** the workers pay in every world. They are worth less if the lead finds bugs that they miss.
- **Question 3:** in long runs, only repeated tests remove the gain of RL. With 6 rounds, the difference to the best routine is between −0.2 and +0.3 points.

![The score map with 6 rounds in three worlds](figures/wrong-model.png)

For this map, each side plays the best policy of a short list: the rule or a routine for the team, and a routine for GPT. The best plan is not used, because it is only right in the model. At `κ_B = 0.3`, the score of the team is higher up to GPT odds of 1.9 in the model, 1.7 if tests always repeat, and 2.3 if repairs can keep a program.

## Reproduce

The script writes the tables `sim_…` in `results/results.sqlite`, the rule in `results/rule.npz` and the figures. All random seeds are fixed. Each part can run alone, for example one world and then the figures:

```sh
uv run --locked python scripts/simulate.py repeat-0.5 figures
```
