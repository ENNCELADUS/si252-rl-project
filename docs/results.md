# Results

What we found, by [roadmap](roadmap.md) item. Symbols are defined in the [method](method.md). The numbers are in `results/results.sqlite`.

## Item 2: skills and overlap on public data

**Data.** [Monkey Business](https://huggingface.co/datasets/ScalingIntelligence/monkey_business) has 10,000 attempts per problem for 14 pairs of a task and a model. The models are Llama 3 and Gemma, from 2024. We left out the Pythia models, because they are much weaker. `data/monkey_business.csv` keeps only the number of passes per problem.

### H1 holds: pass chances vary widely, and a Beta law fits them best

We fitted each law on 10 random attempts per problem. Then we scored it on the next 100 attempts of the same problems, and compared its predicted pass chance at 1,000 attempts with the measured one. All laws use the same attempts. We repeated this for 20 random draws. The table shows the mean over the 14 pairs.

| Law of pass chances | Mean log score per attempt (higher is better) | Mean error of the pass chance at 1,000 attempts | The same error, from 20 problems only |
|---|---|---|---|
| One constant chance | −0.343 | 0.37 | 0.40 |
| Able or never able | −0.301 | 0.23 | 0.31 |
| **Beta** | **−0.169** | **0.09** | **0.21** |
| Beta, and a share that never passes | −0.169 | 0.09 | 0.24 |

Beta has a clearly better score than the two simple laws for 13 of 14 pairs. For Gemma-2B on CodeContests, all laws are equal. It passes 2 of 10,000 attempts on average, so only 3 of 20 draws had any pass to fit. A share that never passes does not improve the score, so the simulator uses the plain Beta law.

![Fits on 10 attempts per problem against all recorded attempts](figures/public-data-fit.png)

**Limit of the Beta law.** It is not exact. From 10 attempts it is 3 to 16 points too low at 1,000 attempts on MATH, and 5 to 14 points too high on MiniF2F, where half of the problems were never solved.

**Few problems are a larger limit.** The last column fits on 20 problems and tests on the others, as in one half of the [real test](roadmap.md#small-test-on-real-models). On MATH the error is 0.04 to 0.15. On CodeContests it is 0.2 to 0.5, except that Gemma-2B is worse. Up to half of the CodeContests draws had no pass at all for Gemma-7B and Llama-3-8B.

### Realistic skills

Fits on all 10,000 attempts per problem:

| Task | Models | `α` | `β` |
|---|---|---|---|
| CodeContests (code) | 4, without Gemma-2B | 0.03–0.04 | 0.35–4.8 |
| MiniF2F (formal proofs) | 2 | 0.06 | 0.28–0.34 |
| MATH | 5 | 0.31–0.38 | 0.41–2.8 |
| GSM8K (easy math) | 2 | 1.0–1.6 | 0.17–0.34 |

In this data, `α` changes mostly with the task, and `β` with the model. On MATH, the largest and the smallest model have almost the same `α` (0.38 and 0.31), but their mean pass chances are 48% and 9%. By [P3](method.md#results), `α` decides who wins on large budgets. So the lead of a stronger model there can be small.

### Realistic overlap: `ρ` is about 0.7 to 0.95

The **measured `ρ`** is the value that explains how often two models both fail after `n` attempts each. It uses the measured pass chances, and no Beta law. Full overlap means that both models have the same order of difficulty. As in the [method](method.md#task-and-models), it includes the difficulty that all models share.

| Pairs | 1 attempt | 10 | 100 | 1,000 |
|---|---|---|---|---|
| MATH, Llama with Gemma (6) | 0.73–0.90 | 0.76–0.92 | 0.73–0.89 | 0.70–0.95 |
| MATH, same company (4) | 0.84–0.90 | 0.84–0.88 | 0.81–0.92 | 0.76–0.91 |
| CodeContests, Llama with Gemma (3) | 0.84–0.97 | 0.87–0.94 | 0.81–0.96 | 0.75–0.90 |
| CodeContests, same company (3) | 0.89–0.94 | 0.90–0.96 | 0.84–0.94 | 0.76–0.88 |
| MiniF2F, same company (1) | 0.64 | 0.80 | 0.92 | 0.93 |

The table leaves out Gemma-2B on CodeContests and the pair on GSM8K, because they have too few passes or failures.

**Accuracy.** We simulated 200 datasets of this size with a known `ρ`. The mean estimate is within 0.015 of the true value. For a true `ρ` of 0.85 and 100 attempts, 95% of the estimates are between 0.66 and 0.99. So one pair is uncertain, but all pairs together show a high overlap.

- **A second company adds little diversity.** Its models overlap almost as much as models of the same company. On large budgets, this [small difference still helps](#h2-holds-the-team-wins-when-the-price-ratio-is-high-enough).
- **`ρ` changes with the number of attempts, but it stays high.** On MATH it changes little. On CodeContests the mean falls from 0.91 to 0.82 between 1 and 1,000 attempts. On MiniF2F it rises.

### The overlap law is only an approximation

- A Gaussian copula fits the attempts of single problems better than our law. At 100 attempts per problem it wins in 98% of the draws, by 0.6 to 38 units of log likelihood for a pair. Its correlation is 0.70 to 0.98.
- The `ρ` with the maximum likelihood falls when attempts are added, for example from 0.85 to 0.61 for Gemma-2B with Gemma-7B on MATH. So it is not the same number as the measured `ρ`. Do not use it for the maps.
- Maximum likelihood is still a good way to predict joint failures. The table shows the mean error of the chance that both models fail, for the 17 pairs.

| Predict from | 10 attempts, for 100 | 100 attempts, for 1,000 |
|---|---|---|
| Our law, fitted `ρ` | **0.043** | **0.023** |
| Gaussian copula | 0.043 | 0.028 |
| Full overlap | 0.053 | 0.036 |
| No overlap | 0.060 | 0.051 |

We keep our law, because the planner needs only joint failures, and it predicts them as well as the copula. The [wrong-model test](roadmap.md#simulation) uses the copula.

### What this means for the next items

- **Maps (item 5):** use `α` from 0.03 to 1.6, `β` from 0.15 to 5, and `ρ` from 0.65 to 0.95.
- **Real test (item 10):** 20 problems with 10 attempts are enough to choose the law. They are not enough to predict large budgets if most problems are hard. Choose stages that the cheap models pass often enough, or record more starting points.
- **Not known:** the values for current models, and for scheduling and routing problems. Item 10 measures them.

## Item 5: when does the cheap side win?

The numbers come from `scripts/win_maps.py`. The expensive model is Llama-3-70B-Instruct. The cheap models are Llama-3-8B-Instruct, Gemma-7B and Llama-3-8B. All cheap attempts have the same price. A budget of `x` pays for `x` expensive attempts.

**How to read a map.** Take the smallest number of cheap attempts that pass as often as `x` expensive ones, and divide it by `x`. This is the **break-even price ratio**. If the price ratio `r` is higher, the cheap side wins: it passes at least as often and pays less. If `r` is equal, it wins only if it passes more often. One stage takes one round for both sides, so time is equal. Budgets above 20 attempts are on a grid with steps of 3%, and the splits on a grid with steps of 5%, so a ratio can be a little too high.

### H2 holds: the team wins when the price ratio is high enough

We count passes directly in the recorded attempts, so this map does not depend on our model.

![Break-even price ratio on recorded attempts](figures/win-map-data.png)

The cheap side wins above its line. The band is the 95% interval over problems, for each budget alone. At budgets of 200 and 300 on CodeContests, it has no upper end: in some resamples of the problems, 10,000 cheap attempts are not enough. In MiniF2F there is only one cheap model.

| Break-even price ratio at budget | 1 | 10 | 100 | 300 |
|---|---|---|---|---|
| MATH, team | 5.0 (4.0–6.0) | 3.5 (2.6–5.2) | 4.9 (2.3–11.5) | 4.7 (1.7–10.2) |
| MATH, best single cheap model | 5.0 | 4.1 | 6.5 | 6.5 |
| CodeContests, team | 37 (12–87) | 35 (14–64) | 20 (7–68) | 15 (4–no limit) |
| CodeContests, best single cheap model | 42 | 50 | 39 | 26 |
| MiniF2F, one cheap model | 2.0 (1.0–3.0) | 0.8 (0.4–2.0) | 1.2 (0.2–48) | 6.9 (0.1–no limit) |
| GSM8K, one cheap model | 5.0 (4.0–8.0) | 4.4 (2.1–12.8) | 0.6 (0.3–10.8) | 0.3 (0.2–9.6) |

**The task sets the price ratio that the team needs.** It is about 4 to 5 on MATH, and 15 to 40 on CodeContests.

### Diversity helps more on larger budgets

| Break-even of the team divided by that of the best single model | 1 | 10 | 100 |
|---|---|---|---|
| MATH | 1.00 (0.80–1.00) | 0.85 (0.73–0.97) | 0.74 (0.59–1.00) |
| CodeContests | 0.88 (0.68–1.00) | 0.70 (0.48–0.98) | 0.52 (0.26–0.86) |

The team can always use one model only, so this number is never above 1 here. For a fair test, we chose the split and the single model on one half of the problems, and scored them on the other half with the same money (`r = 5` on MATH, `r = 40` on CodeContests, 80 halves):

| Pass chance of the team minus that of the single model, in points | 1 | 3 | 10 | 30 | 100 |
|---|---|---|---|---|---|
| MATH | −0.1 | 0.7 | 2.1 | 1.5 | 1.3 |
| CodeContests | 0.3 | 0.4 | 1.7 | 2.9 | 3.0 |

For budgets from 10 to 100, the team is better in at least 94% of the halves. At 200 and 300 this falls to 81% to 90%. The halves overlap, so this is not a significance level.

**This is true although `ρ` is about 0.9.** On hard tasks, one more pass needs many more attempts of the same model. So a small part of the problems that only the other model can solve saves many attempts.

### Overlap decides how much the team is better than its best member

With the fitted Beta skills, we change only `ρ`:

![Break-even price ratio against overlap](figures/win-map-overlap.png)

The solid lines are the team, and the dashed lines are its best member. The gray band is the measured range. Without overlap, the team would need a ratio of only 1.2 on CodeContests at a budget of 100. In the measured range it needs 12 to 54. So on large budgets, a small error in `ρ` changes the answer much.

### H3 holds under the Beta law: on large budgets, `α` decides

![Mean pass chance that a cheap model needs, against its α](figures/win-map-skill.png)

Each line shows the mean pass chance that one cheap model needs at `r = 5`. When the budget grows, the line turns around the `α` of the expensive model. With `α = 0.2`, the cheap model needs a mean of 0.30 for a budget of 1, and 0.66 for a budget of 100. With `α = 0.8`, it needs 0.17 and 0.03. If both `α` are equal, `β` and the price decide.

We also drew 100,000 random pairs of models with `α` from 0.03 to 1.6, `β` from 0.15 to 5 and `r` from 2 to 50, with continuous budgets. We kept the pairs in which the expensive model has the higher mean. This table shows how often a rule names the winner. "Log" draws are uniform in the logarithm of each value, and "even" draws are uniform in the value:

| Rule | Draws | Budget 1 | 10 | 100 | 1,000 |
|---|---|---|---|---|---|
| The model with the higher `α` wins | log | 70% | 87% | 93% | 95% |
| | even | 42% | 61% | 76% | 83% |
| The model with the higher mean wins (here always the expensive one) | log | 57% | 70% | 74% | 75% |
| | even | 18% | 37% | 52% | 59% |
| The small-budget rule of P3 | log | 75% | 58% | 52% | 50% |
| | even | 89% | 70% | 55% | 48% |

In both cases, `α` is the best rule from a budget of 100. The exact share depends on how we draw the models.

**On recorded attempts**, CodeContests agrees: Llama-3-8B-Instruct has the higher mean and is the best cheap model up to a budget of 20. Gemma-7B has the higher `α` and is the best from 30. On MATH the two values of `α` are almost equal, and the lead changes more than once.

### Several stages and equal time

We repeated the comparison for tasks with 5 stages, limits of 5, 10 and 20 rounds, and budgets of 5, 10 and 20 for the full task. Each stage is a random recorded problem, and both sides use the [exact planner](method.md#exact-planner). The team has the two best cheap models. The table gives the range of the ratio over all these limits:

| Break-even price ratio of the team | MATH | CodeContests |
|---|---|---|
| Same limit on rounds | 3.0–3.8 | 32–38 |
| Also no more expected rounds and money than the expensive model uses | at most 3.5–3.8 | at most 32–38 |

- The ratios are close to those of one stage.
- The second row is an upper limit. It uses the policy that passes the most stages. A policy that passes a little less but finishes earlier can win at a slightly lower ratio, for example 3.6 in place of 3.8.
- Equal time costs the team little, because it can run attempts in parallel.
- The planner has [limits](method.md#exact-planner) on attempts and round sizes, and on CodeContests it buys attempts in packs of 10. Without the limit on attempts and with 13 round sizes, no ratio of the first row changed, and those of the second row changed by less than 0.006. With packs of 5, for budgets of 5 and 10, one ratio changed from 38 to 37.

### Which conclusions depend on the model?

| Test | Result |
|---|---|
| Our model against the recorded attempts | The break-even of the team is within a factor of 1.3 on MATH and 1.9 on CodeContests. The model misses the fall on CodeContests at large budgets. |
| Gaussian copula in place of our overlap law, matched to the same joint failures at 100 attempts | MATH stays at 4.0 to 4.5. On CodeContests the team needs more: 41 in place of 32 at a budget of 100. At `r = 35`, for example, the winner changes. |
| The same copula, but each pair of models has its own overlap | 4.0 to 4.2 on MATH and 27 to 36 on CodeContests |
| Able or never able, with its own overlap | Different and wrong. The team never catches the expensive model on CodeContests from a budget of 10, and on MATH it wins at almost any price from 50. Even full overlap in this law gives fewer joint failures than the recorded attempts. |
| Tasks that are easy or hard at every stage (5 stages, 10 rounds, both sides plan with the wrong law) | 3.8 to 4.6 on MATH and 33 to 36 on CodeContests. With no more rounds than the expensive model uses, up to 5.4 and 38. |

### What this means

- **The first question about a team is the price ratio, and the second is the task.** With these models, a ratio of 5 is about enough for MATH and not enough for CodeContests.
- **A team is better than one cheap model mostly when the budget is large.**
- **The intervals are wide:** there are 127 to 140 problems per task.

## Item 6: what should the team share?

The numbers come from `scripts/share_levels.py`. The team has the two best cheap models of item 5, with the skills and the overlap of the public data. The price of all cheap attempts is equal.

### Sharing results is worth little when the overlap is high

We compare level R with a team that does not share. In that team, each model works alone from its own last solution, and the best model counts. The money is divided over the models in the best fixed way. A task has 5 stages, time has no limit, and reading a result is free. All values are exact for the model. The table shows the share of stages passed on MATH with 30 attempts:

| Overlap `ρ` | 0 | 0.5 | 0.7 | 0.86 (measured) |
|---|---|---|---|---|
| Sharing results | 0.62 | 0.49 | 0.45 | 0.42 |
| No sharing | 0.44 | 0.41 | 0.41 | 0.41 |
| Best single model | 0.41 | 0.41 | 0.41 | 0.41 |

Sharing results lets one model pass a stage where the other is stuck. With high overlap, both are stuck at the same stage, so the gain falls from 18 points to 1.4 points. On CodeContests with 300 attempts, it falls from 0.7 points to 0.1 points. The team that shares can also move money between the models during the task, so the gain includes this advantage.

### R or F: it depends on how the notes help

No data shows what the notes do. So the map covers a range of three effects: the pass chance, the extra reading cost, and more overlap. One stage, budgets of 1 to 1,000 attempts at level R, and continuous budgets:

![Best share level for each effect of the notes](figures/share-map.png)

- **If F makes most stages easier** (`β` falls), one level is almost always best at every budget.
- **If F also makes the models think more alike** (half of the missing overlap is added), F is best on small budgets and R on large ones. This region is small on MATH, but large on CodeContests, where diversity is worth more.
- **If F makes models less often stuck** (`α` rises), the order turns around: R is best on small budgets, and F on large ones.

We did not test notes that mislead the models, or an overlap that changes during the search.

So the budget alone does not decide what to share. The real test must measure three things for F: the mean pass chance, how often a model stays stuck, and the overlap.

### The planner's choice in tasks with several stages

With 5 stages, 10 rounds and whole attempts, on MATH. F increases the mean pass chance by 25% and costs 25% more per attempt:

![Points lost by always sharing at one level](figures/share-stages.png)

- With fewer than about 6 attempts, the planner chooses R, because the extra cost of F takes away a full attempt. With more money it chooses F, if stage 1 passes at once. After failures, less money is left, and it can choose R again.
- From 14 attempts, "always F" loses less than 0.1 points.
- In the 18 cases that we tested, the choice of level for each budget matters more than changes of level inside a task. One level for every budget loses up to 1.6 points (F) or 15 points (R) on MATH. With the better level for each budget, a change of level inside the task adds at most 0.6 points. On CodeContests all these numbers are below 0.4 points, because the team passes only 1% to 5% of the stages.

### H4 holds only in part

The best level changes with the budget in 7% to 40% of each map with one of the two last effects, and in 0% to 4% with the first one. These shares describe our grid of gains and costs, not how often a change happens in practice. The direction can be F first or R first.

## Item 7: is exact planning worth it?

The numbers come from `scripts/compare_policies.py`. It draws 100 random teams of three models. An attempt costs 2 to 4 units, and a task has 5 stages. All policies know the team. All scores are exact, up to rounding below 0.00001 points.

**The random teams.** Each team has one task value of `α` from 0.03 to 1.6, and each model multiplies it by 0.8 to 1.25. `β` is from 0.15 to 5, and `ρ` from 0.65 to 0.95. This covers the [ranges of the public data](#item-2-skills-and-overlap-on-public-data), but not its combinations, because we draw the values independently. The effect of F is a guess, because no data shows it. F multiplies the mean pass chance by 1 to 1.5 (the "gain", with a limit of 98% for the mean), costs 0 to 2 units for reading, and adds up to half of the missing overlap.

This table shows the points (of the share of stages passed) that each policy loses to the exact planner, with 95% intervals over the teams:

| Policy | Budget 8 | 16 | 32 | 48 |
|---|---|---|---|---|
| **5 rounds** | | | | |
| Simple rule | 0.2 (0.1–0.3) | 1.7 (1.1–2.5) | 3.4 (2.5–4.5) | 3.1 (2.2–4.1) |
| Simple rule, the planner chooses R or F | 0.1 (0.0–0.1) | 0.7 (0.4–1.0) | 1.1 (0.9–1.4) | 0.9 (0.7–1.0) |
| Best single model, planned exactly | 0.2 (0.1–0.4) | 0.6 (0.4–0.9) | 0.6 (0.5–0.8) | 0.7 (0.5–0.9) |
| Equal turns | 6.0 (4.8–7.3) | 9.6 (7.7–11.5) | 9.5 (7.7–11.5) | 8.3 (6.8–10.0) |
| **10 rounds** | | | | |
| Simple rule | 0.2 (0.1–0.3) | 1.0 (0.6–1.5) | 2.4 (1.6–3.3) | 3.0 (2.2–3.8) |
| Simple rule, the planner chooses R or F | 0.1 (0.0–0.1) | 0.1 (0.1–0.2) | 0.2 (0.2–0.3) | 0.7 (0.5–1.0) |
| Best single model, planned exactly | 0.2 (0.1–0.4) | 0.6 (0.4–0.8) | 0.7 (0.6–1.0) | 0.8 (0.6–1.1) |
| Equal turns | 6.0 (4.8–7.3) | 9.7 (7.8–11.7) | 9.1 (7.4–11.0) | 7.9 (6.5–9.4) |

- **A team of copies of one model** is the same as one model with parallel attempts, if the copies have the same hidden pass chance at each stage. This is the case in our model. So "best single model" stands for both, and it can use any number of attempts in a round. The other policies choose 0, 1, 2, 3, 4, 6 or 8 attempts per model.
- **No sharing** loses 1.5 to 5.3 points. This is not the value of sharing alone: that team has no time limit, a fixed division of the money, and no notes. [Item 6](#sharing-results-is-worth-little-when-the-overlap-is-high) isolates the value of sharing.

![Points lost to the exact planner](figures/planning-gain.png)

### H5 holds on average, mostly because of notes that help but cost money

This table shows the points lost to the planner, for budgets of 32 and 48:

| Random teams with | Number of teams | Simple rule | Best single model |
|---|---|---|---|
| All | 100 | 3.0 | 0.7 |
| Gain of F below 1.1, reading is free | 14 | 0.5 | 0.7 |
| Gain of F below 1.1, reading costs money | 9 | 0.7 | 0.8 |
| Gain of F from 1.1, reading is free | 23 | 1.2 | 0.7 |
| **Gain of F from 1.1, reading costs money** | 54 | 4.7 | 0.8 |
| Mean `α` of the team below 0.1 | 21 | 0.3 | 0.5 |
| Mean `α` from 0.1 to 0.4 | 40 | 2.9 | 1.1 |
| Mean `α` from 0.4 | 39 | 4.5 | 0.4 |

In this table the groups contain different teams. So we also fixed the gain of F and the reading cost, with a budget of 32. The rows for the MATH models use the fitted skills and overlap of the three cheap models, and a price of 3. The table shows the points that the simple rule loses:

| Teams | Units for reading | Gain of F: 1 (no help) | 1.1 | 1.25 | 1.5 |
|---|---|---|---|---|---|
| The same 50 random teams | 0 | 0.5 | 0.6 | 0.7 | 1.0 |
|  | 1 | 0.5 | 1.4 | 4.7 | 2.6 |
|  | 2 | 0.5 | 0.8 | 3.7 | 8.1 |
| MATH models | 0 | 0.0 | 0.0 | 0.0 | 0.1 |
|  | 1 | 0.0 | 0.2 | 1.6 | 0.2 |
|  | 2 | 0.0 | 0.1 | 0.5 | 2.9 |

With the CodeContests models, the loss is 0.0 in every case: 10 attempts pass almost no stage, so there is nothing to plan.

- **On the random teams, the planner gains 2.4 to 3.4 points on average** for budgets of 32 and 48. With a budget of 16 it gains 1.7 points with 5 rounds, and just less than 1 point with 10 rounds. So H5 holds on average for these teams.
- **The gain is largest if the notes help and cost money to read:** 2.6 to 8.1 points for a gain of 1.25 or 1.5. If reading is free, it is only 0.5 to 1.0 points, and if the notes do not help, it is 0.5 points.
- **About three quarters of the gain comes from one decision: R or F.** The simple rule compares one attempt at each level. If F helps but costs more, R can give more pass chance per unit of money on the first attempt, although F is better for the full stage. If the planner makes only this choice, the simple rule loses at most 1.1 points. The rest of the gain comes from how the planner divides the money over stages and rounds.
- **The result depends on the skills too.** With the MATH models, H5 holds only for some combinations of gain and reading cost.
- A cheap repair compares the levels with the money for a full stage. It loses 0.5 to 1.2 points for budgets of 32 and 48. With a budget of 8 it is worse than the simple rule (0.5 against 0.2 points), because the money for a stage is then less than one attempt.

So the real test (item 10) must measure the gain of the notes and their reading cost for each model.

### Diversity is worth less than 1 point on average

The best single model with an exact plan loses only 0.2 to 0.8 points to the full team, on average over the 100 teams. Diversity helps most for teams with a mean `α` of 0.1 to 0.4 (1.1 points). With the measured overlap, a good plan for the best model is almost as good as a good plan for the full team. This agrees with [P5](proofs.md#p5-value-of-diversity): on large budgets, the team fails only `1 − ρ` less often.

A team that takes equal turns is the worst choice, because it spends money on weak models.

## Item 8: how fast can we learn an unknown team?

The numbers come from `scripts/learning_curves.py`. The teams are new random teams, as in [item 7](#item-7-is-exact-planning-worth-it). A task has 5 stages, 5 rounds and a budget of 24, which is about 8 attempts. The learner knows the prices and the reading cost. It must learn the skills, the overlap and the effect of F from the passes and failures. The tables show the points lost to the exact planner that knows the team, with 95% intervals over the teams. The differences compare the same teams.

### On a new team, PPO is better in the first 10 tasks, and then PSRL is better

| 96 new teams, tasks | 1–10 | 11–20 | 21–30 | 31–40 | 41–50 |
|---|---|---|---|---|---|
| PSRL | 6.5 (5.0–8.1) | 2.4 (1.9–2.8) | 1.8 (1.4–2.3) | 1.5 (1.2–1.8) | 1.2 (0.9–1.5) |
| PPO, trained on 776,000 simulated tasks with random teams | 4.1 (3.3–5.1) | 3.0 (2.3–3.7) | 2.6 (2.0–3.2) | 2.7 (2.0–3.4) | 2.8 (2.1–3.5) |
| Simple rule that knows the team | 2.4 (1.6–3.2) | 2.4 (1.6–3.2) | 2.4 (1.6–3.2) | 2.4 (1.6–3.2) | 2.4 (1.6–3.2) |
| PPO minus PSRL | −2.3 (−3.7 to −1.2) | +0.6 (+0.1 to +1.2) | +0.8 (+0.2 to +1.4) | +1.2 (+0.6 to +1.9) | +1.6 (+1.0 to +2.3) |

- **PPO is better at the start.** Its training covers many teams, so it plays well on average for an unknown team. PSRL plans for one random team from its posterior, and in the first tasks this team is often wrong.
- **PSRL continues to learn.** The loss of PPO does not fall after tasks 21–30. From tasks 21–30, PSRL also loses less on average than the simple rule that knows the team.
- More training on random teams helps little at the end: PPO loses 3.1 points over all 50 tasks after 396,078 simulated tasks, and 3.0 after 775,703. The table uses the last one.

![Learning curves](figures/learning.png)

### H6 holds: PSRL needs far fewer tasks with the new team

We also trained PPO from nothing on one new team, for 32 of the teams. Then we scored each method on the same teams and at the same task positions, 41–50. The number of training tasks is the mean over the teams.

| Method | Training tasks with the new team, before task 1 | Points lost in tasks 41–50 | Difference to PSRL |
|---|---|---|---|
| PSRL | 0 | 0.6 (0.4–0.9) | |
| PPO from nothing | 773 | 4.5 (2.9–6.4) | +3.9 (+2.4 to +5.8) |
| PPO from nothing | 3,821 | 3.4 (2.1–5.1) | +2.8 (+1.5 to +4.3) |
| PPO from nothing | 14,461 | 2.8 (1.7–4.0) | +2.2 (+1.2 to +3.4) |
| PPO from nothing | 55,937 | 1.6 (1.0–2.4) | +1.0 (+0.4 to +1.8) |
| PPO from nothing | 110,222 | 0.8 (0.4–1.4) | +0.2 (−0.3 to +0.8) |
| PPO, trained on random teams | 0 | 1.2 (0.5–2.1) | +0.6 (−0.0 to +1.4) |

- **PSRL loses 0.6 points in this window, after only 40 tasks with the team and no training.**
- **PPO from nothing was worse than PSRL at every tested size up to 55,937 training tasks.** The first tested size with a loss below 1 point in this window is 110,222.
- The curve of PPO is not smooth. In other windows it crosses 1 point earlier, or not in the tested range: with 55,937 training tasks it loses 0.9 points in tasks 11–20 and 31–40. PSRL first gets below 1 point in tasks 31–40. So we give no exact number of tasks that PPO needs.
- PPO with random teams needs no training with the new team, but 775,703 simulated tasks before. PSRL needs no training, but it plans again for each task. This takes about one second.

### On recorded attempts, PSRL has no clear lead

Here each stage is a random recorded problem of the public data, with the three cheap models. We made 32 runs for each benchmark, and the intervals are over these runs. The notes change nothing, but one attempt with F costs 4 units in place of 3. The learners know the cost, but not that the notes are useless.

| MATH, tasks | 1–10 | 11–20 | 21–30 | 31–40 | 41–50 |
|---|---|---|---|---|---|
| PSRL | 3.7 (3.3–4.2) | 3.1 (2.6–3.6) | 2.7 (2.3–3.1) | 2.4 (2.0–2.9) | 2.3 (1.8–2.7) |
| PPO, trained on 776,000 simulated tasks with random teams | 3.6 (3.3–4.0) | 3.0 (2.5–3.6) | 2.7 (2.2–3.2) | 2.6 (2.2–3.1) | 2.5 (2.0–3.0) |
| Simple rule that knows the team | 0.1 (0.1–0.1) | 0.1 (0.1–0.1) | 0.1 (0.1–0.1) | 0.1 (0.1–0.1) | 0.1 (0.1–0.1) |
| PPO minus PSRL | −0.1 (−0.7 to +0.5) | −0.1 (−0.8 to +0.7) | −0.0 (−0.7 to +0.8) | +0.2 (−0.5 to +1.0) | +0.2 (−0.5 to +1.0) |

- On MATH, the losses of the two learners are close, and no difference is clear with 32 runs.
- On CodeContests, PSRL loses 0.1 points and PPO 0.05 points less. All losses are small, because 8 attempts pass almost no stage.
- These data differ from the random teams in many ways: skills, prices, useless notes, and pass chances that do not follow our law. So we cannot say which of them removes the lead of PSRL.
- The simple rule that knows the team is almost optimal here, because F never helps. This agrees with item 7.

### What this means

- **PPO with random teams is best at the start, and PSRL is best later.** Over the first 20 tasks together, PPO is better by 0.9 points (0.2–1.6). The totals are equal at about task 40. Over all 50 tasks, PSRL is better by 0.4 points, but the interval (−0.1 to 0.9) includes zero.
- **Both learners still lose 1 to 3 points after 40 tasks.** On MATH, the simple rule with full knowledge of the team loses about 2 points less than either learner. We did not test what it costs to get this knowledge.

## Item 9: what works for a team of eight?

The numbers come from `scripts/large_team.py`. The rules, prices and tasks are those of [item 8](#item-8-how-fast-can-we-learn-an-unknown-team), but each team has 8 models. We use 48 new random teams. The exact plan is not possible for 8 models.

### If we know the team, a plan for its best three models was the best of four policies

This plan takes the three models that are best alone, and makes the exact plan for them. The other models do nothing. For smaller teams we can compare it with the exact plan for the full team: on 48 teams of 4 and 14 teams of 5 models, it loses at most 0.2 points.

| Policy that knows the team | Stages passed, % | Points lost to the plan for the best three |
|---|---|---|
| Plan for the best three | 51.5 (42.0–60.7) |  |
| Plan for the best one | 50.2 (40.7–59.5) | 1.3 (0.9–1.7) |
| Simple rule | 48.5 (39.4–57.4) | 3.0 (2.0–4.1) |
| Simple rule, stage shares | 49.7 (40.5–58.7) | 1.8 (1.3–2.3) |

- The best single model is only 1.3 points behind. A task pays for about 8 attempts over 5 stages, so there is little money to try many models.
- The simple rule was better than this plan on 3 of the 48 teams, by at most 0.8 points. So the plan is not always the optimum.

### If we do not know the team, PPO is better at the start, and PSRL later

We tried PSRL with two ways to plan, and PPO with two kinds of training. The table shows the points lost to the plan for the best three that knows the team:

| 48 new teams, tasks | 1–10 | 11–20 | 21–30 | 31–40 | 41–50 | All 50 |
|---|---|---|---|---|---|---|
| PSRL, plan for the best three | 11.8 (9.6–14.2) | 6.4 (4.9–8.0) | 4.1 (3.1–5.1) | 3.3 (2.5–4.3) | 2.5 (1.8–3.4) | 5.6 (4.6–6.7) |
| PSRL, simple rule | 11.2 (8.8–13.7) | 7.6 (5.8–9.6) | 6.3 (4.8–8.0) | 5.4 (4.1–6.8) | 5.1 (3.9–6.3) | 7.1 (5.6–8.8) |
| PPO, trained on teams of 8 | 8.5 (6.4–10.7) | 5.4 (4.0–6.9) | 5.2 (3.9–6.7) | 5.2 (3.8–6.7) | 5.1 (3.7–6.6) | 5.9 (4.4–7.4) |
| PPO, trained on teams of 3 | 10.2 (8.0–12.4) | 8.1 (6.0–10.6) | 6.5 (4.7–8.5) | 6.1 (4.3–8.0) | 5.8 (4.0–7.7) | 7.3 (5.5–9.3) |

The next table shows how much more the other methods lose than PSRL with the plan for the best three, on the same teams:

| Tasks | 1–10 | 11–20 | 21–30 | 31–40 | 41–50 | All 50 |
|---|---|---|---|---|---|---|
| PSRL, simple rule | −0.7 (−2.2 to +0.8) | +1.2 (−0.4 to +2.9) | +2.2 (+0.7 to +3.8) | +2.1 (+0.6 to +3.7) | +2.5 (+1.3 to +3.8) | +1.5 (+0.3 to +2.7) |
| PPO, trained on teams of 8 | −3.4 (−5.5 to −1.4) | −1.0 (−2.8 to +0.9) | +1.2 (−0.2 to +2.6) | +1.8 (+0.4 to +3.4) | +2.5 (+1.1 to +4.1) | +0.2 (−1.1 to +1.6) |
| PPO, trained on teams of 3 | −1.6 (−3.8 to +0.7) | +1.7 (−0.6 to +4.3) | +2.5 (+0.5 to +4.6) | +2.8 (+0.9 to +4.8) | +3.2 (+1.6 to +5.1) | +1.7 (−0.0 to +3.7) |

![Teams of eight models](figures/large-team.png)

- **PPO trained on teams of 8 is better in tasks 1–10. PSRL with the plan for the best three is better in tasks 31–50.** Between them, and over all 50 tasks together, no difference is clear.
- **For PSRL, the plan matters.** With the simple rule in place of the plan for the best three, it loses 1.5 points more over all 50 tasks.
- **PPO can play with a team size that it has not seen.** After training on teams of 3, it loses 0.7 points more in tasks 41–50 than after training on teams of 8. The interval (−1.6 to 3.0) includes zero, but it does not exclude a large difference.
- The training sizes are not equal: 787,406 simulated tasks with teams of 3 (160 updates), and 581,201 with teams of 8 (120 updates). So the difference between the two networks is not only an effect of the team size. We trained each network once, and the intervals do not include the variation between trainings.

### What this means

- **For a large team with a small budget, choose the best few models and make the exact plan for them.**
- **After 40 tasks, the best learner still loses 2.5 points to the same plan with full knowledge.** This is more than the 1.3 points that three models gain over one in the plan.
- The new teams come from the prior that PSRL uses. We did not test teams of 8 that do not follow it. For 3 models, PSRL had [no clear lead on recorded attempts](#on-recorded-attempts-psrl-has-no-clear-lead).
