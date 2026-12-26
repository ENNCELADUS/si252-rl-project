# SWE results in simulation

What the simulated software projects say about the [assumptions H13 to H16](design.md#8-assumptions-to-test). All numbers come from [simulate_swe.py](../../scripts/simulate_swe.py), which writes them to the tables `swe_…` in `results/results.sqlite`. [plot_swe.py](../../scripts/plot_swe.py) draws the figures.

One point is one percent of the full value of a project. The **objective** is the score minus the price of money and time, at most 5 points for each. An interval is a 95% interval over projects. All directors play the same 1,000 projects, which no tuning and no training used. **RL** is the mean of two policies, from two separate trainings.

## Answers

| # | Assumption | Answer |
|---|---|---|
| **H13** | RL is better than the best fixed workflow for `N` = 10 and 20 | **Yes, for each seed.** 5.8 ± 0.6 and 6.0 ± 0.6 points for `N` = 10, 5.1 ± 0.6 and 5.9 ± 0.6 for `N` = 20 |
| **H14** | RL is better than the best heuristic for `N` = 10 and 20 | **Yes, for each seed.** 3.9 ± 0.6 and 4.0 ± 0.6 for `N` = 10, 3.2 ± 0.6 and 3.9 ± 0.6 for `N` = 20 |
| **H15** | The gain of RL over the best fixed workflow grows with `N` | **Yes, from 3 to 20 workers:** by 0.9 ± 0.7 and 1.7 ± 0.8 points. But it is largest at `N` = 10, and one worker already gives 5.1 points. |
| **H16** | Broadcast becomes worse when workers are added, and RL does not | **Half.** RL gains 2.2 ± 0.4 points from 3 to 20 workers. Broadcast does not fall: it gains 0.8 ± 0.5. |

**Against one strong model, the cheap team loses on score.** With 20 workers, RL has 19.7 points and the strong model has 27.6. The team pays 15 times less and needs two thirds of the time.

## Scaling

![Objective, score and gain of RL by team size](../figures/swe-scaling.png)

| Objective | `N` = 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| Broadcast | 3.4 | 4.3 | 4.2 | 4.6 | 5.1 |
| Best fixed workflow | 3.2 | 7.2 | 7.4 | 7.3 | 8.0 |
| Greedy | 8.7 | 9.4 | 9.6 | 9.6 | 8.4 |
| Adaptive heuristic | 8.7 | 9.3 | 9.3 | 9.3 | 10.0 |
| Informed heuristic (knows the workers) | 8.5 | 10.1 | 10.1 | 10.6 | 11.8 |
| **RL** | 8.4 | **11.4** | **12.3** | **13.2** | **13.5** |
| RL minus the best heuristic | −0.3 ± 0.3 | 2.0 ± 0.4 | 3.0 ± 0.5 | 4.0 ± 0.5 | 3.5 ± 0.5 |

- **The best heuristic** is the better one of greedy and adaptive on the tuning projects: greedy for 1 and 3 workers, adaptive for 5, 10 and 20. If we take the better one on the final projects, RL is still 2.7 ± 0.5 points better for `N` = 5 and 3.7 ± 0.5 for `N` = 10.
- **RL beats a heuristic that knows the workers.** So it does not only learn who is good. It also plans better.
- **With one worker, RL does not help.** It trained only with 3 to 20 workers, and there is no choice of a worker.
- **RL is better on all three measures than the best fixed workflow,** for each team size. With 10 workers, it has 3.3 ± 0.5 points more score, and uses $0.062 instead of $0.092 and 28 instead of 39 minutes.
- **More workers help RL most.** From 3 to 20 workers, RL gains 2.2 points, and the best fixed workflow 0.8.

**Why broadcast does not collapse.** T4 says that a workflow collapses if it integrates a module only after a round without a reported bug. The tuning avoids this. With 10 workers, 80% of the programs that broadcast integrates have a reported bug. With 20 workers, it writes and tests about 20 drafts, and has used all its money after one third of the time. This costs score: 13.4 points with 10 workers and 11.8 with 20, with the most money of all directors. Its distance to RL grows from 7.1 to 8.4 points.

## Against the strong model

| | Score | Money | Minutes |
|---|---|---|---|
| RL, 3 workers | 16.5 | $0.050 | 24 |
| RL, 10 workers | 19.3 | $0.062 | 28 |
| RL, 20 workers | 19.7 | $0.063 | 28 |
| One strong model | 27.6 | $0.94 | 43 |
| Three strong models | 34.5 | $2.91 | 42 |

With 20 workers, the two policies win 25% and 27% of the single projects against one strong model: at least the same score, with no more money and time. The best heuristic wins 17%, and the best fixed workflow 14%.

![Score of the RL team minus the strong model](../figures/swe-win-map.png)

**The map** gives the team more money, and gives all workers the same false alarms. Each number is the mean score of the team minus the score of the strong model. *Wins* means that the 95% interval is above 0, and that the team pays less and is faster.

- **Only one of the 36 cells is a win:** 20 workers with 8 times the money and 5% false alarms, by 2.0 ± 1.1 points. The team still pays $0.75 less.
- **Money, team size and few false alarms are all necessary.** With 3 workers, 8 times the money gives only 3 points more. With 30% false alarms, no team comes nearer than about 4 points.
- This agrees with T4. The team is always cheaper and faster, so only its first condition is missing: the quality of the modules. Money pays for more tests, and false alarms make tests worse.

## What the policy learned

![Which tier gets which job, for 10 workers](../figures/swe-jobs.png)

The figure shows seed 0. All numbers below are for 10 workers, first seed 0 and then seed 1.

| | RL, two seeds | Best heuristic | Best fixed workflow |
|---|---|---|---|
| Drafts for each project | 8.9, 11.0 | 10.4 | 9.2 |
| Unit tests | 11.1, 19.4 | 27.2 | 9.8 |
| Fixes | 3.6, 4.1 | 6.7 | 1.9 |
| Fixes by tiers 3 and 4 | 84%, 98% | 44% | 85% |
| Drafts by tier 1 | 61%, 81% | 74% | 0% |
| Posts that a fix reads | 1.1, 1.0 | 1.9 | 1.0 |
| Tokens before a compact | 19,600, 19,200 | 19,000 | 25,100 |
| Modules without a draft | 61%, 55% | 64% | 40% |

- **Cheap workers write, specialists test, strong workers repair.** RL keeps the cheap drafts of the heuristic, but gives the fixes to the better models. It also needs fewer tests and fewer fixes.
- **It finds the good testers.** We compare the tester that RL selects with the mean of its team, by the chance to find a bug minus the chance of a false alarm. With 20 workers, the difference rises from 4 to 7 percentage points and from 0 to 7 between the first and the last third of the deadline. For the heuristic, it stays between −2 and −1.
- **It reads one full post (T2).** For the middle of our ranges, T2 gives 1 or 2 full posts as the best number. RL reads 1, and the heuristic 2. Neither reads before a test, because this can copy the mistakes of others.
- **It compacts near the limit of T2.** The limit is about 17,000 tokens if one more job follows, and lower if more jobs follow.
- **To wait or not (T1) does not decide the result.** Seed 0 starts 52% of its drafts before all parents are integrated, and seed 1 only 6%. Both have the same objective. All tuned fixed workflows wait.
- **It leaves out more than half of the modules,** as the heuristic does. The budget is too small for all.

![All jobs of one project with 10 workers](../figures/swe-timeline.png)

One project with 10 workers, for seed 0. The numbers are modules. In this project, the gain of RL over the best fixed workflow is the median of all projects. RL starts five jobs at once, writes module 2 two times, and stops after 9 minutes. The fixed workflow waits 18 minutes for one slow draft and then writes the module again.

## When the world changes

![Gain of RL in other worlds, for 10 workers](../figures/swe-worlds.png)

**Above the line, the policies are not trained again,** but the baselines are tuned again for each world. Only for the failures of workers nobody is tuned again, because nobody knows that they can occur.

- RL stays better in all these worlds: by 3.4 to 6.0 points over the best fixed workflow, and by 2.9 to 4.0 points over the best heuristic.
- **Copied mistakes change nothing** for RL and the heuristics, because they do not read before a test.
- **A slow channel and failing workers cost RL most.** Its objective falls from 13.2 to 10.7 and 10.6. The best heuristic falls from 9.3 to 7.4 and 7.5.

**Below the line, we take one mechanism away,** tune the baselines again, and train seed 0 for 150 more updates in the new world. We compare these with 150 more updates in the usual world.

| World | RL minus the best fixed workflow | RL minus the best heuristic |
|---|---|---|
| Usual world | 5.5 ± 0.5 | 3.6 ± 0.5 |
| No messages | 4.4 ± 0.5 | **1.5 ± 0.5** |
| No ripple to the children | 4.3 ± 0.6 | 3.6 ± 0.6 |
| Only one draft for each module | 4.5 ± 0.5 | 3.2 ± 0.5 |
| Contexts never get long | **7.3 ± 0.7** | **5.4 ± 0.7** |

- **Messages give RL more than half of its gain over the heuristic.** Without messages, RL loses 1.2 points. The heuristic gains 0.8 points: the way it uses messages is not worth their price.
- **Long contexts take room away from RL.** Without them, all directors are better, and RL gains most.
- The ripple and the second draft matter less.

## Training

![Objective on the tuning projects during the training](../figures/swe-training.png)

Both policies start from a copy of the best heuristic. The copy is worse than the heuristic itself, and is better than it after about 100 updates. At `N` = 3, the curves are almost flat after 400 updates. At `N` = 20, they still rise a little at 600.

**Without the copied start, PPO learns to do nothing.** Random orders give −1.2 points. To deliver at once gives 0, and this is better. After 40 updates, the policy always delivers at once and tries nothing else, so it cannot learn more. At update 300, it has 0.0 points for 3, 10 and 20 workers. The policies with the copied start have 11.2 and 10.5, 12.1 and 13.6, and 12.2 and 13.1.

**How the runs were made**

- Each policy has 600 updates. The run without the start has the learning rates of 600 updates, and stopped at 300.
- Seed 0 copied the heuristic before a small correction of the price that it expects for a fix, and seed 1 after it. All baselines were tuned again after the correction.
- In the world without the ripple, the belief filter still expects the usual ripple. This is the same for all directors.
- The win map uses the settings and the policies of the usual world.

## The room above the best fixed workflow

This check decided if the training could start. It uses 1,000 other projects.

| Objective minus the best fixed workflow | `N` = 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| Broadcast | −0.1 ± 0.6 | −2.6 ± 0.8 | −3.4 ± 0.8 | −2.7 ± 0.9 | −2.2 ± 1.0 |
| Greedy | 5.1 ± 0.8 | 2.0 ± 1.0 | 1.8 ± 1.0 | 2.3 ± 1.0 | 0.6 ± 1.1 |
| Adaptive heuristic | 5.3 ± 0.8 | 2.2 ± 1.0 | 0.9 ± 1.0 | 2.5 ± 1.0 | 3.0 ± 1.1 |
| Informed heuristic | 4.9 ± 0.8 | 2.9 ± 0.9 | 2.6 ± 1.0 | 3.1 ± 1.0 | 4.6 ± 1.2 |

**Decision.** At `N` = 10, the adaptive and the informed heuristic are more than 2 points better than the best fixed workflow. So there is enough room, and the world [stays as it is](design.md#8-assumptions-to-test). Before the correction of the heuristic, the two numbers were 2.1 and 3.2, and the decision was the same.
