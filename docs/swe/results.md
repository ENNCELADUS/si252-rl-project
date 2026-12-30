# SWE results in simulation

What the simulation of the [design](design.md) says about many small models and one strong model on the same software project. All numbers come from [simulate_swe.py](../../scripts/simulate_swe.py), and no real model took part. They are in the tables `swe_…` of `results/results.sqlite`, except for the counts and changes of earlier tuning rounds under [Room for a better director](#room-for-a-better-director).

A **point** is one percent of the full score. The **objective** is the score minus the price of the dollars and the hours. A **case** is a money limit ($8, $20, $50 or $150) with a value of an hour (1, 5 or 15 points). **RL** is the mean of the two trained policies, if no seed is named. An interval is a 95% interval over 1,000 projects. It does not contain the noise of the training. The two seeds show this noise.

## Short answers

| # | Question | Answer | Seed 0 | Seed 1 |
|---|---|---|---|---|
| **H13** | Is RL better than the best fixed workflow? | **Yes.** 10 small models, objective | +7.0 ± 0.4 | +6.1 ± 0.4 |
| | | 20 small models, objective | +7.2 ± 0.4 | +6.4 ± 0.4 |
| **H14** | Is RL better than the best heuristic? | **Yes.** 10 small models, objective | +2.6 ± 0.2 | +1.6 ± 0.2 |
| | | 20 small models, objective | +2.4 ± 0.2 | +1.6 ± 0.2 |
| **H15** | Does RL use a large team? | **Yes.** 10 small models minus 3, objective | +3.5 ± 0.3 | +3.1 ± 0.2 |
| | | Loss with only 3 of the 10 workers, $8 and 1 point | 4.3 ± 0.6 | 4.2 ± 0.6 |
| | | The same, $50 and 5 points | 3.0 ± 0.5 | 2.2 ± 0.5 |
| **H16** | With $8 and 1 point for an hour, do 10 small models get a higher score than one Fable? | **Yes.** Score | +9.5 ± 0.9 | +8.7 ± 0.9 |
| **H17** | Does one policy use the value of time? | **Yes.** Hours of 10 small models at 1, 5 and 15 points | 4.28, 0.95, 0.24 | 4.47, 0.76, 0.22 |

The loss with only 3 of the 10 workers is not a second proof of H15. The policy then sees the same as in a team of 3, so it is the same comparison with other random draws.

**Where RL or the team does not win:**

- **If time is expensive, Fable has the higher score also with $8.** At 15 points for an hour, ten small models are 1.4 ± 0.5 (seed 0) and 1.8 ± 0.5 (seed 1) points worse in score. Twenty have about the same score as Fable.
- **With more money, one Fable is better.** Above $20, it has the higher score in each case. At $20, only twenty small models at 1 point for an hour still have a higher score. As a mean over the 12 cases, its objective is 2.1 ± 0.4 points higher than the one of ten small models, and 0.6 ± 0.5 higher than the one of twenty.
- **One small model gains nothing from RL:** −0.1 ± 0.2 points against the best heuristic. There is nobody to direct.
- **One Fable gains little from RL:** 0.3 ± 0.2 points. RL is clearly better in 5 of 12 cases, all with $20 or more and 1 or 5 points for an hour. With $8, it is worse.
- **RL does not find the good testers.** The testers that it selects are as good as the other free ones of the same tier.

## Score, dollars and hours

![Score against dollars for each value of an hour](../figures/swe-frontier.png)

The two sides buy different things. The small models are cheap and slow: with $20 or more and 1 point for an hour, ten of them stop at about $9 and 5 hours, although they have more money. Fable is fast and expensive: in the same cases it uses $19 to $34 and 1.5 to 2.7 hours.

| $8, 1 point for an hour | Score | Dollars | Hours | Objective |
|---|---|---|---|---|
| 3 small models, RL | 19.8 | 3.43 | 3.3 | 16.2 |
| 10 small models, RL | 24.4 | 5.99 | 3.4 | 20.5 |
| 20 small models, RL | 24.7 | 7.40 | 2.8 | 21.2 |
| 1 Fable, greedy | 15.4 | 6.49 | 0.5 | 14.2 |

So the team wins in score, and it loses in time. With 5 points for an hour, ten small models are still 2.3 ± 0.7 points better in score with $8, and the objective is 1.0 ± 0.6 better.

## Where the team wins

![Win map: small models with RL against one Fable](../figures/swe-win-map.png)

*Fable* is the better one of its best tuned director and the RL policy, selected on the tuning projects.

- **At 1 point for an hour, the border is near $20.** There, ten small models and Fable have the same score (−0.2 ± 0.8), and twenty small models are still 2.3 ± 0.9 points better. At 5 points, the border is between $8 and $20. At 15 points, ten small models never have the higher score.
- **Small models never use much money.** A limit above $20 changes little for them. With $20 or more, Fable uses $19 to $34 at 1 point for an hour, $15 to $22 at 5 points, and $9 to $10 at 15 points.
- **If time is expensive, the score of the team falls, but its costs fall too.** At 15 points for an hour, twenty small models have about the same objective as Fable with $20 or more (0.4 to 0.6 points better, ± 0.5), and 1.5 ± 0.5 points more with $8.
- **Without RL, the win is smaller.** With $8 and 1 point for an hour, the best baseline of ten small models is 6.1 ± 0.8 points better than Fable in score. In all other cases, it loses.
- **Three Fables** with their best baseline have a higher objective than twenty small models with RL in 9 of 12 cases. The small models are better with $8 at 1 and 5 points for an hour, and with $20 at 1 point.

## Team size

![Objective and score for each team size and director](../figures/swe-scaling.png)

| Mean objective over the 12 cases | 1 | 3 | 5 | 10 | 20 | 1 Fable | 3 Fables |
|---|---|---|---|---|---|---|---|
| **RL** | 7.4 | 11.1 | 12.6 | 14.4 | 15.9 | 16.4 | – |
| Greedy | 7.5 | 9.6 | 10.7 | 12.3 | 13.9 | 16.1 | 18.3 |
| Adaptive | 7.4 | 9.1 | 9.4 | 12.1 | 13.0 | 15.8 | 17.5 |
| Best fixed workflow | 4.0 | 6.9 | 7.2 | 7.8 | 9.1 | 10.0 | 14.1 |
| Broadcast | 3.9 | 6.2 | 6.4 | 6.9 | 7.8 | – | – |

Each step to a larger team helps RL, but each new worker helps less. A fixed workflow gets much less from a larger team: 5 points from 1 to 20 workers, and RL 8.5. For ten and for twenty small models, RL is better than the best heuristic in each of the 12 cases, with each seed.

## How RL uses ten workers

![Jobs by tier and place, and the value of workers and choice](../figures/swe-use.png)

- **It gives each tier its own work.** The best tier does 91% of the fixes and 2% of the unit tests with $8, and 86% and 2% with $50. The best heuristic gives it 55% and 16%, and 57% and 19%.
- **It tests much more, and with cheap models.** With $8, it orders 95 unit tests for each project, and the heuristic 53. With $50 and 5 points for an hour, 24 and 10. It almost never orders an integration test: less than one for each project, and the heuristic 5 to 6.
- **The two seeds use the workers in different ways.** With $8, seed 0 has 9.4 of 10 workers at work at the same time, and seed 1 only 6.5. The heuristic has 7.9. With $50, the seeds have 9.8 and 9.0, and the heuristic 8.7.
- **The choice of the worker matters only if workers are free.** We let the policy select the job, and a random free worker does it. With $8, seed 0 loses nothing (−0.1 ± 0.6 points), because almost all its workers are busy. Seed 1 loses 1.6 ± 0.6. With $50, they lose 0.2 ± 0.4 and 0.7 ± 0.4.

![One project as a time chart](../figures/swe-timeline.png)

## Does the gain stay when the world changes?

![RL and the best heuristic in five other worlds](../figures/swe-checks.png)

Ten small models. The heuristics are tuned again in each world, except for the failures. RL is not trained again. The table shows RL minus the best heuristic, in points of the objective.

| World | $8, 1 point | $50, 5 points |
|---|---|---|
| The usual one | 2.4 ± 0.5 | 2.2 ± 0.4 |
| Channel 10 times slower | 0.9 ± 0.5 | 1.6 ± 0.4 |
| Posts lose more details | 2.4 ± 0.5 | 1.9 ± 0.4 |
| No messages | 0.9 ± 0.5 | 1.2 ± 0.4 |
| Contexts never get long | 2.6 ± 0.6 | 3.3 ± 0.5 |
| Workers fail after 30 minutes | 1.6 ± 0.5 | 0.9 ± 0.4 |

- **RL stays ahead in all worlds as a mean of the seeds.** With $8, one seed has no clear gain if the channel is slow (seed 0: 0.3 ± 0.6) and if there are no messages (seed 1: 0.1 ± 0.6).
- **Messages are worth more to RL.** Without them, RL loses 2.7 ± 0.4 points with $8, and the best heuristic 1.2 ± 0.5.
- **Long contexts cost a lot.** If contexts never get long, RL gains 3.4 ± 0.5 points with $8 and 2.1 ± 0.4 with $50.

## Room for a better director

We tuned each director for each team in each case. Then all directors played 1,000 new projects. The table shows the mean objective over the 12 cases.

| Team | Best fixed workflow | Broadcast | Greedy | Adaptive | Informed |
|---|---|---|---|---|---|
| 1 small model | 4.4 | 4.3 | 8.3 | 8.2 | 8.5 |
| 3 small models | 7.2 | 6.6 | 10.2 | 9.3 | 10.5 |
| 5 small models | 7.7 | 6.7 | 11.2 | 10.0 | 11.4 |
| 10 small models | 8.2 | 7.1 | 12.7 | 12.4 | 14.2 |
| 20 small models | 9.9 | 8.4 | 14.2 | 13.5 | 15.5 |
| 1 Fable | 10.8 | – | 16.9 | 16.5 | – |
| 3 Fables | 14.7 | – | 19.5 | 18.2 | – |

**The world stays as it is.** With ten small models, the adaptive heuristic is 4.2 ± 0.5 points better than the best fixed workflow, and the informed one 6.0 ± 0.5. The [design](design.md#8-assumptions-to-test) changes the world only if both are below 2.

**The simple greedy rule is the strongest opponent.** Its mean is higher than the one of the adaptive heuristic for each team. Each case of H14 uses the better one of the two on the tuning projects.

**The highest value of an hour stays 15 points.** In the tuning at 15 points, the best baseline starts no job in 0% of the projects with ten small models, and in 9% with one Fable. The limit is 10%. One small model starts no job in 31% of them: it is too slow for this price. RL does the same on the final projects: no job in 26 to 28% with one small model, and in 12 to 13% with three.

**The guard cuts almost nothing.** The worst case is 0.3% of the projects, and the limit is 1%.

**Wider grids.** A grid grows if one step past its edge helps on 2,048 new projects, and again on 2,048 other ones. We did this in two rounds:

- **First round:** 723 steps, 39 passed the first set and 19 both. The fixed workflow and broadcast want to stop after 0.1 hours if time is expensive. The informed heuristic with one worker gives a draft its full worth.
- **Second round,** with six more kinds of settings: only a third draft helped, for the fixed workflow and broadcast with 10 and 20 workers, in 15 cases.

After each round, we tuned these directors and teams again. In the last tuning, no step passed both sets (`swe_edges`). No value of the greedy or the adaptive heuristic for a trained team ever passed both, so the policies did not need a new training.

**Neighboring cases share their settings.** The tuning is a random search for each case alone, so a case could miss a good setting that the case with another limit found. As a last step, the cases with the same value of an hour compared their settings on the tuning projects.

**We added the second round and the sharing after we saw the first final results.** A review found that the baselines could be too weak. The final projects stayed the same, and no setting was selected on them. The policies did not change. For H14, the gain of RL became smaller: from 2.8 and 1.9 points to 2.6 and 1.6 with ten small models, and from 2.7 and 1.9 to 2.4 and 1.6 with twenty.

**The tuning still has noise.** The first new tuning changed the objective of a fixed workflow by −1.4 to +3.5 points in single cases. The second one made the fixed workflow for ten small models a little worse (from 8.2 to 7.8 points), although its grid was larger. So H13 is 0.3 to 0.4 points higher for this team than with the first settings (6.7 and 5.7).

## Training

![Objective during the training](../figures/swe-training.png)

One policy directs all small teams and one Fable, for all limits and all values of an hour. First it copies the better heuristic of each case, and then PPO improves it with 600 updates. Seed 0 is about one point better than seed 1 for ten small models.

A policy can give the most likely order, or an order by chance. On the tuning projects, both are equal (13.2 points as a mean). We use orders by chance, which are 0.04 points better.

## How the runs were made

- Tuning, room, training and results use different projects. We selected nothing on the 1,000 projects for the results. Each director plays them 4 times.
- No director uses more than the money limit. The guard cuts at most 0.1% of the projects in a case.
- Some grids grew after the first tuning, and we tuned only the directors and teams that this helped. A tuning of everything from the start draws from the wider grids, so single settings can differ from the ones in `swe_tuned`.
- The [README](../../README.md#simulation) has the commands. One pass through all parts takes a little more than 40 hours for one process on an NVIDIA RTX 4060, and we ran two side by side.
