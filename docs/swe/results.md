# SWE results in simulation

What the simulation of the [design](design.md) says about many small models and one strong model on the same software project. All numbers come from [simulate_swe.py](../../scripts/simulate_swe.py), and no real model took part. They are in the tables `swe_…` of `results/results.sqlite`.

A **point** is one percent of the full score. The **objective** is the score minus the price of the dollars and the hours. A **case** is a money limit ($8, $20, $50 or $150) with a value of an hour (1, 5 or 15 points). **RL** is the mean of the two trained policies, if no seed is named. An interval is a 95% interval over 1,000 projects. It does not contain the noise of the training. The two seeds show this noise.

## Short answers

| # | Question | Answer | Seed 0 | Seed 1 |
|---|---|---|---|---|
| **H13** | Is RL better than the best fixed workflow? | **Yes.** 10 small models, objective | +6.7 ± 0.4 | +5.7 ± 0.3 |
| | | 20 small models, objective | +7.7 ± 0.4 | +6.9 ± 0.4 |
| **H14** | Is RL better than the best heuristic? | **Yes.** 10 small models, objective | +2.8 ± 0.2 | +1.9 ± 0.2 |
| | | 20 small models, objective | +2.7 ± 0.2 | +1.9 ± 0.2 |
| **H15** | Does RL use a large team? | **Yes.** 10 small models minus 3, objective | +3.5 ± 0.3 | +3.1 ± 0.2 |
| | | Loss with only 3 of the 10 workers, $8 and 1 point | 4.3 ± 0.6 | 4.2 ± 0.6 |
| | | The same, $50 and 5 points | 3.0 ± 0.5 | 2.2 ± 0.5 |
| **H16** | With $8 and 1 point for an hour, do 10 small models get a higher score than one Fable? | **Yes.** Score | +9.5 ± 0.9 | +8.7 ± 0.9 |
| **H17** | Does one policy use the value of time? | **Yes.** Hours of 10 small models at 1, 5 and 15 points | 4.28, 0.95, 0.24 | 4.47, 0.76, 0.22 |

**Where RL or the team does not win:**

- **With more money, one Fable is better.** Above $20, it has the higher score in each case. As a mean over the 12 cases, its objective is 2.1 ± 0.4 points higher than the one of ten small models, and 0.6 ± 0.5 higher than the one of twenty.
- **One small model gains nothing from RL:** −0.1 ± 0.1 points against the best heuristic. There is nobody to direct.
- **One Fable gains little from RL:** 0.4 ± 0.2 points. RL is better in 6 of 12 cases, all with $20 or more and 1 or 5 points for an hour. With $8, it is worse.
- **RL does not find the good testers.** The testers that it selects are as good as the other free ones of the same tier.

## Score, dollars and hours

![Score against dollars for each value of an hour](../figures/swe-frontier.png)

The two sides buy different things. The small models are cheap and slow: with $20 or more and 1 point for an hour, ten of them stop at about $9 and 5 hours, although they have more money. Fable is fast and expensive: it uses $19 to $39 and 1.5 to 3 hours.

| $8, 1 point for an hour | Score | Dollars | Hours | Objective |
|---|---|---|---|---|
| 3 small models, RL | 19.8 | 3.43 | 3.3 | 16.2 |
| 10 small models, RL | 24.4 | 5.99 | 3.4 | 20.5 |
| 20 small models, RL | 24.7 | 7.40 | 2.8 | 21.2 |
| 1 Fable, greedy | 15.3 | 6.37 | 0.5 | 14.2 |

So the team wins in score, and it loses in time. With 5 points for an hour, ten small models are still 2.1 ± 0.7 points better in score with $8, and the objective is 0.8 ± 0.6 better.

## Where the team wins

![Win map: small models with RL against one Fable](../figures/swe-win-map.png)

*Fable* is the better one of its best tuned director and the RL policy, selected on the tuning projects.

- **The border is between $8 and $20.** With 1 point for an hour, ten small models and Fable have the same score at $20 (−0.2 ± 0.8). Twenty small models are still 2.3 ± 0.9 points better there.
- **Small models never use much money.** A limit above $20 changes little for them. Fable uses $19 to $39 if it can.
- **If time is expensive, the score of the team falls, but its costs fall too.** At 15 points for an hour, twenty small models have the same objective as Fable with $20 or more, and 1.5 ± 0.5 points more with $8.
- **Without RL, the win is smaller.** With $8 and 1 point for an hour, the best baseline of ten small models is 6.3 ± 0.8 points better than Fable in score. With 5 points for an hour, it loses.
- **Three Fables** with their best baseline have a higher objective than twenty small models with RL in 9 of 12 cases. The small models are better with $8 at 1 and 5 points for an hour, and with $20 at 1 point.

## Team size

![Objective and score for each team size and director](../figures/swe-scaling.png)

| Mean objective over the 12 cases | 1 | 3 | 5 | 10 | 20 | 1 Fable | 3 Fables |
|---|---|---|---|---|---|---|---|
| **RL** | 7.4 | 11.1 | 12.6 | 14.4 | 15.9 | 16.4 | – |
| Greedy | 7.3 | 9.2 | 10.4 | 12.1 | 13.6 | 15.9 | 18.2 |
| Adaptive | 7.4 | 9.0 | 9.0 | 11.2 | 12.4 | 15.8 | 17.5 |
| Best fixed workflow | 3.9 | 6.9 | 7.1 | 8.2 | 8.6 | 9.8 | 14.1 |
| Broadcast | 3.9 | 6.2 | 6.4 | 7.3 | 7.4 | – | – |

Each step to a larger team helps RL, but each new worker helps less. A fixed workflow gets almost nothing from more than ten workers. For ten and for twenty small models, RL is better than the best heuristic in each of the 12 cases, with each seed.

## How RL uses ten workers

![Jobs by tier and place, and the value of workers and choice](../figures/swe-use.png)

- **It gives each tier its own work.** The best tier does 91% of the fixes and 2% of the unit tests with $8, and 86% and 2% with $50. The best heuristic gives it 55% and 17%, and 50% and 17%.
- **It tests much more, and with cheap models.** With $8, it orders 95 unit tests for each project, and the heuristic 55. With $50 and 5 points for an hour, 24 and 10. It almost never orders an integration test: less than one for each project, and the heuristic 5 to 11.
- **It keeps the workers busy.** 8.0 of 10 work at the same time with $8, and 9.4 with $50. The heuristic has 8.2 and 8.4.
- **The job matters more than the worker.** If the policy selects the job, and a random free worker does it, RL loses only 0.7 ± 0.4 points with $8 and 0.5 ± 0.3 with $50. Almost all workers are busy, so there is often only one free worker.

![One project as a time chart](../figures/swe-timeline.png)

## Does the gain stay when the world changes?

![RL and the best heuristic in five other worlds](../figures/swe-checks.png)

Ten small models. The heuristics are tuned again in each world, except for the failures. RL is not trained again. The table shows RL minus the best heuristic, in points of the objective.

| World | $8, 1 point | $50, 5 points |
|---|---|---|
| The usual one | 2.4 ± 0.5 | 2.3 ± 0.4 |
| Channel 10 times slower | 0.9 ± 0.5 | 1.6 ± 0.4 |
| Posts lose more details | 2.4 ± 0.5 | 1.9 ± 0.4 |
| No messages | 0.9 ± 0.5 | 1.2 ± 0.4 |
| Contexts never get long | 2.6 ± 0.6 | 3.3 ± 0.5 |
| Workers fail after 30 minutes | 2.0 ± 0.5 | 1.0 ± 0.4 |

- **RL stays ahead in all worlds as a mean of the seeds.** With $8, one seed has no clear gain if the channel is slow (seed 0: 0.3 ± 0.6) and if there are no messages (seed 1: 0.1 ± 0.6).
- **Messages are worth more to RL.** Without them, RL loses 2.7 ± 0.4 points with $8, and the best heuristic 1.2 ± 0.5.
- **Long contexts cost a lot.** If contexts never get long, RL gains 3.4 ± 0.5 points with $8 and 2.1 ± 0.4 with $50.

## Room for a better director

We tuned each director for each team in each case. Then all directors played 1,000 new projects. The table shows the mean objective over the 12 cases.

| Team | Best fixed workflow | Broadcast | Greedy | Adaptive | Informed |
|---|---|---|---|---|---|
| 1 small model | 4.4 | 4.4 | 8.1 | 8.0 | 8.2 |
| 3 small models | 7.1 | 6.7 | 9.6 | 9.4 | 10.4 |
| 5 small models | 7.7 | 6.8 | 10.9 | 9.6 | 11.2 |
| 10 small models | 8.6 | 7.6 | 12.7 | 11.5 | 13.5 |
| 20 small models | 9.0 | 7.7 | 14.1 | 12.9 | 15.2 |
| 1 Fable | 10.7 | – | 16.7 | 16.5 | – |
| 3 Fables | 14.0 | – | 19.3 | 18.4 | – |

**The world stays as it is.** With ten small models, the adaptive heuristic is 2.9 ± 0.4 points better than the best fixed workflow, and the informed one 4.9 ± 0.5. The [design](design.md#8-assumptions-to-test) changes the world only if both are below 2.

**The simple greedy rule is the strongest opponent.** Its mean is higher than the one of the adaptive heuristic for each team. Each case of H14 uses the better one of the two on the tuning projects.

**The highest value of an hour stays 15 points.** In the tuning at 15 points, the best baseline starts no job in 0% of the projects with ten small models, and in 6 to 9% with one Fable. The limit is 10%. One small model starts no job in 23 to 37% of them: it is too slow for this price.

**The guard cuts almost nothing.** The worst case is 0.7% of the projects, and the limit is 1%.

**Wider grids.** 723 tuned values were at an edge of their grid. For 39 of them, one step past the edge helped on 2,048 new projects. For 19 of these, it helped again on 2,048 other projects: the fixed workflow and broadcast want to stop after 0.1 hours if time is expensive, and the informed heuristic with one worker gives a draft its full worth. We tuned these directors and teams again with wider grids, and no step helps after that. No value of the greedy or the adaptive heuristic for a trained team passed both tests, so the policies did not need a new training.

**The tuning is a random search, and it has noise.** The second tuning changed the objective of a fixed workflow by −1.4 to +3.5 points in single cases, and by less than a point in most of them. The largest change is for three Fables with $150.

## Training

![Objective during the training](../figures/swe-training.png)

One policy directs all small teams and one Fable, for all limits and all values of an hour. First it copies the better heuristic of each case, and then PPO improves it with 600 updates. Seed 0 is about one point better than seed 1 for ten small models.

A policy can give the most likely order, or an order by chance. On the tuning projects, both are equal (13.2 points as a mean). We use orders by chance, which are 0.03 points better.

## How the runs were made

- Tuning, room, training and results use different projects. We selected nothing on the 1,000 projects for the results. Each director plays them 4 times.
- No director uses more than the money limit. The guard cuts at most 0.6% of the projects in a case.
- Three grids grew after the first tuning, and we tuned only the directors and teams that this helped. A tuning of everything from the start draws from the wider grids, so single settings can differ from the ones in `swe_tuned`.
- The [README](../../README.md#simulation) has the commands. All parts add up to about 40 hours for one process on an NVIDIA RTX 4060, and we ran two side by side.
