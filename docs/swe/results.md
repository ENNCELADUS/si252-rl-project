# SWE results in simulation

The numbers of the [design](design.md) for the software project. All of them come from [simulate_swe.py](../../scripts/simulate_swe.py). They are in the tables `swe_…` of `results/results.sqlite`.

A **point** is one percent of the full score. The **objective** is the score minus the price of the dollars and the hours. A **case** is a money limit with a value of an hour. An interval is a 95% interval over the projects.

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
