# SWE results in simulation

What the simulated software projects say about the [assumptions H13 to H16](design.md#8-assumptions-to-test). All numbers come from [simulate_swe.py](../../scripts/simulate_swe.py). It writes them to the tables `swe_…` in `results/results.sqlite`.

One point is one percent of the full value of a project. The **objective** is the score minus the price of money and time, at most 5 points for each. An interval is a 95% interval over projects. All directors play the same projects.

## The room above the best fixed workflow

This check came before the training of the policy, on 1,000 projects that no other step uses. Each director has the best setting of its [tuning](plan.md#task-7-adaptive-heuristic-strong-model-and-the-check-of-the-room).

| Objective minus the best fixed workflow | `N` = 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| Broadcast | −0.1 ± 0.6 | −2.7 ± 0.8 | −3.4 ± 0.8 | −2.7 ± 0.9 | −2.2 ± 1.0 |
| Greedy | **5.3 ± 0.8** | **2.4 ± 1.0** | 1.5 ± 1.0 | **2.6 ± 1.0** | 0.8 ± 1.1 |
| Adaptive heuristic | 4.9 ± 0.7 | 1.9 ± 1.0 | **2.2 ± 1.0** | 2.1 ± 1.0 | **2.4 ± 1.1** |
| Informed heuristic (knows the workers) | 5.1 ± 0.7 | 2.2 ± 1.0 | 2.3 ± 1.0 | 3.2 ± 1.0 | 5.6 ± 1.1 |
| *Objective of the best fixed workflow* | *3.9* | *7.5* | *8.1* | *7.4* | *7.8* |

**Decision.** At `N` = 10, the adaptive and the informed heuristic are more than 2 points better than the best fixed workflow. So there is enough room, and the world [stays as it is](design.md#8-assumptions-to-test).

**What this shows:**

- **More workers do not help a fixed workflow.** From 5 to 20 workers, its objective stays between 7.4 and 8.1 points.
- **To know the workers is worth more in a large team.** The informed heuristic is 3.2 points better than the adaptive one at `N` = 20, and only 0.3 points at `N` = 3. This is the room for a policy that learns about its workers.
- **To wait for an upstream test seldom pays.** The tuned heuristics for 10 and 20 workers never wait, so they do not use T1. The deadline is too short for it. The best fixed workflows do wait, because they cannot repair a child in a different way.
- **The opponent of the policy** is the better one of the greedy and the adaptive director, by their objective on the tuning projects: greedy for `N` = 1, 3 and 5, adaptive for 10 and 20. The policy also starts from it.
