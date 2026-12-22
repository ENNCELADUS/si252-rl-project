# Roadmap

What we test, and the work to do with its deliverables. Symbols and P1–P6 are defined in the [method](method.md).

The project has four parts. Theory and simulation are the main work. Public data gives realistic values. A small test on real models checks the predictions, with a hard cap of **$100** in API cost.

## Assumptions to test

| # | Assumption | Evidence that supports it | If it is false |
|---|---|---|---|
| **H1** | Pass chances vary widely between problems, as in a Beta distribution. | On public data, the Beta model predicts held-out attempts better than one constant pass chance and better than "able or never able" | Use the better model in the simulator |
| **H2** | With realistic overlap, there are budgets where the team wins. | The win/lose map has a team region at the `ρ` fitted on public data | The answer is that price and overlap make the team lose. We show how far it is from a win. |
| **H3** | How often a model gets stuck decides who wins on large budgets, not its average pass chance. | The map and P3 agree | We report what decides it |
| **H4** | The best share level changes with the budget. The direction is open. | The planner changes its choice between R and F as the budget grows, and the real test shows a change | One level is always better, and we report which |
| **H5** | Smart planning beats the simple rule by at least 1 percentage point of stages passed. | Simulation over many random teams | We recommend the simple rule, and PPO stays a small comparison |
| **H6** | PSRL needs fewer tasks than PPO to come near the exact planner. | Learning curves, with simulator episodes and new tasks reported separately | We report the better learner |
| **H7** | The fitted model predicts who wins on problems that it has not seen. | Predicted winners match the replayed winners in the real test | We report where the model is wrong |

## Work items

- [x] **1. Review the literature.**
  - Deliverable: literature review and the gap.
  - Settles: Is the question new?
  - Answer: the broad question is mostly known, but [four points are open](research-question.md#the-gap). See the [literature review](literature-review.md).
- [x] **2. Fit pass chances and overlap on public data.**
  - Deliverable: table of realistic ranges for `α`, `β` and `ρ`, fitted together. Plot of the model against held-out attempts, for one model and for joint failures of two models.
  - Settles: **H1**.
  - Answer: H1 holds. A Beta law predicts held-out attempts best, and `ρ` is about 0.7 to 0.95, also between companies. See the [results](results.md#item-2-skills-and-overlap-on-public-data).
- [x] **3. Prove P1–P6.**
  - Deliverable: proofs or citations, each with a numerical check.
  - Settles: When do price, diversity and sharing win?
  - Answer: all six hold, with [proofs](proofs.md) and numerical checks. The new result is in P5: with overlap, diversity multiplies the failure chance of the best single model by only `ρ` on large budgets.
- [x] **4. Build the simulator, the exact planner and the simple rule.**
  - Deliverable: tested code that agrees with P1–P5.
  - Settles: Is our math implemented correctly?
  - Answer: yes. The [planner and the simple rule](../src/cheap_teams/policies.py) agree with a direct search, with simulated tasks and with P1–P5 in the [tests](../tests/test_stages.py). Limits on attempts [can change who wins](method.md#exact-planner), so the maps must check them.
- [x] **5. Compute the win/lose maps over budget, overlap, price ratio and skill, inside the ranges of item 2.**
  - Deliverable: maps, with the range of public data marked.
  - Settles: **H2, H3**.
  - Answer: H2 and H3 hold. The team wins if one expensive attempt costs more than about 4 to 5 cheap ones on MATH, and about 15 to 40 on CodeContests. Under the Beta law, `α` decides on large budgets. See the [results](results.md#item-5-when-does-the-cheap-side-win).
- [x] **6. Compare no sharing, R, F and the planner's choice over budgets.**
  - Deliverable: map of the best share level.
  - Settles: **H4** in simulation.
  - Answer: H4 holds only in part. The direction depends on how the notes help, and at the measured overlap, sharing results is worth only 1.4 points on MATH. See the [results](results.md#item-6-what-should-the-team-share).
- [x] **7. Compare the exact planner with the simple rule, equal turns, the best single model, and a team of copies of one model.**
  - Deliverable: table of gains, and the cases where planning matters.
  - Settles: **H5**, and the value of diversity.
  - Answer: H5 holds on average for the random teams: exact planning gains 2 to 3 points over the simple rule, if the budget pays for about 10 attempts or more. Most of this is a better choice of R or F, when the notes help but cost money to read. The size depends on the effect of the notes, which item 10 must measure. Diversity is worth less than 1 point. See the [results](results.md#item-7-is-exact-planning-worth-it).
- [x] **8. Build PSRL and PPO for the small team.**
  - Deliverable: regret and learning curves against the exact planner.
  - Settles: **H6**.
  - Answer: H6 holds in the simulator. After 40 tasks with a new team, PSRL loses 0.6 points. On the same 32 teams and task positions, PPO from nothing was worse at every tested size up to 56,000 training tasks with that team. PPO trained on random teams is better in tasks 1–10, and PSRL in tasks 11–50. On recorded MATH attempts, no difference is clear. See the [results](results.md#item-8-how-fast-can-we-learn-an-unknown-team).
- [x] **9. Train PPO on random teams, and go to the large team, if H5 holds.**
  - Deliverable: results on teams it has not seen, and for `K = 8`.
  - Settles: Which method works when exact planning does not?
  - Answer: for 8 models that we know, the exact plan for the three that are best alone was the best of four policies. If the team is unknown, PPO trained on random teams of 8 is better in tasks 1–10, and PSRL with this plan is better in tasks 31–50. Over all 50 tasks, no difference is clear. See the [results](results.md#item-9-what-works-for-a-team-of-eight).
- [ ] **10. Run the small test on real models.**
  - Deliverable: recorded attempts, predicted and replayed winners, actual cost.
  - Settles: **H4, H7** in reality.
- [ ] **11. Write up.**
  - Deliverable: report, 10–20 slides, clean code that reproduces every figure.
  - Settles: The answer to the research question.

**Order.** Items 2, 3 and 4 can run in parallel. Items 5 to 8 need item 4, and use the ranges of item 2. Item 9 needs items 7 and 8. Item 10 needs items 2 and 4. The project is complete without items 9 and 10.

## Simulation

- **Baselines in every comparison:** the expensive model with retries, the best single cheap model, a team of copies of one cheap model, equal turns, and no sharing. The best single model and the team of copies show if *diversity* is the reason for a win.
- **Measures:** share of stages passed, share of finished tasks, money, and rounds. Report 95% intervals over simulated tasks and random teams.
- **Wrong-model test:** repeat the main maps when some tasks are harder than others at every stage, when models are able or never able, when each pair of models has its own overlap, and when a Gaussian copula replaces our overlap law. Report which conclusions change.

## Public data

- **Pass chances:** [repeated samples](https://huggingface.co/datasets/ScalingIntelligence/monkey_business) with up to 10,000 attempts per problem.
- **Overlap:** [results of many models](https://github.com/SWE-bench/experiments/tree/main/evaluation/verified) on the same coding problems. The review found an outcome overlap `ω` of about 0.6 to 0.76 between companies. This is [not `ρ`](method.md#task-and-models). The same model run twice gave 0.70 to 0.78, so `ρ` between companies can be close to 1. This data has one attempt per problem, so it cannot give `ρ` alone. The repeated samples [give `ρ`](results.md#realistic-overlap-ρ-is-about-07-to-095).

## Small test on real models

**Record once, replay many times.** We record independent attempts from fixed starting points. Then we compare every policy and budget by drawing from the recorded attempts, with no new API calls. Replay a split only if it uses no more attempts than we recorded. For example, 10 Fable attempts cost as much as about 800 Haiku attempts, but we record 80. Report larger budgets as predictions of the model, not as replays.

| Choice | Value |
|---|---|
| Expensive model | Claude Fable 5.2 |
| Cheap models | Claude Haiku 5.5, Claude Sonnet 5.6. Add one from another company if the cap allows it. |
| Problems | 10 generated scheduling and routing problems with unusual rules, so that models cannot recall answers |
| Starting points | 4 stages for each problem, 40 in total. One earlier cheap run gives the starting solutions and the notes for level F. |
| Stages | Share of the gap closed between a simple rule and a strong solver. Set the levels from the first test calls. |
| Attempts per starting point | Fable 10 at level R. Sonnet 10 at each level. Haiku 80 at each level, because it is about 80 times cheaper than Fable. |

**Attempts.** An attempt is a program that the model writes. We run it with a time limit, check the solution and score it.

**Test of the prediction.** Fit the model on half of the problems. Write down the predicted winner at each budget and share level. Then replay the other half, and compare. Swap the halves and repeat. Overlap is measured with 40 starting points only, so its interval will be wide.

**What the test cannot show.** A replay starts from fixed solutions and not from the team's own progress. It checks the predictions of the model at each stage, and it is not a full live competition. Time is counted in rounds.

**Cost.** About $109 at normal prices, and about $55 with the Batch API. This assumes 5K input and 3K output tokens per attempt, with thinking included. Rules for the cap:
1. Make about 5 test calls per model, and calculate the real price per attempt.
2. If the plan would cost more than $100, reduce the number of problems first.
3. Stop at $100 of billed cost, and report what was recorded.

**Known risk.** On public data, a fit on 20 problems with 10 attempts predicts large budgets badly when most problems are hard. See the [results](results.md#what-this-means-for-the-next-items). Use the test calls to choose stages that the cheap models can pass.
