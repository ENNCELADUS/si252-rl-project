# Method

The problem in math, the results that we prove (P1–P6), and how we solve it.

## Task and models

A task has `m` stages in a fixed order. A scorer says if an attempt passes the current stage. The team has `K` cheap models. The opponent is one expensive model, with index 0.

| Symbol | Meaning |
|---|---|
| `p_i` | Chance that one attempt of model `i` passes the current stage. Hidden, and different from stage to stage. |
| `α_i, β_i` | Skill of model `i`: `p_i` follows a `Beta(α_i, β_i)` distribution over stages |
| `ρ` | Overlap: how much the models find the same stages hard |
| `c_i` | Money for one attempt |
| `h_i` | Extra money per attempt for model `i` to read what was shared |
| `r` | Price ratio: cost of one expensive attempt divided by one cheap attempt |
| `B`, `T` | Limits on money and on rounds |

**An attempt** is a new call that sees the task, the best solution that passed the last stage, and what was shared. It does not see failed attempts. Attempts are independent, given `p_i`.

**Pass chances.** Each model draws a new `p_i` at each stage. A model is "stuck" when its `p_i` is close to 0. A small `α_i` means that this happens often. The simpler model, in which a model is either able or never able, is a special case for checks.

**Overlap.** At each stage, with chance `ρ` one number `U`, drawn uniformly from 0 to 1, sets how easy the stage is for **every** model: `p_i` is the `U`-quantile of `Beta(α_i, β_i)`. With chance `1 − ρ` each model draws its `p_i` independently. The value of `ρ` does not change the skill of any model.

**Outcome overlap is not `ρ`.** Public data shows only which models passed, not their pass chances. From two pass rates `μ_i`, `μ_j` and the rate at which both pass, it gives the outcome overlap `ω`:

$$\omega = \frac{P(\text{both pass})-\mu_i\mu_j}{\min(\mu_i,\mu_j)-\mu_i\mu_j} = \rho\,\frac{\mathrm{Cov}(p_i(U),p_j(U))}{\min(\mu_i,\mu_j)-\mu_i\mu_j}.$$

For one attempt each and equal skills, `ω = ρ / (α + β + 1)`, so `ω` is always smaller than `ρ`. Never compare `ω` with `ρ*`. To estimate `ρ`, record several attempts per problem. Fit `α` and `β` first, and then `ρ`. [Public data](results.md#item-2-skills-and-overlap-on-public-data) gives `ρ` of about 0.7 to 0.95.

**Limits.** All systems have the same `B` and `T`. Any number of attempts can run in parallel in one round, so `T` does not limit a single stage. A limit for each model is an extra bound on its number of attempts.

## Decisions

1. **Who works.** In each round, choose the number of parallel attempts `n_i` for each model. Money adds up over attempts. A round counts as one unit of time.
2. **What to share.** When a stage passes, choose one level for the next stage:
   - **R, result only:** the best solution and its score.
   - **F, result and reasoning:** also the notes of the model that passed.
3. **Stop** at any time.

Each level has its own skill, overlap and reading cost. We expect F to raise pass chances, overlap and reading cost. At stage 1 there is nothing to read, so `h_i = 0` and the other values are those of level R. A team that shares nothing is a baseline and not an action.

## State and planning equation

The state is `(s, f, σ, b, t)`: stage, failures of each model at this stage, share level, money left, rounds left.

The chance that all attempts in `f` fail is

$$L_\sigma(f) = \rho_\sigma\, C_\sigma(f) + (1-\rho_\sigma)\prod_i S_{i,\sigma}(f_i),$$

$$S_i(n)=\mathbb{E}\big[(1-p_i)^{n}\big]=\frac{\mathrm{B}(\alpha_i,\beta_i+n)}{\mathrm{B}(\alpha_i,\beta_i)},\qquad C(f)=\int_0^1\prod_i\big(1-p_i(u)\big)^{f_i}\,du.$$

Here `S_i(n)` is the chance that `n` attempts of model `i` alone all fail, and `C(f)` is the same chance for the team when all models share one fate. After failures `f`, a round `n` passes the stage with chance `1 − L(f+n)/L(f)`. So the failure counts hold everything that we need to know about how hard the stage is, and the hidden-state problem becomes an ordinary MDP:

$$V(s,f,\sigma,b,t)=\max\Big\{0,\ \max_n\Big[\Big(1-\tfrac{L_\sigma(f+n)}{L_\sigma(f)}\Big)\max_{\sigma'}\big(\tfrac1m+V(s{+}1,0,\sigma',b',t{-}1)\big)+\tfrac{L_\sigma(f+n)}{L_\sigma(f)}V(s,f{+}n,\sigma,b',t{-}1)-\lambda\,\mathrm{cost}(n,\sigma)\Big]\Big\}$$

Here `b' = b − cost(n, σ)`, `cost(n, σ) = Σ n_i (c_i + h_{i,σ})` with `h = 0` at stage 1, and `V = 0` after stage `m`. Each passed stage gives a reward of `1/m`, so with `λ = 0` the policy maximizes the expected share of stages passed within the limits. A positive `λ` gives policies that also save money.

**The expensive model uses the same planner** with `K = 1`. It keeps its results and its reasoning, retries, and can run attempts in parallel.

## Results

The [proofs](proofs.md) are in a separate document. "Known" results are cited there, with a short argument for our case.

| # | Result | Statement | Status |
|---|---|---|---|
| **P1** | Value of sharing | If reading is free and pass chances do not change, then sharing passes at least as many stages as no sharing at **every** budget, with the same limits on money and rounds. | Special case of a known redundancy principle, extended to every budget and to parallel attempts |
| **P2** | Overlap limit | Take one stage, no limit on parallel attempts, and a budget that pays for `x` whole expensive attempts. The best team passes more often than the expensive model exactly when `ρ < ρ*(x)`. The limit is 0 if the team loses even without overlap, and there is no limit if it wins at `ρ = 1`. For one fixed split `n` of the budget, `ρ* = (S_0(x) − ∏S_i(n_i)) / (C(n) − ∏S_i(n_i))`. | Extends a [published limit](https://arxiv.org/abs/2610.06069) for identical agents that share the outcome, not the pass chance |
| **P3** | Price against skill | Compare one cheap model with the expensive model, with continuous budgets. On **small** budgets, the cheap model leads if `r·E[ln 1/(1−p_1)] > E[ln 1/(1−p_0)]`. On **large** budgets, it leads if `α_1 > α_0`. If the two rules disagree, the lead changes at least once. | Proved |
| **P4** | Who should work | With one stage, equal prices and `ρ = 0`, always trying the model with the highest current pass chance is optimal. For equal prices and any `ρ`, this rule gets at least `1 − 1/e` of the best pass chance. | Known results on greedy allocation |
| **P5** | Value of diversity | Take one stage, at least two models, and no limit on attempts. As the budget grows, the failure chance of the team falls like `budget^(−Σα_i)` if `ρ = 0`, but only like `budget^(−max α_i)` for **any** `ρ > 0`. With overlap, the failure chance of the best team divided by that of its best single model goes to `ρ`. So diversity does not give a faster rate, and with `ρ = 0.9` the team fails only 10% less often. This depends on our overlap law: other laws with the same `ω` for a pair of models can give the faster rate. | Proved |
| **P6** | What to share | Conditions for F to beat R on one stage. On **small** continuous budgets, the level with the larger `max_i E[ln 1/(1−p_i)] / (c_i + h_i)` leads. On **large** budgets, the level with the larger exponent of P5 leads. If the exponents are equal and both levels have `ρ > 0`, the constants decide if they differ. They depend on `β`, cost and overlap. For whole attempts, compare the best splits. | Proved |

P3 is about continuous budgets. With whole attempts, a lead on small budgets can end before the budget pays for one expensive attempt. P3 replaces the simple idea that cheap models win on small budgets. The lead can go either way, and it depends on how each model behaves on hard stages.

**Why P2 holds.** For a fixed split, `L` rises linearly with `ρ`, because models that share one fate fail together more often: `C(n) ≥ ∏S_i(n_i)`. The best split takes the smallest of these lines, so the failure chance of the best team never falls when `ρ` rises. `ρ*(x)` is the largest limit over all splits. A split that uses one model has `C(n) = ∏S_i(n_i)`, so its line is flat and it wins for every `ρ` or for none.

**P2 is about quality only.** A team that ties on quality and spends less also [wins](research-question.md), but `ρ*` does not count this case.

**Example for P2.** The team has three cheap models, `Beta(0.5, 1.55)`, `Beta(0.55, 1.55)` and `Beta(0.6, 1.8)`, with a mean pass chance of about 25% and `r = 4`. The numbers are chosen, not measured. Both expensive models pass 60% of the time on average:

| Budget `x` | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| `ρ*` against an expensive model that is rarely stuck, `Beta(1.2, 0.8)` | 0.42 | 0.36 | 0.29 | 0.23 |
| `ρ*` against an expensive model that is often stuck, `Beta(0.6, 0.4)` | 0.42 | 0.59 | 0.66 | 0.69 |

The average pass chance does not decide who wins. How often the expensive model gets stuck does. The [one-stage model](../src/cheap_teams/one_stage.py) computes this table.

## Solution methods

| Approach | Strength | Weakness | Role |
|---|---|---|---|
| **Exact planning** | True optimum, exact win/lose map | Needs known skills. Works only for small teams. | Reference |
| [**Simple rule**](#simple-rule): most pass chance per unit of money | Fast, no training | Ignores later stages | Baseline that the other methods must beat |
| **PSRL** (posterior sampling RL) | Learns from few tasks. Easy to inspect. | Needs our model to be roughly right | Learns an unknown team |
| **PPO** (deep RL) | Works for large teams. Can learn to adapt to a new team. | Needs many episodes | Learns an unknown team, simulator only |

### Exact planner

[The planner](../src/cheap_teams/policies.py) solves the equation above backwards over the rounds. Money is a whole number of units. One run gives the best result for every smaller budget and number of rounds. [Any policy](../src/cheap_teams/stages.py) that depends only on the state gets an exact expected score, without sampling. A simulator that draws the hidden pass chances checks these scores.

**Ties.** If two policies pass the same share of stages, the planner takes the one with less expected money, and then the one with fewer expected rounds.

**List of rounds and limit on attempts.** To save time, the planner can use only the round sizes 0, 1, 2, 4, 8 and 16, and at most 20 attempts per model at one stage. With 6 or more rounds, the list lost less than 0.001 in two example teams. But both limits can change who wins:

- With one round and a budget of 15 attempts, the list reduces the pass chance of two equal cheap models from 39% to 36%.
- With one round and a budget of 80 attempts, the limit reduces it from 57% to 50%, and that of one cheap model from 54% to 40%.

So for one stage, use the [best split](../src/cheap_teams/one_stage.py), which has no limits. For several stages, repeat the run with higher limits, and report a winner only if it stays the same.

### Simple rule

Divide the money left equally over the rounds left. In each round, first buy the attempt with the largest gain in pass chance per unit of money, also if it costs more than this share. Then add attempts in the same way until the share is spent. After a pass, choose the share level with the best first attempt per unit of money. With one attempt per round and equal prices, this is the rule of P4. It needs no table, so it also works for `K = 8`. Its weak point is the [choice of the share level](results.md#item-7-is-exact-planning-worth-it).

### PSRL

Start with a prior over the skills, the overlap and the effect of F. The prior is the distribution of [random teams](../src/cheap_teams/random_teams.py). For each new task, draw one team from the posterior, plan with it, act, and update. The likelihood of the pass and fail counts of a stage needs only a one-dimensional integral over `U`. So [Metropolis–Hastings](../src/cheap_teams/psrl.py) samples the posterior, with 16 chains and 40 steps after each task. A [test](../tests/test_learners.py) compares its mean with that of a large weighted sample of the prior.

### PPO

One episode is a sequence of 50 tasks with the same randomly drawn team. The input is the current state, the prices, and counts for each model and share level on earlier tasks: passes, failures, stages tried and stages passed. The policy must work out from this what its team is like. PSRL uses the same distribution of teams as its prior. All methods choose from the same list of rounds.

[Our PPO](../src/cheap_teams/ppo.py) builds a round from small choices: one more step for a model, run the round, or a share level. It uses the same network for each model, so one policy works for every team size. The reward of each task counts alone. In our tests, a weight on later tasks made learning slower.

### Team sizes

- **Small:** `K = 3`, `m = 5`. The exact planner has about 60 million states with 60 units of money, 12 rounds and at most 20 attempts per model at one stage. It needs about 30 seconds and 0.7 GB. A limit of 10 attempts is too low. In an example team it reduces the best share of stages passed from 0.49 to 0.46.
- **Large:** `K = 8`. The exact plan for all models is not possible. PSRL uses the exact plan for the three models that are best alone (`BestFew`), or the simple rule. The [results](results.md#item-9-what-works-for-a-team-of-eight) compare both.

### Link to the course

Bayes' rule and the Beta distribution (L1), MCMC (L2), hidden states (L4), Thompson sampling and regret (L5), MDPs and value iteration (L6), PPO and model-based RL (L7).
