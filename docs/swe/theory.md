# SWE theory: many cheap models build one software project

The formal problem, and four results about a project that many cheap models build together. The [design](design.md) describes the world. L1 to L6, for one program, are in the [OI theory](../oi/theory.md).

Each result uses a simple case of the world, and says which. In all of them, the results of tests are independent if we know the programs, and all testers have the same `t` and `φ` if nothing else is said. All prices are in points. The [formulas](../../src/cheap_teams/swe_rules.py) are in code, and the [tests](../../tests/test_swe_theory.py) compare each one with a small simulation.

**Numbers of the examples.** They use the middle of the [ranges of the design](design.md#3-the-world), and the best small model as the cheap worker. An hour is 5 points and a dollar is 0.1 points. A draft takes 7.7 minutes (the middle on a log scale) and costs $0.12, so 0.012 points. A project has 13 modules, so a module is worth `100/13 = 7.7` points. A draft of a medium module is right with chance 0.5: the odds of Fable are 4, and the small model has 4 times lower odds.

### The formal problem

The director solves a partly observed semi-Markov decision process `(S, A, P, τ, r, O)` without a discount.

- **State `s ∈ S`.** The hidden part has the states of all candidates, the difficulties, the true values of the workers and of the project, and the luck that the drafts of one family share in a module. It also has the results and the end times of the jobs that run, and if a parent that changed during a job broke its new version. The visible part has the graph, the verdicts and posts, the mocks, the candidates that are out of date, the jobs that run, the contexts, the minutes until the channel is free, the money left and the time. The lock of the integration is also visible, because it removes orders from `A(s)`.
- **Order `a ∈ A(s)`.** It has three parts, in this sequence: the item (a job with its target, or *integrate*, *wait* or *deliver*), the worker, and the message. `A(s)` has only the orders that the rules and the money allow.
- **Change `P(s' | s, a)`.** A job starts and is paid at once. *Wait* moves the clock to the next finished job, and its result becomes visible. *Deliver* ends the project. The [guard](design.md#4-limits-end-and-objective) after 24 hours also ends it, and the jobs that still run are lost.
- **Time `τ(s, a)`.** It is 0 for all orders except *wait*. For *wait*, it is the time to the next finished job, or to the guard. It is random for the director, and for this reason the process is semi-Markov.
- **Reward `r`.** Each order gives `−(w_H·Δhours + w_D·Δdollars)`, and the end of the project, by *deliver* or by the guard, also gives `100·score`. The sum over a project is exactly the [objective](design.md#4-limits-end-and-objective).
- **Observation `O(s)`.** This is the `View`: the visible part of the state, as listed in the [design](design.md#5-what-the-controller-sees). Verdicts are noisy, so the view does not show which candidates are right.

**Belief.** The exact belief is the chance of each hidden state after all views and orders. It is enough for the best decision, but it is too large to compute. All directors use the same [filter](../../src/cheap_teams/swe_belief.py) instead. It is exact only for one candidate, if the values of the workers and of the project are known, and if the difficulty and the shares of the bugs have the chances that the filter assumes. Else it is an approximation, for four reasons:

1. It treats the modules as independent. In the world, the ripple, the masking and the common values of the project and of the workers connect them.
2. It treats the candidates of one module as independent if the difficulty is known. But drafts of one family can share their luck: with `a = 0.5` and `ρ_fam = 0.6`, two of them are both right with chance `0.6·0.5 + 0.4·0.5² = 0.4`, and the filter says 0.25.
3. It uses the middle of the ranges for the values of the project, such as `γ`, `ψ`, `η` and `ρ`. It does not learn them.
4. It keeps one estimate for each value of a worker, and not a distribution over all values together. It divides each verdict over the possible hidden states with their present chances, and does not correct this later.

**Training.** The policy sees only the view and the filter.

- **Start.** The policy learns the orders of a heuristic, in projects that both direct. This is the idea of DAgger ([Ross et al., 2011](https://arxiv.org/abs/1011.0686)): the expert labels the states that the learner visits. DAgger learns from all data so far. We use only the newest orders.
- **Improvement.** PPO ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)) clips the ratio of the new and the old chance of an order, so a large change of this chance brings no more gain. GAE ([Schulman et al., 2016](https://arxiv.org/abs/1506.02438)) estimates the advantage of each order. Its problem also has no discount: `γ` is there only a parameter of the estimate. We set it to 1.
- **Critic.** The critic also sees the hidden state, and only the training uses the critic. This is the asymmetric actor-critic of [Pinto et al. (2017)](https://arxiv.org/abs/1710.06542). So the policy never needs a hidden value.

### T1. When to wait for an upstream test

Module `u` is wrong with chance `p`. One verifier with `t > φ` tests it. **Blind:** start its `d` children now. **Gate:** wait for the verdict, and for the fix after a reported bug. After a fix, each started child needs a repair with chance `γ`, which costs `c` on average. (In the world, only a right candidate can break. So this `γ` is the `γ` of the world times the chance that the child was right.) The wait costs `D_0`, and `D_1` more after a report. Both are 0 if the critical path has enough slack. All prices are in points. If `dγc > D_1`, the gate is better exactly when `p > p*`, with

$$p^*=\frac{\dfrac{D_0}{d\gamma c-D_1}-\varphi}{t-\varphi}.$$

If `D_0 > 0`, then `p*` falls when `d`, `γ` or `c` rises. If `p* < 0`, always wait. If `p* = 0`, both are equal for `p = 0`, and the gate is better for `p > 0`. If `p* ≥ 1` or `dγc ≤ D_1`, never wait.

**Example.** A hub has `d = 4` medium children, `t = 0.35` and `φ = 0.2`. A child is right with chance 0.5, so `γ = 0.35·0.5 = 0.175`. A repair is a fix and a unit test: 10.1 minutes, `c = 0.85` points. The gate waits 4.6 minutes for the test (`D_0 = 0.39`) and 5.4 more for a fix (`D_1 = 0.45`).

- Without slack, `p* = 16.7`: never wait.
- If the slack covers all but half a minute of the test, `D_0 = 0.04` and `p* = 0.61`.
- If the slack covers the full wait, `D_0 = D_1 = 0` and `p* = −1.3`: always wait.

**Proof.** Both sides pay for the test, and for the fix after a report. Let `P = p·t + (1 − p)·φ` be the chance of a report. Blind also pays `P·dγc` for the children. The gate also pays `D_0 + P·D_1` for the wait. So the gate is better exactly when `P·(dγc − D_1) > D_0`. If `dγc > D_1`, this is `P > D_0/(dγc − D_1)`. `P` rises with `p`, because `t > φ`, and solving for `p` gives `p*`. If `dγc ≤ D_1`, the left side is never above 0, so the gate is never better. A missed bug does the same damage on both sides. A larger `d`, `γ` or `c` makes `D_0/(dγc − D_1)` smaller. ∎

### T2. How many messages, and when to compact

**Messages.** Let the total gain of all messages be at most `G`, and let each message cost at least `h > 0`. Then no `m > G/h` is better than no messages. This limit does not depend on `N`, so a broadcast to all is worse than silence for each `N > 1 + G/h`. Convex losses are not necessary. A convex `ρ(m)` is also not possible for all `m`, because `ρ` is a chance.

**Free messages.** Also with `h = 0`, overload gives a limit. The gain `(1 − (1 − i)^m)·e^{−λm}`, for `0 < i < 1` and `λ > 0`, has one maximum over real numbers, at

$$m^\circ=\frac{\ln(1+\mu/\lambda)}{\mu},\qquad \mu=-\ln(1-i).$$

The best whole number is one of its two neighbors.

**Example.** A full post has the detail with chance `i = 0.9`, and `λ = 0.16`: read one post. A summary has `i = 0.55` and `λ = 0.08`: read three.

**Compact.** A worker has exactly `k` jobs left, and each job adds the same number of tokens with and without a compact. Each token of context costs `e > 0` for each job, with the loss of quality included. A compact reads the full context once. So it costs `R + c·L`: `c` is the price of reading one token, and `R > 0` is the rest, with the minutes and the new ramp-up. It sets the length to `L_0 > 0`. If `k·e > c`, to compact now is better than never exactly when

$$L > L^*=\frac{k\,e\,L_0+R}{k\,e-c}.$$

If `k·e ≤ c`, a compact never pays. `L*` falls when `k` rises, and rises with `R` and `c`.

**Example.** A worker has `k` drafts left, all in modules that it does not know. So a compact loses no knowledge, and there is no new ramp-up. A token costs `6·10⁻⁷` points for each draft, and a tenth of this in the compact. The loss of quality is `3·10⁻⁵` points for each token: `λ_L = 0.5`, and the module is medium.

| Drafts left `k` | 1 | 2 | 5 |
|---|---|---|---|
| `L*` in tokens, for money only: `R = 0.0005` | 5,300 | 4,600 | 4,200 |
| `L*` with the loss of quality, and with 1.5 minutes for the compact: `R = 0.13` | 8,200 | 6,100 | 4,800 |

**Proof.** *Messages.* The net gain of `m` messages is at most `G − m·h`. This is below 0 for `m > G/h`, and no messages give 0. In a broadcast, `m = N − 1`.

*Free messages.* Write the gain as `(1 − e^{−μm})·e^{−λm}`. Its derivative has the sign of `(μ + λ)·e^{−μm} − λ`. This falls in `m` and is 0 at one point only, `m° = ln((μ + λ)/λ)/μ`. So the gain rises before `m°` and falls after it, and the best whole number is next to `m°`.

*Compact.* Let each job add `g` tokens. Without a compact, the `k` jobs pay `Σ_j e·(L + j·g)`. With it, they pay `R + c·L + Σ_j e·(L_0 + j·g)`. The difference is `k·e·(L − L_0) − R − c·L = (k·e − c)·L − (k·e·L_0 + R)`. If `k·e > c`, it rises with `L` and is 0 at `L*`. If `k·e ≤ c`, it is below 0 for all `L ≥ 0`. For the direction, write `L* = L_0 + (R + c·L_0)/(k·e − c)`. ∎

### T3. Several drafts, or one draft and fixes

**Breadth:** `k` drafts at the same time, each right with chance `a`. With chance `ρ_fam` they are all right or all wrong together. Test each one once, and take one without a reported bug, or else any. **Depth:** the loop of [L1](../oi/theory.md#l1-value-of-the-simple-loop) with at most `k` programs, where a fix is right with chance `b`. Let `Q(b)` be the chance of L1 that depth ends right. Then breadth ends right with chance `ρ_fam·a + (1 − ρ_fam)·Q(a)`.

So for `b ≥ a` and `t ≥ φ`, depth is never worse in quality. Breadth can win only with time or money. Let `n` be the number of programs of depth, so one draft and `n − 1` fixes, `T_n` its minutes with the tests, `T_b` the minutes of breadth, `s` the slack of the critical path, `λ` the price of a minute and `V` the value of the module. Breadth is better exactly when

$$\lambda\big(\mathbb E(T_n-s)^+-(T_b-s)^+\big) > V\big[Q(b)-\rho_{fam}a-(1-\rho_{fam})Q(a)\big]+C_b-\mathbb E\,C_n,$$

where `C_b` and `C_n` are the money of both sides. The ratio `t/φ` is not enough to decide: with ratio 3, `a = 0.4`, `ρ_fam = 0` and `k = 4`, breadth ends right with chance 0.46, 0.56 or 0.70 for `t` = 0.3, 0.6 or 0.9.

**In the adaptive heuristic.** It compares the next draft with the next fix by the gain for its price in money and time. A draft counts less, by the factor `1 − ρ_fam`, if a program of the same family exists already or is in work.

**Proof.** *Quality.* Let `d(x) = xφ + (1 − x)t` be the chance of a report about a program that is right with chance `x`.

1. *Drafts that are independent.* Look at them in a fixed order, and take the first one without a report. If all have a report, take the last one. This is also a random one, because nothing separates them. Draft `j < k` is reached with chance `d(a)^{j−1}`, and is then taken and right with chance `a(1 − φ)`. The last one is reached with chance `d(a)^{k−1}` and is then always taken, so it is right with chance `a`. This is the sum of L1 with `a_1 = a`. So the chance is `Q(a)`.
2. *Drafts that are right or wrong together.* Each choice is right with chance `a`.
3. *`Q` rises with `b`.* Let `W_j` be the chance to end right if program `j` is written now by a fix. Then `W_k = b` and `W_j = b(1 − φ) + d(b)·W_{j+1}`. The derivative of `W_j` is `(1 − φ) − (t − φ)·W_{j+1} + d(b)·W'_{j+1}`. This is at least 0, because `W ≤ 1` and `t ≤ 1`, and by induction.
4. *`Q(a) ≥ a`.* `W_k = a`. If `W_{j+1} ≥ a`, then `W_j ≥ a·(1 − φ + d(a)) ≥ a`, because `d(a) ≥ φ` for `t ≥ φ`.

So for `b ≥ a`, `Q(b) ≥ Q(a) ≥ ρ_fam·a + (1 − ρ_fam)·Q(a)`.

*Price.* Breadth pays `λ(T_b − s)^+ + C_b`. Depth pays `λ(T_n − s)^+ + C_n`, and writes at least `n + 1` programs with chance `d(a)·d(b)^{n−1}`, for `1 ≤ n < k`. The condition compares value minus price of both sides. ∎

### T4. When the team beats the strong model, and what collapses

**Sufficient condition for a win on all three measures.** Each module is finished before its children start, and the modules are right or wrong independently of each other. Let `q_v`, `W` and `P` be the chance that a module is right, the total work in minutes, and the longest path in minutes. Let the minutes of a job not depend on the worker, and let each worker be able to do each job. A dispatcher that never leaves a free worker without a possible job then needs at most `W/N + (1 − 1/N)·P` minutes. This is the bound for list scheduling of [Graham (1969)](https://www.math.ucsd.edu/~ronspubs/69_02_multiprocessing.pdf), from the proof of his Theorem 1. So the team wins on score, money and time if

1. `q_v` of the team is at least `q_v` of the strong model for each `v`,
2. the expected money of the team, with all its messages, is at most the money of the strong model,
3. `E[W]/N + (1 − 1/N)·E[P]` is at most the expected minutes of the strong model, which works alone,

and the team is strictly better in one of the three measures. For modules with equal and fixed minutes, let the strong model need `σ` times as many minutes for a module as one cheap worker, and let the graph have `D` layers. If `σM > D`, point 3 is true exactly when

$$N\ \ge\ \frac{M-D}{\sigma M-D}.$$

Points 1 and 2 bring in `φ`, `η` and the price ratio `r`, through L1 and the number of jobs for each module.

These conditions do not cover the simulation. There, the workers have different speeds, the modules share the hidden values of the workers and of the project, the channel can delay a job, and a director can wait by choice.

**Example.** All numbers are middle values, and not bounds: 7.7 minutes is the middle on a log scale, and the others are plain middles. Let `M = 13` and `D = 4.5`. A draft of Fable takes 8.5 minutes, so `σ = 8.5/7.7 = 1.10` if both sides need the same number of jobs for a module. If the small models need more jobs, `σ` falls:

| Jobs for a module, compared with Fable | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| `σ` | 1.10 | 0.55 | 0.37 | 0.27 |
| Workers for point 3 | 1 | 4 | 34 | no number is enough |

Money is not the limit here: a draft of Fable costs $3, so 25 times more.

**Collapse of a fixed workflow.** All `N` workers test each candidate, and it is integrated only after a round without a reported bug. Let the false alarms be independent, and let each worker have `φ_i ≥ φ > 0` and `ν_i ≤ ν < 1`. In `B` rounds, a right program passes with chance at most `B·(1 − (1 − ν)φ)^N`. This goes to 0 when `N` grows, and money makes `B` smaller too.

| Chance to pass one round, for `N` = | 3 | 10 | 20 |
|---|---|---|---|
| Middle values of the tier with the fewest false alarms: each worker has `φ = 0.15` and `ν = 0.2` | 0.68 | 0.28 | 0.08 |
| Bound for each small team: `φ = 0.05` and `ν = 1 − 0.6·0.98 = 0.412`, with the failed calls | 0.91 | 0.74 | 0.55 |

The bound is about this strict rule. Our broadcast baseline integrates its best candidate at its planned end, also without a clean round, so its score can be higher.

**No collapse of the best controller.** If we add workers to a team and nothing else changes, the best value does not fall, because a worker without a job costs nothing. So the collapse comes from the workflow, and not from the size of the team. A dispatcher that always keeps free workers busy does not have this guarantee: in an example of Graham (1969), a fourth processor makes the end later, 15 and not 12.

**Proof.** *Score.* The modules are independent, so the mean score is `Σ_v w_v·Π q_u`, where `u` goes over `v` and its ancestors. This rises with each `q_u`. With point 1, the team is at least as good. Points 2 and 3 are the other two measures.

*Time.* Let `I` be the time in which not all workers are busy. Take the job that ends last, then the one of its parents that ends last, and so on. In each moment of `I`, a job of this chain runs, because else its next job would be possible and a free worker would take it. So `I ≤ P`. In the rest of the time, all `N` workers are busy, and in `I` at least one. So `W ≥ N·(T − I) + I`, and `T ≤ W/N + (1 − 1/N)·I ≤ W/N + (1 − 1/N)·P`.

*Equal modules.* Let one cheap worker need `τ` minutes for a module. Then `W = Mτ`, `P = Dτ`, and the strong model needs `σMτ`. Point 3 is `M/N + (1 − 1/N)·D ≤ σM`, which is `(M − D)/N ≤ σM − D`.

*Collapse.* A round has no report with chance `Π_i (1 − (1 − ν_i)φ_i) ≤ (1 − (1 − ν)φ)^N`. The chance that this occurs in one of `B` rounds is at most the sum over the rounds.

*No collapse.* The larger team can use each policy of the smaller one and give no jobs to the new workers. This has the same score, money and time. ∎
