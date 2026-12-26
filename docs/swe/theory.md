# SWE theory: many cheap models build one software project

Four results about a project that many cheap models build together. The [design](design.md) describes the world. L1 to L6, for one program, are in the [OI theory](../oi/theory.md).

Each result uses a simple case of the world, and says which. In all of them, the results of tests are independent if we know the programs, and all testers have the same `t` and `φ` if nothing else is said. All prices are in points. The [formulas](../../src/cheap_teams/swe_rules.py) are in code, and the [tests](../../tests/test_swe_theory.py) compare each one with a small simulation.

### T1. When to wait for an upstream test

Module `u` is wrong with chance `p`. One verifier with `t > φ` tests it. **Blind:** start its `d` children now. **Gate:** wait for the verdict, and for the fix after a reported bug. After a fix, each started child needs a repair with chance `γ`, which costs `c` on average. (In the world, only a right candidate can break. So this `γ` is the `γ` of the world times the chance that the child was right.) The wait costs `D_0`, and `D_1` more after a report. Both are 0 if the critical path has enough slack. All prices are in points. If `dγc > D_1`, the gate is better exactly when `p > p*`, with

$$p^*=\frac{\dfrac{D_0}{d\gamma c-D_1}-\varphi}{t-\varphi}.$$

If `D_0 > 0`, then `p*` falls when `d`, `γ` or `c` rises. If `p* < 0`, always wait. If `p* = 0`, both are equal for `p = 0`, and the gate is better for `p > 0`. If `p* ≥ 1` or `dγc ≤ D_1`, never wait.

**Proof.** Both sides pay for the test, and for the fix after a report. Let `P = p·t + (1 − p)·φ` be the chance of a report. Blind also pays `P·dγc` for the children. The gate also pays `D_0 + P·D_1` for the wait. So the gate is better exactly when `P·(dγc − D_1) > D_0`. If `dγc > D_1`, this is `P > D_0/(dγc − D_1)`. `P` rises with `p`, because `t > φ`, and solving for `p` gives `p*`. If `dγc ≤ D_1`, the left side is never above 0, so the gate is never better. A missed bug does the same damage on both sides. A larger `d`, `γ` or `c` makes `D_0/(dγc − D_1)` smaller. ∎

### T2. How many messages, and when to compact

**Messages.** Let the total gain of all messages be at most `G`, and let each message cost at least `h > 0`. Then no `m > G/h` is better than no messages. This limit does not depend on `N`, so a broadcast to all is worse than silence for each `N > 1 + G/h`. Convex losses are not necessary. A convex `ρ(m)` is also not possible for all `m`, because `ρ` is a chance.

**Free messages.** Also with `h = 0`, overload gives a limit. The gain `(1 − (1 − i)^m)·e^{−λm}`, for `0 < i < 1` and `λ > 0`, has one maximum over real numbers, at

$$m^\circ=\frac{\ln(1+\mu/\lambda)}{\mu},\qquad \mu=-\ln(1-i).$$

The best whole number is one of its two neighbors.

**Compact.** A worker has exactly `k` jobs left, and each job adds the same number of tokens with and without a compact. Each token of context costs `e` for each job, with the loss of quality included. A compact costs `R`, with the new ramp-up. To compact now is better than never exactly when

$$L > L^*=L_0+\frac{R}{k\,e}.$$

With the price step at 32K, there is still one threshold, but it has no simple form.

**Proof.** *Messages.* The net gain of `m` messages is at most `G − m·h`. This is below 0 for `m > G/h`, and no messages give 0. In a broadcast, `m = N − 1`.

*Free messages.* Write the gain as `(1 − e^{−μm})·e^{−λm}`. Its derivative has the sign of `(μ + λ)·e^{−μm} − λ`. This falls in `m` and is 0 at one point only, `m° = ln((μ + λ)/λ)/μ`. So the gain rises before `m°` and falls after it, and the best whole number is next to `m°`.

*Compact.* Let each job add `g` tokens. Without a compact, the `k` jobs pay `Σ_j e·(L + j·g)`. With it, they pay `R + Σ_j e·(L_0 + j·g)`. The difference is `k·e·(L − L_0) − R`. With a price that rises with the length in any way, the difference still rises with `L`, so there is one threshold. ∎

### T3. Several drafts, or one draft and fixes

**Breadth:** `k` drafts at the same time, each right with chance `a`. With chance `ρ_fam` they are all right or all wrong together. Test each one once, and take one without a reported bug, or else any. **Depth:** the loop of [L1](../oi/theory.md#l1-value-of-the-simple-loop) with at most `k` programs, where a fix is right with chance `b`. Let `Q(b)` be the chance of L1 that depth ends right. Then breadth ends right with chance `ρ_fam·a + (1 − ρ_fam)·Q(a)`.

So for `b ≥ a` and `t ≥ φ`, depth is never worse in quality. Breadth can win only with time or money. Let `n` be the number of programs of depth, `T_n` its minutes, `T_b` the minutes of breadth, `s` the slack of the critical path, `λ` the price of a minute and `V` the value of the module. Breadth is better exactly when

$$\lambda\big(\mathbb E(T_n-s)^+-(T_b-s)^+\big) > V\big[Q(b)-\rho_{fam}a-(1-\rho_{fam})Q(a)\big]+C_b-\mathbb E\,C_n,$$

where `C_b` and `C_n` are the money of both sides. The ratio `t/φ` is not enough to decide: with ratio 3, `a = 0.4`, `ρ_fam = 0` and `k = 4`, breadth ends right with chance 0.46, 0.56 or 0.70 for `t` = 0.3, 0.6 or 0.9.

**Proof.** *Quality.* Let `d(x) = xφ + (1 − x)t` be the chance of a report about a program that is right with chance `x`.

1. *Drafts that are independent.* Look at them in a fixed order, and take the first one without a report. If all have a report, take the last one. This is also a random one, because nothing separates them. Draft `j < k` is reached with chance `d(a)^{j−1}`, and is then taken and right with chance `a(1 − φ)`. The last one is reached with chance `d(a)^{k−1}` and is then always taken, so it is right with chance `a`. This is the sum of L1 with `a_1 = a`. So the chance is `Q(a)`.
2. *Drafts that are right or wrong together.* Each choice is right with chance `a`.
3. *`Q` rises with `b`.* Let `W_j` be the chance to end right if program `j` is written now by a fix. Then `W_k = b` and `W_j = b(1 − φ) + d(b)·W_{j+1}`. The derivative of `W_j` is `(1 − φ) − (t − φ)·W_{j+1} + d(b)·W'_{j+1}`. This is at least 0, because `W ≤ 1` and `t ≤ 1`, and by induction.
4. *`Q(a) ≥ a`.* `W_k = a`. If `W_{j+1} ≥ a`, then `W_j ≥ a·(1 − φ + d(a)) ≥ a`, because `d(a) ≥ φ` for `t ≥ φ`.

So for `b ≥ a`, `Q(b) ≥ Q(a) ≥ ρ_fam·a + (1 − ρ_fam)·Q(a)`.

*Price.* Breadth pays `λ(T_b − s)^+ + C_b`. Depth pays `λ(T_n − s)^+ + C_n`, and writes at least `n + 1` programs with chance `d(a)·d(b)^{n−1}`, for `1 ≤ n < k`. The condition compares value minus price of both sides. ∎

### T4. When the team beats the strong model, and what collapses

**Sufficient condition for a win on all three measures.** Each module is finished before its children start, and the modules are right or wrong independently of each other. Let `q_v`, `W` and `P` be the chance that a module is right, the total work in minutes, and the longest path in minutes. Let the minutes of a job not depend on the worker, and let each worker be able to do each job. A dispatcher that never leaves a free worker without a possible job then needs at most `W/N + (1 − 1/N)·P` minutes. So the team wins on score, money and time if

1. `q_v` of the team is at least `q_v` of the strong model for each `v`,
2. the expected money of the team, with all its messages, is at most the money of the strong model,
3. `E[W]/N + (1 − 1/N)·E[P]` is at most the expected minutes of the strong model, which works alone,

and the team is strictly better in one of the three measures. For modules with equal and fixed minutes, let the strong model need `σ` times as many minutes for a module as one cheap worker, and let the graph have `D` layers. If `σM > D`, point 3 is true exactly when

$$N\ \ge\ \frac{M-D}{\sigma M-D}.$$

Points 1 and 2 bring in `φ`, `η` and the price ratio `r`, through L1 and the number of jobs for each module.

**Collapse of a fixed workflow.** All `N` workers test each candidate, and it is integrated only after a round without a reported bug. Let the false alarms be independent, and let each worker have `φ_i ≥ φ > 0` and `ν_i ≤ ν < 1`. In `B` rounds, a right program passes with chance at most `B·(1 − (1 − ν)φ)^N`. This goes to 0 when `N` grows, and money makes `B` smaller too.

**No collapse of the best controller.** If we add workers to a team and nothing else changes, the best value does not fall, because a worker without a job costs nothing. So the collapse comes from the workflow, and not from the size of the team.

**Proof.** *Score.* The modules are independent, so the mean score is `Σ_v w_v·Π q_u`, where `u` goes over `v` and its ancestors. This rises with each `q_u`. With point 1, the team is at least as good. Points 2 and 3 are the other two measures.

*Time.* Let `I` be the time in which not all workers are busy. Take the job that ends last, then the one of its parents that ends last, and so on. In each moment of `I`, a job of this chain runs, because else its next job would be possible and a free worker would take it. So `I ≤ P`. In the rest of the time, all `N` workers are busy, and in `I` at least one. So `W ≥ N·(T − I) + I`, and `T ≤ W/N + (1 − 1/N)·I ≤ W/N + (1 − 1/N)·P`.

*Equal modules.* Let one cheap worker need `τ` minutes for a module. Then `W = Mτ`, `P = Dτ`, and the strong model needs `σMτ`. Point 3 is `M/N + (1 − 1/N)·D ≤ σM`, which is `(M − D)/N ≤ σM − D`.

*Collapse.* A round has no report with chance `Π_i (1 − (1 − ν_i)φ_i) ≤ (1 − (1 − ν)φ)^N`. The chance that this occurs in one of `B` rounds is at most the sum over the rounds.

*No collapse.* The larger team can use each policy of the smaller one and give no jobs to the new workers. This has the same score, money and time. ∎
