# Proofs of P1–P6

The statements and symbols are in the [method](method.md#results). Each result has a numerical check in the tests.

**Notation.** `Λ_i = −ln(1 − p_i)`, so `(1 − p_i)^n = e^{−nΛ_i}`. `S_i(n) = E[e^{−nΛ_i}]`. `B(·,·)` is the Beta function. `n` can be any number that is not negative ("continuous budgets"), if we do not say "whole attempts".

**Two facts about one model.**

- (F1) `E[Λ_i] = ψ(α_i+β_i) − ψ(β_i)` is finite, and `S_i(n) = 1 − n·E[Λ_i] + o(n)` for small `n`. *Reason:* `(1 − e^{−nΛ})/n` rises to `Λ` when `n` falls to 0, so monotone convergence applies.
- (F2) `S_i(n) = Γ(α_i+β_i)Γ(β_i+n) / (Γ(β_i)Γ(α_i+β_i+n)) ~ s_i n^{−α_i}` for large `n`, with `s_i = Γ(α_i+β_i)/Γ(β_i)`. *Reason:* Stirling's formula.

## P1. Value of sharing

**Statement.** Reading is free, and sharing does not change the pass chances. Then for every policy without sharing, there is a policy with level R that uses no more money and no more rounds, and passes at least as many stages in every run.

**Proof.** Take any policy `N` without sharing. In `N`, each model `i` has its own stage `s_i`, and the team counts `max_i s_i`. We build a policy with sharing that simulates `N` in private. It keeps the virtual stages `s_i`, and we show that its real stage is always `s = max_i s_i`.

In each round, `N` asks for attempts of each model `i` at stage `s_i ≤ s`.

- If `s_i = s`, make the real attempts, and give the results to the simulation.
- If `s_i < s`, make no attempt. Draw the results at random, from their distribution given all results so far, real and virtual. This needs only the known law of the pass chances.

By the chain rule of probability, the virtual results have the same joint distribution as in a real run of `N`. The real stage rises exactly when a model with `s_i = s` passes, so `s = max_i s_i` stays true. The policy makes a part of the attempts of `N`, in the same rounds. A policy that uses random numbers is an average of policies that do not, so one of these is at least as good. ∎

The proof allows parallel attempts and any limit on rounds, if both teams have the same limits. The [no-sharing team of item 6](results.md#item-6-what-should-the-team-share) has no limit on rounds, so P1 compares it only with a planner without that limit.

This is the principle that redundancy of parts is better than redundancy of systems ([Griffith, 1997](https://ajms.ksu.edu.sa/sites/ajms.ksu.edu.sa/files/imce_images/4._w._s._griffith.pdf)). *Check:* `test_p1_…` in [test_stages.py](../tests/test_stages.py).

## P2. Overlap limit

**Statement.** With one stage and whole attempts, there is a limit `ρ*(x)` such that the best team passes more often than `x` expensive attempts exactly when `ρ < ρ*(x)`.

**Proof.** For a split `n`, `L_ρ(n) = ρC(n) + (1−ρ)∏S_i(n_i)` is linear in `ρ`. All functions `u ↦ (1−p_i(u))^{n_i}` fall when `u` rises. Chebyshev's inequality for functions that move in the same direction gives `C(n) = E[∏(1−p_i(U))^{n_i}] ≥ ∏E[(1−p_i(U))^{n_i}] = ∏S_i(n_i)`. So no line `L_ρ(n)` falls when `ρ` rises.

The budget allows a finite number of splits. So `g(ρ) = min_n L_ρ(n)` is continuous and never falls. The team wins if `g(ρ) < S_0(x)`. The set of such `ρ` is empty (`ρ* = 0`), all of `[0,1]` (no limit), or `[0, ρ*)` with `g(ρ*) = S_0(x)`. For one split, solve `L_ρ(n) = S_0(x)` for `ρ` to get the formula in the method. ∎

*Check:* `test_p2_…` in [test_stages.py](../tests/test_stages.py), and `test_best_team_wins_only_below_the_limit` in [test_one_stage.py](../tests/test_one_stage.py).

## P3. Price against skill

**Statement.** One cheap model with `rx` attempts against `x` expensive ones. For small `x`, the cheap model leads if `r·E[Λ_1] > E[Λ_0]`. For large `x`, it leads if `α_1 > α_0`. If the two rules disagree, the lead changes at least once.

**Proof.** By (F1), `S_0(x) − S_1(rx) = x(r·E[Λ_1] − E[Λ_0]) + o(x)`. This has the sign of the bracket for small `x`. By (F2), `S_1(rx)/S_0(x) ~ (s_1 r^{−α_1}/s_0)·x^{α_0−α_1}`. This goes to 0 if `α_1 > α_0`, and to infinity if `α_1 < α_0`. Both `S` are continuous in `x`, so a change of sign needs a zero. ∎

If `α_1 = α_0 = α`, the cheap model leads for large `x` if `s_1 r^{−α} < s_0`. *Check:* `test_p3_…` in [test_stages.py](../tests/test_stages.py).

## P4. Who should work

**Statement.** One stage, equal prices, `N` whole attempts. The rule "try the model with the highest current pass chance" is optimal if `ρ = 0`. For every `ρ`, it gets at least `1 − 1/e` of the best pass chance.

**Proof.** In one stage, a policy continues only after a failure. So it is a fixed order of attempts, and only the final split matters.

*No overlap.* We minimize `Σ_i ln S_i(n_i)` with `Σn_i = N`. One more attempt of model `i` after `n` failures adds `ln(1 − q)`, where `q = α_i/(α_i+β_i+n)` is its current pass chance. So the attempt with the largest `q` lowers the sum most. For each model, `q` falls when `n` rises, so later attempts of a model help less than earlier ones. For a sum of separate functions with this property, taking the best attempt first is optimal.

*Any overlap.* Think of each possible attempt as an item. For fixed pass chances, the pass chance of a set `A` of items is `1 − ∏_{a∈A}(1−p_a)`. This function rises with `A`, and an item adds less to a larger set. An average over the hidden pass chances keeps both properties. For such functions, the greedy rule with `N` items gets at least `1 − (1−1/N)^N ≥ 1 − 1/e` of the best value ([Nemhauser, Wolsey and Fisher, 1978](https://doi.org/10.1007/BF01588971)). The greedy item has the largest `L(f) − L(f+e_i)`, which is the highest current pass chance multiplied by `L(f)`. ∎

*Check:* `test_p4_…` in [test_stages.py](../tests/test_stages.py).

## P5. Value of diversity

**Statement.** One stage, no limit on attempts, budget `b`, price `c_i` per attempt, at least two models. Let `a = max_i α_i`, let `M` be the models with `α_i = a`, and let `L*(b)` be the smallest failure chance over all splits.

1. If `ρ = 0`, then `L*(b)` falls like `b^{−Σα_i}`.
2. If `ρ > 0`, then `L*(b) ~ ρ·s·b^{−a}`, with `s = min_{i∈M} s_i c_i^a`.

The best single model has the failure chance `s·b^{−a}` for large `b`. **So with overlap, diversity multiplies the failure chance of the best single model by `ρ` in the limit, and by nothing better.** With `ρ = 0.9`, the team fails 10% less often.

**Proof of 1.** `n_i ≤ b/c_i` gives `∏S_i(n_i) ≥ ∏S_i(b/c_i)`, and an equal division of the money gives `∏S_i(b/(Kc_i))`. By (F2), both have the order `b^{−Σα_i}`.

**Proof of 2, lower limit.** For `u → 0`, the quantile is `p_i(u) ~ (α_i B(α_i,β_i) u)^{1/α_i}`, because the distribution function near 0 is `p^{α_i}/(α_i B(α_i,β_i))`. Put `u = v·b^{−a}`. Then `b·Λ_i(v b^{−a})` goes to `(a B(a,β_i) v)^{1/a}` if `i ∈ M`, and to 0 if `α_i < a`. This is uniform for `v` in `[0, V]`. A split has `n_i = w_i b/c_i` with `Σw_i ≤ 1`. Let `g = max_{i∈M} (a B(a,β_i))^{1/a}/c_i`. Then for every split

$$b^{a}\,C(n)\ \ge\ \int_0^V \exp\Big(-\sum_i \tfrac{w_i}{c_i}\, b\Lambda_i(vb^{-a})\Big)dv\ \ge\ e^{-o(1)}\int_0^V e^{-g v^{1/a}}\,dv .$$

For `V → ∞` the last integral goes to `Γ(a+1)·g^{−a}`. This is `min_{i∈M} c_i^a·Γ(a+1)/(a B(a,β_i)) = min_{i∈M} c_i^a·Γ(a+β_i)/Γ(β_i) = s`. And `L ≥ ρC`.

**Upper limit.** Give the share `1−ε` to the best model of `M`, and divide `ε` over the others. `C(n)` is at most the failure chance of the best model alone, `~ s(1−ε)^{−a}b^{−a}`. The part without overlap has the order `b^{−Σα_i}`, which is smaller. So `b^a L*(b)` is at most `ρs(1−ε)^{−a}` in the limit, for every `ε > 0`. ∎

**This depends on the overlap law.** Divide the interval of `U` into `k` equal blocks. All models get the same block, and draw their place in the block independently. The joint density of the ranks is at most `k^{K−1}`, so `L(n) ≤ k^{K−1}∏S_i(n_i)`, which has the fast rate `b^{−Σα_i}`. For `k → ∞`, the outcome overlap `ω` goes to its value for `ρ = 1`. For a pair of models, a mixture with independent ranks then gives every smaller `ω` exactly, with the same fast rate. (With more than two models, equal skills are enough for one mixture to fit all pairs. With different skills, it need not fit all pairs.) So the `ω` of a pair cannot show which rate is true.

*Check:* `test_p5_…` in [test_stages.py](../tests/test_stages.py) and in [test_proofs.py](../tests/test_proofs.py).

## P6. What to share

**Statement.** One stage, continuous budget `b`. Level `σ` has skills `α_{i,σ}, β_{i,σ}`, overlap `ρ_σ` and price `c_{i,σ}`, with reading. Compare the best split of each level.

1. For small `b`, the level with the larger `max_i E[Λ_{i,σ}]/c_{i,σ}` leads.
2. For large `b`, compare the exponents of P5 first: `Σ_i α_{i,σ}` if `ρ_σ = 0`, and `max_i α_{i,σ}` if `ρ_σ > 0`. The level with the larger exponent leads.
3. If both exponents are equal to `a` and both `ρ_σ > 0`, compare the constants `ρ_σ·min_{i∈M_σ} c_{i,σ}^a·Γ(a+β_{i,σ})/Γ(β_{i,σ})`. The level with the smaller constant leads for large `b`. With one model, use `ρ_σ = 1`. If the constants are also equal, this result does not decide.

**Proof of 1.** Let `X = Σn_iΛ_i ≤ bY` with `Y = Σ_i Λ_i/c_i`. The function `x − 1 + e^{−x}` rises, so `0 ≤ E[X] − (1 − L(n)) ≤ E[bY − 1 + e^{−bY}] = o(b)`, as in (F1). This is uniform over the splits. So the best pass chance is `b·max_i E[Λ_i]/c_i + o(b)`, because `E[X]` is linear in the split. **2** and **3** follow from P5. ∎

**What this means for F.** Real teams have `ρ > 0` at both levels. Then F wins on large budgets if it raises the largest `α`. (If R had no overlap at all, F could raise every `α` and still lose, because R then has the sum of all `α` as its exponent.) If F raises only the overlap and lowers `β`, the exponents are equal, and rule 3 decides: F wins on large budgets if the factor `ρ_F/ρ_R` is smaller than its gain from `β` after the reading cost. This is the pattern of the [maps of item 6](results.md#r-or-f-it-depends-on-how-the-notes-help).

*Check:* `test_p6_…` in [test_proofs.py](../tests/test_proofs.py).
