# OI proofs: L1–L6

The statements and the symbols are in the [method](method.md#results). Each result has a numerical check in [test_lead.py](../tests/test_lead.py).

**One fact that we use often.** Fix `z`. Between two writes, the tests see only the current program. A tester reports a bug with chance `φ_i` if the program is right, and also if it has a bug that `i` cannot find. Call a wrong program *blind* if no tester in use can find its bug. So the reports about a blind program and about a right program have the same distribution, for any order of tests.

## L1. Value of the simple loop

**Proof.** Fix `z`. A program that is right with chance `p` gets no reported bug with chance `p·u + (1 − p)·v`, because the testers are independent given the program. So it gets a reported bug with chance `d(p)`. It is submitted and right with chance `p·u`.

The first program has `p = a_1`. A later program exists only after a reported bug, so it has `p = a`, and it does not depend on the older programs. The loop comes to program `n`, for `2 ≤ n ≤ N`, with chance `d(a_1)·d(a)^{n−2}`. Programs `2` to `N − 1` are tested. Program `N` is not tested, and it is right with chance `a`. Then

$$P(\text{right}) = a_1u + d(a_1)\Big[\sum_{n=2}^{N-1} d(a)^{n-2}\,a\,u + d(a)^{N-2}a\Big].$$

The sum is `a·u·(1 − d(a)^{N−2})/(1 − d(a))` for `d(a) < 1`. A wrong program gives `s_z`, so the reward is `P + (1 − P)·s_z`. `z` is fixed during a run, so the result for several difficulties is the average over `z`. ∎

*Check:* `test_l1_…`: the formula against the simulator, with the lead as tester and with two workers of different quality, three bug kinds, three difficulties and a repair factor.

## L2. A hidden score sets a ceiling

**Proof of the limit.** Fix `z` and any policy. It can know `z` and all values. Let `H_n` be all that it knows just before it writes program `n`. Let `p_n` be the chance that this program is right, given `H_n`. It depends only on the writer and the repair factor, so `p_n ≤ a`. The program is blind with chance `(1 − p_n)·β`.

By the fact above, the policy sees the same distribution of reports for a right and for a blind program. So, given `H_n`, it submits program `n` with the same chance `σ_n` in both cases. Then

$$P(\text{submit } n, \text{blind}\mid H_n) = (1-p_n)\,\beta\,\sigma_n \ \ge\ \frac{(1-a)\beta}{a}\,p_n\sigma_n = \frac{(1-a)\beta}{a}\,P(\text{submit } n, \text{right}\mid H_n).$$

Take the mean over `H_n`, and add over `n`. Let `R` be the chance to submit a right program. The chance to submit a blind one is at least `R·(1 − a)β/a`. Both together are at most 1, so `R ≤ a/(a + (1 − a)β)`. ∎ With several difficulties, use this for each `z`, and take the average.

**Proof that we can come near.** Let the conditions of the [method](method.md#l2-a-hidden-score-sets-a-ceiling) hold, and `a > 0`. If a job gives no result, repeat it: this needs only a finite mean number of jobs. Let writer `i` with repair factor `g` give the largest `a`.

1. *Get the repair factor.* If `g = 1`, write two times in a row when a report is open. If not, write and test until there is a reported bug in the format with factor `g`. Each program gets one with a positive chance, because a part `1 − β` of the wrong programs can be found. (If all programs are right, `a = 1`, and one program is enough.)
2. *Test for a long time.* Write with `i`, so the program is right with chance `a`. Take one informative tester for each bug kind that is not in `β`, and let each of them give `K` verdicts. A right or blind program has reports at the rate `φ` for each tester. All other programs have a higher rate `t > φ` for at least one tester, by the second condition. Reject the program if one rate is above a limit between `φ` and `t`. After a rejection, go back to step 1, because the last report can have another format.
3. For large `K`, almost all right and blind programs are accepted, and almost all others are rejected. So the accepted program is right with a chance near `a/(a + (1 − a)β)`. Each program is accepted with a positive chance, so with enough rounds the loop ends with a chance near 1. ∎

**The comparison.** The ceiling is `1/(1 + β(1 − a)/a)`. It rises with `(a/(1 − a))/β`. If the two ceilings are different, and both sides have `β < 1`, then with enough money and rounds, the side with the higher ceiling can pass more often than the ceiling of the other side.

Without one of the conditions, this can fail. If no test ever gives a verdict, a policy cannot choose between programs, and it passes with chance `a` at most. With `β = 1`, a test tells nothing about the program, and with `φ = 0` nobody ever reports a bug, so a repair factor above 1 is never used. Example: GPT has `β = 1`, `φ = 0`, a first chance of 0.3 and `g_R = 3`. Its largest `a` is 0.56, but it always passes with chance 0.3. A team with `a = 0.4` and `β = 0.9` comes near to 0.43 and wins, although `0.67/0.9 < 1.29/1`. If the two ceilings are equal, the winner depends on the budget.

*Check:* `test_l2_…`: no best plan is above the ceiling, and the policy of this proof comes near to it. The example above is also a test.

## L3. When a test pays

**Proof.** Compare "test, then write again after a reported bug, else submit" with "submit". If there is no reported bug, both submit the same program. So only the reported bugs count. Given `z` and a reported bug, a program that is right with chance `y` has the reward `y + (1 − y)s_z = s_z + (1 − s_z)y`. The new program has `y = a(z)`, and the old one has `y = P(right | z, bug)`. The difference, multiplied by `P(z, bug)` and added over `z`, is the condition.

*One difficulty*, with `s < 1`, `0 < p < 1`, `0 < a < 1` and `φ > 0`. After a reported bug, the odds of the old program are `p/(1 − p)·φ/t̄` by Bayes' rule. The new program is better exactly when its odds are higher: `p/(1 − p)·φ/t̄ < a/(1 − a)`. If `φ = 0`, a program with a reported bug is always wrong, so with the same conditions on `s`, `p` and `a` the test pays if `t̄ > 0`.

*No new program.* Then the tests can only be followed by submit. The mean of the belief after a test is the belief before it, and the value of submit is linear in the belief. So the expected reward does not change, and a test has no value. ∎

*Check:* `test_l3_…`: the condition against a full enumeration, for 200 random cases with three difficulties, three bug kinds and two different testers.

## L4. When workers help

**Large budgets.** The team contains the lead, so with workers the largest `a` does not fall. By assumption it does not rise. If workers test, `β` falls from `κ_B + κ_C` to `κ_C`. For `0 < a < 1`, the ceiling falls strictly when `β` rises. So it rises exactly when `κ_B > 0`. No price is in the formula. If `g_F > g_R`, the largest `a` can rise, and then the ceiling rises also with `κ_B = 0`, if `κ_C > 0`. ∎

**More testers, `φ_i = 0`.** Let `W_n` be the chance of a right result when a program was just written and `n` programs are left, this one included. A later program is right with chance `a`. With `u = 1`, `W_n = a + (1 − a)(1 − v)·W_{n−1}`, and `W_1 = a`. The first program has `a_1`, so the loop passes with chance `a_1 + (1 − a_1)(1 − v)·W_{N−1}`. One more tester multiplies each part of `v` by a factor of at most 1, so `v` does not rise. By induction over `n`, `W_n` does not fall, and so the loop does not become worse. This is true for each `z`. ∎

**More testers, `φ_i > 0`.** The example in the method shows that the loop can become worse. In general, `u` goes to 0 with many testers. Then the loop almost always submits program `N` without a test.

**Limited money.** Let `φ = 0`, `N = 2`, and let the money pay for two programs and one tester. With two testers, the money for the second program is gone. The loop then passes with chance `a`, and not with `a + (1 − a)(1 − v)a`. ∎

*Check:* `test_l4_…`: the four numbers of the example, and up to 8 testers with `φ = 0`.

## L5. How much the lead should read

**Only reported bugs.** Reading changes only the next fix, and without a reported bug there is no fix. So to read then costs money and changes nothing. ∎

**R or F.** After the reported bug, one repair is left, and then the lead submits. Given `z`, the reward is `s_z + (1 − s_z)·a_F(z)` with F and `s_z + (1 − s_z)·a_R(z)` with R. The means over `P(z | bug)` differ by the left side of the condition. The costs differ by `λ·Δh`. ∎

*Check:* `test_l5_price_…`: the price condition against the simulator, below, at and above the limit. `test_l5_the_planner_…`: the best plan uses F if F is better, and R if the money for F is missing.

## L6. When a tester should read

**Proof.** Let the program be fresh, so its bug has kind `k` with chance `κ_k` for each `z`. The policy is "test, then write again after a reported bug, else submit". A worker that does not read reports a bug with chance `t` for the kinds A and B, and `φ` for right programs and kind C. A worker that reads reports one with chance `t'` for A, `(1 − ρ)t' + ρφ` for B, and `φ` for right programs and C. So for right programs nothing changes. For a wrong program of any difficulty, the chance of a reported bug changes by

$$\kappa_A(t'-t)+\kappa_B\big((1-\rho)t'+\rho\varphi-t\big)=\Delta .$$

A report on a wrong program changes the reward from `s_z` to `s_z + (1 − s_z)a(z) − C_w`. So the mean reward changes by `Δ·Σ_z P(z, wrong)·[a(z)(1 − s_z) − C_w]`, and the worker pays `C_h` for reading. This gives the condition. If the sum is positive and `Δ < 0`, the left side is negative, so reading is worse for each `C_h ≥ 0`. ∎

**After earlier tests.** Let `ℓ_x` be the chance of the earlier verdicts for the state `x`. It does not depend on `z`. By Bayes' rule, `P(z, k | verdicts) ∝ b(z, wrong)·κ_k·ℓ_k`. So, given `z` and a wrong program, the kind has the chance `κ̃_k = κ_kℓ_k/Σ_j κ_jℓ_j`, the same for each `z`. This needs `Σ_j κ_jℓ_j > 0`. If it is 0, no wrong program is possible, and reading has no value. Given `x`, the new test is independent of the old ones. So the proof stays the same with `κ̃` for `κ` and with the present belief for `P(z, wrong)`. ∎

For prepared files, put `ρ = 0`: they change only `t`. With chance `f` the preparation fails and nothing changes, so the mean gain has the factor `1 − f`.

*Check:* `test_l6_…`: the formula against a full enumeration for 300 random cases with three difficulties and three bug kinds, for fresh programs and after two earlier tests.
