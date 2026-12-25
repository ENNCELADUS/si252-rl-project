# Method

How we describe one run in math, and what follows from it. The [design](lead-team-design.md) gives the experiments, and joins each symbol to the real runner. The [code](../src/cheap_teams/lead.py) has the same model: the planner, the simulator and the runner use its actions and its rules.

One run is a partially observable Markov decision process (POMDP) with limits on money, minutes and calls. A **controller** selects the jobs of a lead and two workers, and decides when to submit. Nobody sees the official score. No signal is free: each test is a paid job of a model, and its verdict can be wrong or missing.

## Hidden state

- **Difficulty `z`:** easy, medium or hard for these models, with weights `w_z`. It does not change during a run. All models share it, so a hard problem is hard for every model.
- **Main program `x`:** none, or

| `x` | Meaning |
|---|---|
| right | The program gets full points |
| A | It has a bug that the lead and the workers can find |
| B | It has a bug that only a model with its own view of the problem can find |
| C | It has a bug that nobody in the team can find |

A wrong program has kind A, B or C with chances `κ_A + κ_B + κ_C = 1`. So `κ_B` is the value of a second pair of eyes. A model that works alone has only the kinds A and C, with its own values.

## What the controller sees

- The money, minutes and calls that are left.
- If there is a main program, and how many there were.
- The prepared files: `S`, a slow program from one worker, and `G`, input generators from the other one.
- The verdicts on the main program, and how many posts about it exist.

It does not see `z`, `x` or the text of a post.

## Actions

In each step, the controller submits, or gives each model one job. The jobs of one step run at the same time.

| Job | Effect |
|---|---|
| **Write** (lead) | The new program is right with chance `a(z)`. If not, its bug kind is drawn again. |
| **Fix** (lead), after a reported bug, with short posts (**R**) or full posts (**F**) | The same, but the odds of `a(z)` are multiplied by `g_R` or `g_F`. If explanations mislead, `g_F < g_R`. Full posts need a bug that a worker reported, because the lead knows its own posts. |
| **Prepare** (worker) | One worker makes `S`, the other one makes `G`, from the statement only. The job can fail, and the controller sees this. |
| **Test** (any model `i`) | A verdict on the main program, without the posts of others |
| **Test and read** (worker `i`) | A verdict, after it reads the full posts about the program |

If a write or a fix gives no program (chance `n_z`), the old one stays. Nobody tests in a step with a write or a fix.

**Verdicts.** A test gives no verdict with chance `ν_i`. If it gives one, model `i` reports a bug with chance `t` if the program has a bug that it can find, and else with chance `φ_i`. So for this model, a program with a bug that it cannot find looks the same as a right one. Assume `φ_i ≤ t`. If a factor below pushes `t` under `φ_i`, use `φ_i`: this test then tells nothing about the bug. Given `z` and `x`, tests are independent.

- `t` is `t_i` with its odds multiplied by `m_S` if `S` exists, by `m_G` if `G` exists, and by `m_F` if the worker reads.
- **Who can find B.** A worker that does not read. The lead, only if `S` exists, because `S` was made without the idea of the lead. A worker that reads copies the view of the lead with chance `ρ` in each test, and then it cannot find B.

## Costs, limits and reward

- A job of model `i` costs money `c`, and uses calls and minutes. Each post that a model reads costs `h_R` (short) or `h_F` (full) more. This is the communication cost of the [brief](project-brief.md). The network that makes the decisions costs nothing.
- One step takes the minutes of its slowest job. So parallel jobs save time, and not money.
- Submit is always allowed. A combination of jobs is allowed only if its call limits fit in the calls that are left, and if the money and the minutes pay for its expected use. The runner also stops a call that could pass the money limit.
- **Score.** 1 if the submitted program is right, and `s_z < 1` if it is wrong. Without a main program, the slow program `S` gives `σ_z < 1`, and nothing gives 0.
- **Objective.** The score, minus `0.05·money/$0.50`, minus `0.05·minutes/60`. So the full budget costs 10 points in total. The best plan and the RL rule use the same objective. We always report score, money and minutes separately.

## Belief

The controller keeps the chances `b(z, x)`. At the start there is no program, and `b(z) = w_z`.

- **After a new program:** `b'(z, right) = b(z)·a(z)` and `b'(z, k) = b(z)·(1 − a(z))·κ_k`, where `a(z)` has the factor of the posts that the lead read, and `b(z)` includes what the event "a program came" says about `z`.
- **After verdicts `o` of the testers `T`:** `b'(z, x) ∝ b(z, x)·∏_{i∈T} P(o_i | x)`.

Let `e` be what the controller sees besides the budgets `r`. Let `S(b, e)` be the mean score of submit. The best value is

$$V(b,e,r)=\max\Big\{S(b,e),\ \max_{u}\ \mathbb E\big[V(b',e',r')-\text{price}(u)\mid b,e,u\big]\Big\},$$

where `u` goes over the allowed combinations of jobs. `best_plan` solves this equation backwards for short runs. For longer runs, PPO learns a rule that sees only `e` and `r`.

## Results

Each result has a [proof](proofs.md). Each one also has a numerical check in the [tests](../tests/test_lead.py). L1 and L3 to L6 assume that each job gives its result (`n_z = ν = 0`).

**Notation.** For a set of testers `S`, let `q_i(x)` be the chance that `i` reports a bug: `t_i` if `i` can find it, else `φ_i`. Let `u = ∏_{i∈S}(1 − φ_i)` be the chance that a right program gets no reported bug. Let `v = Σ_k κ_k ∏_{i∈S}(1 − q_i(k))` be the same chance for a wrong program. The blind share `β` is the share of wrong programs that no tester in use can find: `κ_C` if workers test or if the lead tests with `S`, and else `κ_B + κ_C`.

### L1. Value of the simple loop

Write a program and test it with `S`. After any reported bug, write a new one. Submit the first program without a reported bug. Submit program `N` without a test. Fix `z`, let the first program be right with chance `a_1`, and each later one with `a`. Let `d(a) = 1 − a·u − (1 − a)·v`. For `N ≥ 2` and `d(a) < 1`,

$$P(\text{right}) = a_1u + d(a_1)\Big[a\,u\,\frac{1-d(a)^{N-2}}{1-d(a)} + d(a)^{N-2}a\Big].$$

With several difficulties, take the average over `z`. The expected reward is the average of `P + (1 − P)·s_z`.

### L2. A hidden score sets a ceiling

Fix `z`. Let `a` be the largest chance that a new program is right, over all writers and all repair factors of this side. For `a = 0` the chance to pass is 0. For `a > 0`, no policy passes more often than

$$\frac{a}{a+(1-a)\beta},$$

for any budget. A policy comes as near to this value as we want if all of these are true:

- A write gives a program with a chance above 0.
- `β < 1`. For each bug kind that is not in `β`, some tester gives a verdict with a chance above 0 and has `t > φ`. It can test again and again.
- The side can get the repair factor that gives `a`, and the prepared files that `β` needs.
- Money, minutes and calls are all large enough.

So with one difficulty, and these conditions for both sides, the side with the higher ceiling can get full points more often, if both sides have the same large limits. It can use more money and time for this. For `0 < a < 1` and `β > 0` on both sides, the team has the higher ceiling exactly when

$$\frac{a_T/(1-a_T)}{\beta_T} > \frac{a_G/(1-a_G)}{\beta_G}.$$

In the other cases, compare the two ceilings directly: for `a = 1`, or for `β = 0` and `a > 0`, the ceiling is 1. With several difficulties, the average of the ceiling over `z` is a limit, but perhaps no single policy comes near to it.

*Why it matters.* The ceiling comes from wrong programs that no tester can tell from right ones. With a visible score, more money always brings a team nearer to full points. With a hidden score it does not. A team with `a = 0.3` and `β = 0.2` has a ceiling of 0.68. A stronger model with `a = 0.5` and `β = 0.5` has 0.67.

### L3. When a test pays

There is money and time for exactly one test and one new program, and we compare only the scores. Let `P(z, bug)` be the chance of difficulty `z` and a reported bug. Let `a(z)` be the chance that the new program is right. To test, and to write again after a reported bug, is better than to submit exactly when

$$\sum_z P(z,\text{bug})\,(1-s_z)\,\big[a(z)-P(\text{right}\mid z,\text{bug})\big] > 0 .$$

With one difficulty, let `p` be the chance that the program is right, and `t̄` the chance of a reported bug if it is wrong. For `φ > 0`, `s < 1`, `0 < p < 1` and `0 < a < 1`, the condition is

$$\frac{p}{1-p} < \frac{\bar t}{\varphi}\cdot\frac{a}{1-a}.$$

With several testers, `φ` is the chance of at least one false alarm. The condition compares only these two policies. If there is no money or time for a new program, a test has no value.

### L4. When workers help

- **Large budgets.** Assume that the workers do not raise the largest `a`. Then the ceiling rises when workers test, or when the lead tests with `S`, exactly when `κ_B > 0` (for `0 < a < 1`). Their price does not matter. If an explanation of a worker gives a better repair than the own test of the lead, the workers can raise the ceiling also with `κ_B = 0`, if `κ_C > 0`.
- **More testers in one round.** Take the loop of L1 with a fixed `N`, and money that does not run out. If all `φ_i = 0`, one more tester never makes the loop worse. If `φ_i > 0`, it can, because right programs are thrown away. If money runs out, it can also hurt with `φ_i = 0`, because the money for a new program is gone. This is about a fixed loop. A lead with the best plan can ignore a worker, so for this lead one more worker is never worse, if the call rules are the same. In our runs they are not: a job of the team needs its full call limit, and a model alone has no such limit.

*Example* for one kind of tester, `a = 0.5, β = 0.2, t = 0.4, φ = 0.2, N = 3`: 1, 2, 3 and 6 testers give 0.551, 0.582, 0.595 and 0.579. Two testers can already be worse than one: `a = 0.5, β = 0, t = 0.6, φ = 0.5, N = 2` gives 0.525 and 0.5225.

### L5. How much the lead should read

There is a reported bug. The lead makes one fix and then submits. Full posts cost `Δh` more than short ones, for all posts that the lead reads. Money has the price `λ`, and the budgets pay for both. The fix is right with chance `a_F(z)` or `a_R(z)`. Then full posts are better exactly when

$$\sum_z P(z\mid\text{bug})\,\big(a_F(z)-a_R(z)\big)(1-s_z) > \lambda\,\Delta h.$$

Without a reported bug there is no fix, so the lead should not read.

### L6. When a tester should read

There is money and time for exactly one test by one worker and one new program after a reported bug. The program is **fresh**: nobody has tested it. The worker finds a bug with chance `t` without reading, and `t'` with reading, before it copies. Let `C_w` be the price of the new program and `C_h` the extra price of reading, both in points. Let

$$\Delta=(\kappa_A+\kappa_B)(t'-t)-\kappa_B\,\rho\,(t'-\varphi).$$

Then the test with reading is better exactly when

$$\Delta\cdot\sum_z P(z,\text{wrong})\,\big[a(z)(1-s_z)-C_w\big] > C_h .$$

So if a new program is worth its price (the sum is positive), reading is **worse even when it is free** if

$$\kappa_B\,\rho\,(t'-\varphi) > (\kappa_A+\kappa_B)(t'-t).$$

*Why it matters.* Communication has two costs: tokens, and the loss of an independent view. The second one grows with `κ_B`, which is also the reason to have workers.

**After earlier tests of the same program**, replace the shares `κ` by the posterior shares

$$\tilde\kappa_k=\frac{\kappa_k\,\ell_k}{\sum_j\kappa_j\,\ell_j},$$

where `ℓ_k` is the chance of the earlier verdicts if the bug has kind `k`. Also use the present belief for `P(z, wrong)`. The shares are the same for each `z`, because `κ` and the test chances do not depend on `z`. For example, after a clean test by the lead without `S`, `κ̃_A` is lower and `κ̃_B` is higher (if `0 < κ_A`, `0 < κ_B` and `t > φ` for the lead). So the loss of an independent view has more weight in `Δ`. But a wrong program is now also less probable, so gains and losses are both smaller. Always calculate the full condition again. If no wrong program is possible any more, reading has no value.

**Prepared files.** Put `ρ = 0`, so `Δ = (κ_A + κ_B)(t' − t)`. A preparation fails with chance `f`, and then the test runs without the files. So the files pay for one test of a worker exactly when `(1 − f)` times the left side is above `C_h`. Here `C_h` is the price of the preparation, with the minutes that it adds to the run.

## What the model does not cover

- A run has one main program. Real agents can keep several.
- A new program does not depend on the old one, except through the factor of a fix.
- Real tests by one model can repeat the same mistake.
- A false alarm helps the next program as much as a true report.
- The lead can also find bugs that the workers miss.
- All wrong programs of one difficulty get the same score.
- In the runner, a fix also gets the prepared files. In the model, only tests use them.
- Two testers of one step can make the same mistake, because they use the same prepared files.
- The prepared files are always useful, or missing. A real slow program can be wrong, and its worker can correct it during a test.
- DeepSeek keeps its history, so its later calls cost more than its first ones.

The [design](lead-team-design.md#outputs) says which of these points the simulation tests.
