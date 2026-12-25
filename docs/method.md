# Method

How we describe one run in math, and what follows from it. The [design](lead-team-design.md) gives the experiments. The [code](../src/cheap_teams/lead.py) uses the same symbols.

One run is a partially observable Markov decision process (POMDP) with limits on money and rounds. A lead writes programs, asks for tests, and submits one program. Nobody sees the official score.

## Hidden state

- **Difficulty `z`:** easy, medium or hard for these models, with weights `w_z`. It does not change during a run. All models share it, so a hard problem is hard for every model.
- **Current program `x`:**

| `x` | Meaning |
|---|---|
| right | The program gets full points |
| A | It has a bug that the lead and the workers can find |
| B | It has a bug that only the workers can find |
| C | It has a bug that nobody in the team can find |

A wrong program has kind A, B or C with chances `κ_A + κ_B + κ_C = 1`. So `κ_B` is the value of a second pair of eyes. A model that works alone has only the kinds A and C, with its own values.

## Actions

Each round, the lead selects one action:

| Action | Effect |
|---|---|
| **Write** (`i`): model `i` writes a new program | The program is right with chance `a_i(z)`. If not, its bug kind is drawn again. |
| **Test** (`S`, format): the testers `S` test the current program | `S` is the lead alone, or one or two workers at the same time. The lead waits for its workers, so it cannot test in the same round. |
| **Submit** | The run ends. This takes no round. |

**Tests.** Tester `i` reports a bug with chance `t_i` if the program has a bug that `i` can find. In all other cases it reports a bug with chance `φ_i`: the program is right, or it has a bug that `i` cannot find. So for this tester, a program with such a bug looks the same as a right one. Assume `φ_i < t_i`. Given `z` and `x`, tests are independent.

**Format.** The lead selects what a worker sends back. **R** is the verdict and the failed test. **F** also explains the bug, if there is one. A report without a bug is the same in both formats.

**Repair.** After a reported bug, the odds that the next program is right are multiplied by `g_R` or `g_F`. The last report with a bug counts. After a new program, the factor is 1 again. If explanations mislead, `g_F < g_R`. The own test of the lead has factor `g_R`.

## Costs, limits and reward

- Model `i` costs `c_i` per action. The lead pays `h_R` to read a report, and `h_F` if the report explains a bug. If two workers test with F and one of them reports a bug, we count `h_F` for both reports. This is a little too much. This is the communication cost of the [brief](project-brief.md).
- A run has money `M` and `T` rounds. Workers save time, because two of them test in one round.
- The reward is 1 if the submitted program is right, and `s_z < 1` if it is wrong. `s_z` is the average partial score at this difficulty. Without a program, the reward is 0.

## Belief

The lead does not know `z` or `x`. It keeps the chances `b(z, x)`. At the start there is no program and no report, `b(z) = w_z`, and the lead has all money `M` and all `T` rounds.

- **After a write by `i`:** `b'(z, right) = b(z)·a(z)` and `b'(z, k) = b(z)·(1 − a(z))·κ_k`, where `a(z)` is `a_i(z)` with the repair factor.
- **After reports `o`:** `b'(z, x) ∝ b(z, x)·∏_{i∈S} P(o_i | x)`.

Let `e` be the last report with a bug (none, R or F). If there is a program, the best value is

$$V(b,e,m,t)=\max\Big\{\underbrace{\sum_z b(z,\text{right})+\sum_{z,\,x\ne\text{right}} b(z,x)\,s_z}_{\text{submit}},\ \max_{u}\sum_o P(o\mid b,u)\,V\big(b_{u,o},e',m-c(u,o),t-1\big)\Big\}.$$

A test needs a program. After a new program, `e` is none, and a report without a bug does not change `e`. An action is allowed only if the money pays for its most expensive result. When no action is possible, the run ends with the current program. The lead sees only the verdict and the format, and not the text of a report. `best_plan` solves this equation backwards.

## Results

Each result has a [proof](proofs.md) and a numerical check in the [tests](../tests/test_lead.py).

**Notation.** For a set of testers `S`, let `q_i(x)` be the chance that `i` reports a bug: `t_i` if `i` can find it, else `φ_i`. Let `u = ∏_{i∈S}(1 − φ_i)` be the chance that a right program gets no reported bug. Let `v = Σ_k κ_k ∏_{i∈S}(1 − q_i(k))` be the same chance for a wrong program. The blind share `β` is the share of wrong programs that no tester in use can find: `κ_C` if workers test, and `κ_B + κ_C` if only the lead tests.

### L1. Value of the simple loop

Write a program and test it with `S`. After any reported bug, write a new one. Submit the first program without a reported bug. Submit program `N` without a test. Fix `z`, let the first program be right with chance `a_1`, and each later one with `a`. Let `d(a) = 1 − a·u − (1 − a)·v`. For `N ≥ 2` and `d(a) < 1`,

$$P(\text{right}) = a_1u + d(a_1)\Big[a\,u\,\frac{1-d(a)^{N-2}}{1-d(a)} + d(a)^{N-2}a\Big].$$

With several difficulties, take the average over `z`. The expected reward is the average of `P + (1 − P)·s_z`.

### L2. A hidden score sets a ceiling

Fix `z`. Let `a` be the largest chance that a new program is right, over all writers and all repair factors of this side. For `a = 0` the chance to pass is 0. For `a > 0`, no policy passes more often than

$$\frac{a}{a+(1-a)\beta},$$

for any budget. If `β < 1`, a policy with enough money and rounds comes as near to this value as we want. So with one difficulty, and `β < 1` for both sides, the side with the higher ceiling can get full points more often, if both sides have the same large limits. It can use more money and time for this. For `0 < a < 1` and `β > 0` on both sides, the team has the higher ceiling exactly when

$$\frac{a_T/(1-a_T)}{\beta_T} > \frac{a_G/(1-a_G)}{\beta_G}.$$

In the other cases, compare the two ceilings directly: for `β = 0` or `a = 1` the ceiling is 1. With several difficulties, the average of the ceiling over `z` is a limit, but perhaps no single policy comes near to it.

*Why it matters.* The ceiling comes from wrong programs that no tester can tell from right ones. With a visible score, more money always brings a team nearer to full points. With a hidden score it does not. A team with `a = 0.3` and `β = 0.2` has a ceiling of 0.68. A stronger model with `a = 0.5` and `β = 0.5` has 0.67.

### L3. When a test pays

There is money and time for exactly one test and one new program. Let `P(z, bug)` be the chance of difficulty `z` and a reported bug. Let `a(z)` be the chance that the new program is right. To test, and to write again after a reported bug, is better than to submit exactly when

$$\sum_z P(z,\text{bug})\,(1-s_z)\,\big[a(z)-P(\text{right}\mid z,\text{bug})\big] > 0 .$$

With one difficulty, let `p` be the chance that the program is right, and `t̄` the chance of a reported bug if it is wrong. For `φ > 0`, `s < 1`, `0 < p < 1` and `0 < a < 1`, the condition is

$$\frac{p}{1-p} < \frac{\bar t}{\varphi}\cdot\frac{a}{1-a}.$$

With several testers, `φ` is the chance of at least one false alarm. The condition compares only these two policies. If there is no money or time for a new program, a test has no value.

### L4. When workers help

- **Large budgets.** Assume that the workers do not raise the largest `a`. Then the ceiling rises when workers test exactly when `κ_B > 0` (for `0 < a < 1`). Their price does not matter. If an explanation of a worker gives a better repair than the own test of the lead, the workers can raise the ceiling also with `κ_B = 0`, if `κ_C > 0`.
- **More testers in one round.** Take the loop of L1 with a fixed `N`, and money that does not run out. If all `φ_i = 0`, one more tester never makes the loop worse. If `φ_i > 0`, it can, because right programs are thrown away. If money runs out, it can also hurt with `φ_i = 0`, because the money for a new program is gone. This is about a fixed loop. A lead with the best plan can ignore a worker, so for this lead one more worker is never worse.

*Example* for one kind of tester, `a = 0.5, β = 0.2, t = 0.4, φ = 0.2, N = 3`: 1, 2, 3 and 6 testers give 0.551, 0.582, 0.595 and 0.579. Two testers can already be worse than one: `a = 0.5, β = 0, t = 0.6, φ = 0.5, N = 2` gives 0.525 and 0.5225.

### L5. What to ask for

Assume that an explanation changes only the next repair.

- To explain only a reported bug is never worse than to explain every report. So the model has only this form.
- The lead sees a reported bug, will write one repair and then submit, and money has the price `λ`. F costs `Δh` more than R. For one worker, `Δh = h_F − h_R`. For two workers it is twice this value, because we count both reports. The money must pay for the test and the repair in both formats. The repair is right with chance `a_F(z)` or `a_R(z)`. Then F is better than R exactly when

$$\sum_z P(z\mid\text{bug})\,\big(a_F(z)-a_R(z)\big)(1-s_z) > \lambda\,\Delta h.$$

If the lead must select the format before the test, both sides are multiplied by `P(bug)`. For `P(bug) > 0`, the condition is the same.

## What the model does not cover

- A run has one current program. Real agents can keep several.
- A new program does not depend on the old one, except through the repair factor.
- Real tests by one model can repeat the same mistake.
- A false alarm helps the next program as much as a true report.
- The lead can also find bugs that the workers miss.
- All wrong programs of one difficulty get the same score. So the model always prefers a chance of full points to a safe partial score.
- A write can take much longer than a test, but both are one round.

The simulation [tests all these points except the first and the last](lead-team-design.md#outputs).
