# Results

What we found, by [roadmap](roadmap.md) item. Symbols are defined in the [method](method.md). The numbers come from `results/results.sqlite`.

## Item 2: skills and overlap on public data

**Data.** [Monkey Business](https://huggingface.co/datasets/ScalingIntelligence/monkey_business) has 10,000 attempts per problem for 14 pairs of a task and a model. The models are Llama 3 and Gemma, from 2024. We left out the Pythia models, because they are much weaker. `data/monkey_business.csv` keeps only the number of passes per problem.

### H1 holds: pass chances vary widely, and a Beta law fits them best

We fitted each law on 10 random attempts per problem. Then we scored it on the next 100 attempts of the same problems, and compared its predicted pass chance at 1,000 attempts with the measured one. All laws use the same attempts. We repeated this for 20 random draws. The table shows the mean over the 14 pairs.

| Law of pass chances | Mean log score per attempt (higher is better) | Mean error of the pass chance at 1,000 attempts | The same error, from 20 problems only |
|---|---|---|---|
| One constant chance | −0.343 | 0.37 | 0.40 |
| Able or never able | −0.301 | 0.23 | 0.31 |
| **Beta** | **−0.169** | **0.09** | **0.21** |
| Beta, and a share that never passes | −0.169 | 0.09 | 0.24 |

Beta has a clearly better score than the two simple laws for 13 of 14 pairs. For Gemma-2B on CodeContests, all laws are equal. It passes 2 of 10,000 attempts on average, so only 3 of 20 draws had any pass to fit. A share that never passes does not improve the score, so the simulator uses the plain Beta law.

![Fits on 10 attempts per problem against all recorded attempts](figures/public-data-fit.png)

**Limit of the Beta law.** It is not exact. From 10 attempts it is 3 to 16 points too low at 1,000 attempts on MATH, and 5 to 14 points too high on MiniF2F, where half of the problems were never solved.

**Few problems are a larger limit.** The last column fits on 20 problems and tests on the others, as in one half of the [real test](roadmap.md#small-test-on-real-models). On MATH the error is 0.04 to 0.15. On CodeContests it is 0.2 to 0.5, except that Gemma-2B is worse. Up to half of the CodeContests draws had no pass at all for Gemma-7B and Llama-3-8B.

### Realistic skills

Fits on all 10,000 attempts per problem:

| Task | Models | `α` | `β` |
|---|---|---|---|
| CodeContests (code) | 4, without Gemma-2B | 0.03–0.04 | 0.35–4.8 |
| MiniF2F (formal proofs) | 2 | 0.06 | 0.28–0.34 |
| MATH | 5 | 0.31–0.38 | 0.41–2.8 |
| GSM8K (easy math) | 2 | 1.0–1.6 | 0.17–0.34 |

In this data, `α` changes mostly with the task, and `β` with the model. On MATH, the largest and the smallest model have almost the same `α` (0.38 and 0.31), but their mean pass chances are 48% and 9%. By [P3](method.md#results-to-prove), `α` decides who wins on large budgets. So the lead of a stronger model there can be small.

### Realistic overlap: `ρ` is about 0.7 to 0.95

The **measured `ρ`** is the value that explains how often two models both fail after `n` attempts each. It uses the measured pass chances, and no Beta law. Full overlap means that both models have the same order of difficulty. As in the [method](method.md#task-and-models), it includes the difficulty that all models share.

| Pairs | 1 attempt | 10 | 100 | 1,000 |
|---|---|---|---|---|
| MATH, Llama with Gemma (6) | 0.73–0.90 | 0.76–0.92 | 0.73–0.89 | 0.70–0.95 |
| MATH, same company (4) | 0.84–0.90 | 0.84–0.88 | 0.81–0.92 | 0.76–0.91 |
| CodeContests, Llama with Gemma (3) | 0.84–0.97 | 0.87–0.94 | 0.81–0.96 | 0.75–0.90 |
| CodeContests, same company (3) | 0.89–0.94 | 0.90–0.96 | 0.84–0.94 | 0.76–0.88 |
| MiniF2F, same company (1) | 0.64 | 0.80 | 0.92 | 0.93 |

The table leaves out Gemma-2B on CodeContests and the pair on GSM8K, because they have too few passes or failures.

**Accuracy.** We simulated 200 datasets of this size with a known `ρ`. The mean estimate is within 0.015 of the true value. For a true `ρ` of 0.85 and 100 attempts, 95% of the estimates are between 0.66 and 0.99. So one pair is uncertain, but all pairs together show a high overlap.

- **A second company adds little diversity.** Its models overlap almost as much as models of the same company.
- **`ρ` changes with the number of attempts, but it stays high.** On MATH it changes little. On CodeContests the mean falls from 0.91 to 0.82 between 1 and 1,000 attempts. On MiniF2F it rises.

### The overlap law is only an approximation

- A Gaussian copula fits the attempts of single problems better than our law. At 100 attempts per problem it wins in 98% of the draws, by 0.6 to 38 units of log likelihood for a pair. Its correlation is 0.70 to 0.98.
- The `ρ` with the maximum likelihood falls when attempts are added, for example from 0.85 to 0.61 for Gemma-2B with Gemma-7B on MATH. So it is not the same number as the measured `ρ`. Do not use it for the maps.
- Maximum likelihood is still a good way to predict joint failures. The table shows the mean error of the chance that both models fail, for the 17 pairs.

| Predict from | 10 attempts, for 100 | 100 attempts, for 1,000 |
|---|---|---|
| Our law, fitted `ρ` | **0.043** | **0.023** |
| Gaussian copula | 0.043 | 0.028 |
| Full overlap | 0.053 | 0.036 |
| No overlap | 0.060 | 0.051 |

We keep our law, because the planner needs only joint failures, and it predicts them as well as the copula. The [wrong-model test](roadmap.md#simulation) uses the copula.

### What this means for the next items

- **Maps (item 5):** use `α` from 0.03 to 1.6, `β` from 0.15 to 5, and `ρ` from 0.65 to 0.95.
- **Real test (item 10):** 20 problems with 10 attempts are enough to choose the law. They are not enough to predict large budgets if most problems are hard. Choose stages that the cheap models pass often enough, or record more starting points.
- **Not known:** the values for current models, and for scheduling and routing problems. Item 10 measures them.
