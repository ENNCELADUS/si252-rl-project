# Literature review

Search date: December 22, 2026. This review led to the current design. Its claim numbers (N1–N4, P1–P4, H1–H6) and its comments on the method and roadmap refer to the design **before** the review, not to the current [method](method.md) and [roadmap](roadmap.md). The detailed notes are in [`literature-review.sqlite`](literature-review.sqlite). Its overlap values are outcome overlap `ω`, not the `ρ` of the current method. [They cannot be compared with `ρ*`](method.md#task-and-models).

The project is worth doing, but its question, model and first task must change. The broad question is no longer open: a November 2026 paper shows that teams of copies of one cheap model beat a frontier model at equal dollars on **4 of 8** scored tasks ([Wang et al.](https://arxiv.org/pdf/2611.09798)). No paper found tests cheap *and different* models against a true frontier model at equal money *and* time, and none predicts the winner in advance and then checks it. The model has two weak parts. Pass chances spread out like a Beta distribution, not like "able or never able". Overlap between models is about **0.6 to 0.76** on the best available data, not below the 0.084 in the method's example. P1 to P4 are correct as written, but all four build on known ideas, and P3 can reverse under a Beta model. Circle packing is too easy to give five stages. The strongest project measures the team in a pilot, predicts who wins, and tests that prediction on new tasks. It also tests how the best share level changes with budget.

**How to read the evidence.** A linked statement is what a source shows. "Notes calculation" is a number that a research agent computed; it is not peer reviewed. "Report calculation" is a number computed for this report. "Inference" is a conclusion from these. **†** means that only the abstract was read. **‡** means that the result was read in another source that states it. "New" means "not found in this search". No paper was read in full.

## The headline question is taken, but the prediction is not

| Claim | Verdict | What is left |
|---|---|---|
| **N1** Only cheap, different models against one frontier model, at equal money and time, on scored multi-step tasks | **Mostly known** | Different models, a true frontier model, and equal money *and* time in one test |
| **N2** One learned policy decides who works and what to share, under a budget | **Partly known.** Each half exists alone. | The joint decision with a hard budget, compared with an exact optimum |
| **N3** An explicit condition for a team win | **Partly known** | Different members with hidden pass chances against a costlier model, tested as a prediction |
| **N4** Sharing reasoning helps on tight budgets and hurts on large ones | **New as stated.** The first half has indirect evidence against it. | A controlled test of R against F over several budgets, with the reading cost |

**N1.** Wang et al. match dollars and let the frontier model retry in parallel, but their team has identical members, and sharing is not a decision. DiVE uses five different small models that share the best program and its author's notes. It has **16.7% less error** than a 70B model, but it is 7.1% worse than a 122B model. It does not match dollars or beat its own best member significantly (p = 0.26) ([DiVE](https://arxiv.org/pdf/2611.28420)). So the best single cheap model is the baseline that can remove the claim that *diversity* caused a win.

**N2.** BALLAD, a bandit method, already chooses which model writes the next program in scored search ([BALLAD](https://arxiv.org/pdf/2611.17241)). OSC already uses PPO to choose message content with a communication cost, in question answering ([OSC](https://arxiv.org/pdf/2509.04876)).

**N3.** One paper uses the same "shared fate with chance ρ" law and derives an equal-budget threshold `ρ*` for identical agents with majority vote ([Attention Tax, Handoff Tax](https://arxiv.org/pdf/2610.06069)). Wang et al. give an inequality in price and budget.

**N4.** No study found separates result from reasoning on a scored task.

All five of the nearest papers appeared between October and December 2026. Repeat the search before you submit.

## Real models fail together, and "stuck" is a matter of degree

**Pass chances.** On each single problem, failure falls exponentially with attempts. Across problems, the pass chance varies widely, and scaled Beta-binomial distributions fit it well ([Schaeffer et al.](https://arxiv.org/abs/2502.17578)). In a notes calculation on [public samples](https://huggingface.co/datasets/ScalingIntelligence/monkey_business), a Beta model beat the two-point model in **9 of 10 fits**. These cover five model-task pairs. The fitted `a` is also not a constant: for one model on MATH it rose from **0.54 at 10 attempts to 0.82 at 100**.

"Never able" is still a fair description of hard code problems: 62% to 76% of CodeContests problems had no success in 10,000 attempts, against 1.6% on MATH. These are 2024 open models.

**Overlap.** In a notes calculation on [SWE-bench Verified results](https://github.com/SWE-bench/experiments/tree/main/evaluation/verified), the median `ρ` between models from different companies was **0.76**. It was 0.60, a low-side value, after removing every issue that no model solved. The same model run twice gave **0.70 to 0.78**. So a different company added almost no diversity. Other work agrees that model errors are correlated ([Kim et al.](https://arxiv.org/abs/2506.07962)).

On the other side, with a perfect selector, ten small coding models together solve up to 83% more problems than the best one, with more attempts in total ([Vallecillos-Ruiz et al.](https://arxiv.org/abs/2510.21513)).

**Sharing.** Sharing with a scorer helps when the budget is large enough: three communicating agents matched 13 independent ones on one benchmark. In the same paper, independent agents led below about 400K output tokens per agent ([Park et al.](https://arxiv.org/abs/2609.21032)). Sharing also makes agents alike. In 32-agent swarms, full visibility led early (0.691 against 0.633 for a sparse network) and trailed later (0.697 against 0.713) ([Cao et al.](https://arxiv.org/abs/2612.10221)). These agents shared programs, scores and notes together, so **level R can raise overlap too**. The method gives this effect only to F.

**Attempts and stages.** A fresh call from the best solution so far is a well-tested design ([Hill Sampling](https://arxiv.org/abs/2609.25510)). Progress does come in jumps, but improvements become rarer and smaller ([Frontier-Eng](https://arxiv.org/abs/2604.12290)). Equal `a` and `q` at every stage is therefore not realistic.

## The proofs are right, but known or narrower than they look

| # | Correct as written? | Known? | Under a Beta pass chance |
|---|---|---|---|
| **P1** | Yes, for the same abilities | Special case of the [Barlow–Proschan principle](https://ajms.ksu.edu.sa/sites/ajms.ksu.edu.sa/files/imce_images/4._w._s._griffith.pdf)‡ | The formula `G(ρ)^m` becomes empty, because every model passes in the end. The inequality survives at every budget if reading is free. |
| **P2** | Yes | New formula, published idea | Survives for one stage at a stated number of attempts |
| **P3** | Yes, for continuous `x` | Standard crossing argument; the exact condition was not found | **Fails in general.** The order can reverse. |
| **P4** | Yes | Special case of [Gross 1956 and Fox 1966](https://business.columbia.edu/sites/default/files-efs/pubfiles/4071/federgruen_greedy_procedure.pdf)‡ | Survives for any pass-chance distribution at `ρ = 0` |

**P1.** The notes give a stronger form: with free reading and unchanged pass chances, sharing is at least as good at *every* budget and round limit. The argument does not use the two-point model, so it also repairs P1 under a Beta model (inference; check the proof). The condition "same abilities" is essential. In a notes calculation, a team forced to use F with full overlap finishes with chance 0.168; no sharing gives 0.424.

**P2.** Under a Beta model, replace `G(0)` and `max a_i` by the pass chances of the team at `n` attempts with no overlap and with full overlap. The pass chance is still linear in `ρ`, so one threshold remains (report derivation). The threshold depends strongly on the frontier model. In the method's example with three models at 0.7, `ρ*` is 0.08 for `A = 0.95`, 0.45 for `A = 0.85` and 0.82 for `A = 0.75`. **At an overlap of 0.7, the team wins on quality only if the frontier model is less than about 0.08 better than one cheap model.**

**P3.** The notes give an example with a cheap Beta(1, 3.34) model, a frontier Beta(0.31, 0.27) model and a price ratio of 2.8. A report calculation confirms it: the frontier model leads at one frontier attempt (0.53 against 0.46), the curves cross at **about two**, and the cheap model leads at four (0.77 against 0.70). This is the opposite order to P3. This is possible, not proven typical. The notes' rule for small budgets, `r` times the mean pass chance, picks the wrong side here. For continuous budgets the correct rate is `r·E[ln(1/(1−p))]`.

P3 also fails for whole attempts when the budget cannot pay for one frontier call.

**P4.** For a fixed budget with unequal prices, the correct index is `ln(1/(1−p))/c`, not `p/c` (notes derivation). A leftover budget can still break it.

The notes also prove two results that look new: greedy is optimal for two models at any overlap, and for any number at full overlap. **Both need the two-point model** (report calculation). Take two equally likely stage types, easy and hard. Model 1 passes with chance 1 on easy and 0 on hard. Model 2 passes with chance 0.7 and 0.2. Greedy tries model 1 first (0.5 against 0.45) and reaches 0.60 after two attempts. Two attempts of model 2 reach **0.635**. One bound does not need that model: with equal prices and one stage, greedy always gets at least `1 − 1/e` of the best pass chance, for any dependence between models.

## The planned experiment would mostly measure the optimizer

**Task.** In a notes calculation on circles in L-shaped, star and comb containers, a standard optimizer reached a median of **94.9% to 100%** of the reference from one random start, and 98.9% to 100% from five. The 80%, 90% and 95% stages are therefore one stage: "write a working optimizer". In a published run, a plain seed solver had already beaten all ten old records that the run later improved ([Sander](https://arxiv.org/abs/2609.05093)). Generated scheduling problems gave a wider ladder: simple rules reached 50% to 83%, and two seconds of annealing reached about 97%. A strong model can still write annealing in its first attempt.

**Baselines.** At a $20 budget, simple sequential sampling matched or beat a leading evolution system on **6 of 9** problems ([Gideoni et al.](https://arxiv.org/abs/2602.16805)). The roadmap's methods 1 and 2 are good frontier baselines, but others are missing (change 5 below). The cut list also drops method 3, the best single cheap model. Without it, the value of the *team* is unknown.

**Budget.** At [list prices](https://platform.claude.com/docs/en/about-claude/pricing) and the roadmap's token counts, one Fable 5.2 attempt costs as much as 4 Sonnet 5.6 attempts or **80 Haiku 5.5 attempts** (notes calculation). The P3 example uses 4. The crossing point can be outside both planned budgets.

**Statistics.** With 100 tasks, equal quality, and a standard deviation of 0.3 in the paired difference, the chance to show "at least as good" within 5 points is only **0.38**. It is 0.82 with 300 tasks (notes calculation; the real deviation is unknown).

**Learning methods.** On small random problems, a trained recurrent policy beat posterior sampling with few episodes (156 against 138 at 10) and lost with many (1,914 against 1,940 at 100) ([RL²](https://arxiv.org/abs/1611.02779)). One allocation study found that, without a prior from a related model, no tested policy beat equal turns ([Bae](https://arxiv.org/abs/2611.06372)).

| # | Verdict | Reason and required change |
|---|---|---|
| **H1** Models get stuck | **Supported in a weak form; the test is not sound** | Failures do lower the pass chance. But variable pass chances do this with no "stuck" state, so beating `a = 1` proves little. Compare two-point, Beta, and Beta plus "never" on held-out attempts. |
| **H2** Overlap is below `ρ*` | **Contradicted for `ρ* ≈ 0.08`; open if `A` is close to `a`** | All overlap found is about 0.4 to 0.9. Not measured on the project's models or tasks. |
| **H3** Price wins on tight budgets, diversity on large ones | **Doubtful in both halves** | High overlap weakens the diversity win. In Wang et al., the cheap teams lost at the price of one frontier agent and won at the price of five on two tasks. |
| **H4** Reasoning helps on tight budgets and hurts on large ones | **Open; best empirical claim** | Related evidence points both ways at small budgets. The project's own example used free reading. |
| **H5** PSRL needs fewer tasks than PPO | **Open; may be false** | PPO learns the prior in the simulator. Report simulator episodes and real tasks separately. |
| **H6** PPO transfers to real models | **Open; one team cannot show it** | Transfer is shown inside the training distribution, not outside it. Use 4 to 6 real teams. |

## Seven conflicts between the notes, and how they resolve

**1. Is high overlap real, or an effect of difficulty?** The realism notes measure about 0.6 to 0.76. The experiment notes warn that varying difficulty lifted a true 0.05 to an estimated **0.23**. Both are right about different quantities. *Raw overlap* includes shared difficulty. *Residual overlap* is what remains after difficulty is removed. For P2 on one stage, raw overlap is the correct input, because it gives the true chance that any member passes. In a report calculation with the same difficulty spread, that chance matches an overlap of 0.21, close to the "inflated" 0.23. So rejecting H2 on raw overlap is not an error. Residual overlap shows what the models share beyond difficulty. With a difficulty spread three times larger, a true 0.05 gives a raw value of 0.59. Difficulty alone can therefore explain most of the SWE-bench number, which fits the finding that a model overlaps with itself as much as with others. Report both values. Do not use `G^m` for whole tasks when difficulty is shared between stages.

**2. Which source owns P4?** The novelty notes cite Gittins and Weitzman through [Bae](https://arxiv.org/abs/2611.06372). The mathematics notes cite Gross and Fox, who match the statement directly. Gittins is the bandit reading of the same rule. Weitzman's result opens each box once, so it is only related. All agree that P4 is not new.

**3. Is P2 new?** The mathematics notes found no equal threshold, but they did not search papers on language models. The novelty notes did, and found a close one. Cite it, and call P2 an extension.

**4. Does the planner have a job?** The mathematics notes say that overlap alone costs greedy at most about 0.5%. That holds for the two-point model. In a report calculation with random Beta teams and up to 8 attempts, greedy lost up to **5.7%** (300 teams of three at full overlap; 36 were not optimal). So shared difficulty gives the planner more to do, but still little. Another study found no reliable gain from three-step planning ([BCOS](https://arxiv.org/abs/2612.14209)†).

**5. Is sharing good or bad at small budgets?** Cao et al. find dense sharing ahead early. Park et al. find it behind. The tasks and team sizes differ, and neither tests R against F. This stays unresolved, so keep the direction of H4 open.

**6. How many attempts per pair in the pilot?** The experiment notes keep 10. The realism notes ask for 50 to 100, because 10 attempts cannot separate "never" from "below 0.1". Do both: 10 for all pairs, and 50 to 100 for about 50.

**7. How large is the price ratio?** List prices give 80 for Haiku 5.5. Billed costs in the [SWE-bench data](https://github.com/SWE-bench/experiments/tree/main/evaluation/verified) gave only **1.7** for Haiku 4.5 against Opus 4.6. Neither number transfers. Use billed cost per attempt from the pilot.

## Design changes, ranked by importance

| Rank | Change | What it protects |
|---|---|---|
| **1** | **Use Beta pass chances and a stage difficulty that all models share** in the simulator, planner, PSRL and PPO. Keep the two-point model as a special case for proofs. Cover raw `ρ` up to 0.9 and `A − a` down to 0. Let R raise overlap too. | P1–P3, H1–H3, H5, H6 |
| **2** | **Replace circle packing** with 10 to 20 types of generated scheduling and routing problems with unusual rules. Measure stages by the gap closed between a simple baseline and the reference, and set the levels from pilot scores. Drop a family if a standard solver passes the last two stages. | Every real-model result |
| **3** | **Change the main claim to a tested prediction.** Measure pass chances, overlap, price and reading cost in the pilot. Fix the predicted winner. Then test it on new tasks. | N1, N3 |
| **4** | **Make R against F the leading experiment.** Use the same starting solutions, a no-sharing arm, the real reading cost, and at least four budgets, one of them very small. | N4, H4 |
| **5** | **Fix the baselines.** Keep method 3 in every version. Add a team of copies of the best cheap model, frontier best-of-n, frontier refinement with feedback, and a simple adaptive rule. Give the best cheap model the same feedback options. | N1, H3 |
| **6** | **Redesign the pilot.** Use two attempt depths. Measure the overlap of each model with itself. Fit `ρ` with and without difficulty. Add a direct test: does at least one cheap model pass more stages than the frontier model for the same number of attempts? Test 5 to 6 cheap models from at least three companies. | H1, H2 |
| **7** | **Check the value of planning early.** Compare the exact planner with the simple rule in the simulator. If the gap is small, report that and reduce the PPO work. | H5, H6 |
| **8** | **Reduce the theory claims.** Cite P1 and P4. Give short proofs of P2 and P3 at a stated number of attempts. Put the proof effort into when F beats R, and into where greedy fails. | P1–P4 |
| **9** | **Strengthen the statistics.** Plan 200 to 300 tasks for the main comparisons. Name these comparisons and the largest task number before the run. Resample whole task sequences for PSRL and PPO. | H3–H6 |
| **10** | **Account for all cost and time.** Count failed calls, thinking tokens and scoring CPU. Report rounds, and time computed for a fixed parallel limit, next to measured time. | N1 |

Keep the exact scorer, the fresh attempts from the best solution, and the −5 point margin.

## Related work

"Sections" means the abstract and the main or cited sections. "Passages" means the abstract and selected passages.

| Paper | What it shows | What it leaves open for this project | Read |
|---|---|---|---|
| [Test-Time Compute Scales Better with Parallel Agent Teams](https://arxiv.org/abs/2611.09798) (Wang et al., 2026) | Teams of one cheap model beat a frontier model at equal dollars on 4 of 8 tasks | Different members, equal time, sharing as a decision | Sections |
| [Diversity over Scale (DiVE)](https://arxiv.org/abs/2611.28420) (Nananukul, Kejriwal, 2026) | Five different small models beat a 70B model and lose to a 122B model | True frontier model, equal dollars | Sections |
| [BALLAD](https://arxiv.org/abs/2611.17241) (Verma et al., 2026) | A bandit chooses the model in scored search and cuts cost | Sharing choice, hard money limit | Sections |
| [Attention Tax, Handoff Tax](https://arxiv.org/abs/2610.06069) (Anchan, Sen, 2026) | The same shared-fate law, with a `ρ*` at equal budget | Different members, prices, a stronger opponent | Sections |
| [Phase Transition for Budgeted Multi-Agent Synergy](https://arxiv.org/abs/2601.17311) (Liu et al., 2026) | Budget thresholds for a team win, with shared failures and lossy messages | Different agents, real models | Passages |
| [Scaling Discovery through Test-Time Communication](https://arxiv.org/abs/2609.21032) (Park et al., 2026) | Sharing helps on scored multi-step tasks and fails on small budgets | Different models, R against F | Sections |
| [Full Visibility Makes Agent Swarms Converge Prematurely](https://arxiv.org/abs/2612.10221) (Cao et al., 2026) | Dense sharing leads early and trails later | Separation of result and reasoning | Sections |
| [Think More or Read More?](https://arxiv.org/abs/2610.23246) (Nguyen et al., 2026) | Reading peers costs reasoning room; best group size under a token budget | Scored search with a verifier | Passages |
| [What Should Agents Say? (PACT)](https://arxiv.org/abs/2606.05304) (Huang et al., 2026) | No fixed message content is always best | Dependence on budget | Passages |
| [OSC](https://arxiv.org/abs/2509.04876) (Zhang et al., 2025) | PPO chooses message content with a communication cost | Scored search, choice of model | Passages |
| [Multi-LLM AB-MCTS](https://arxiv.org/abs/2503.04412) (2025) | Thompson sampling chooses the model, and a new answer or a refinement | Cheap-only team, money limit | Passages |
| [Squeeze Evolve](https://arxiv.org/abs/2604.07725) (Maheswaran et al., 2026) | Mixing cheap and expensive models cuts API cost by up to about 3 times | A team with no expensive member | Passages |
| [Compute Allocation for Self-Evolving LLMs](https://arxiv.org/abs/2605.29268) (Xing et al., 2026) | A bandit allocates calls between search paths | Several models, sharing | Sections |
| [Allocation study with a verifier](https://arxiv.org/abs/2611.06372) (Bae, 2026) | A good prior matters; without it no tested policy beats equal turns | Overlap, sharing, several stages | Sections |
| [How Do Large Language Monkeys Get Their Power (Laws)?](https://arxiv.org/abs/2502.17578) (Schaeffer et al., 2025) | Pass chances vary widely between problems; Beta-binomial fits | Several models with overlap | Sections |
| [Correlated Errors in Large Language Models](https://arxiv.org/abs/2506.07962) (Kim et al., 2025) | Models fail alike; better models are more alike | Repeated attempts, scored search | Sections |
| [Hill Sampling for Test-Time Scaling](https://arxiv.org/abs/2609.25510) (Beck et al., 2026) | Independent edits of the best program are a strong method | Teams, choice of model | Sections |
| [Simple Baselines are Competitive with Code Evolution](https://arxiv.org/abs/2602.16805) (Gideoni et al., 2026) | Simple sampling often matches complex search at equal money | Cheap teams against a frontier model | Sections |
| [Greedy resource allocation](https://business.columbia.edu/sites/default/files-efs/pubfiles/4071/federgruen_greedy_procedure.pdf) (Federgruen, Groenevelt) | Greedy is optimal for separable concave gains; the source for P4 | Overlap between models | Statement; Gross and Fox‡ |
| [Redundancy Results for Continuum Structure Functions](https://ajms.ksu.edu.sa/sites/ajms.ksu.edu.sa/files/imce_images/4._w._s._griffith.pdf) (Griffith, 1997) | States the Barlow–Proschan principle; the source for P1 | Budgets, prices, change in overlap | Statement; original‡ |

## Conclusion

The two weak parts of the model point the same way. If most overlap is shared difficulty, a hard stage is hard for everyone. The useful question is then whether the frontier model's lead on hard stages is worth its price (inference). The pilot can answer that with one plot: the pass chance per dollar for each model, on easy and on hard stages.

Much remains unknown. No source found measures Haiku 5.5, Sonnet 5.6 or Fable 5.2 on repeated attempts, overlap on scored optimization, or the separate effect of shared reasoning on a scored task. The derivations and calculations by the agents need an independent check before the project uses them.
