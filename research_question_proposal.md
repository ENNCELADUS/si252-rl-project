# Research Question & Problem Formulation: Budgeted Parallel Collaboration of Heterogeneous Small Coding Agents

**Course:** SI252 Reinforcement Learning — Course Project (*Networked Model Collaboration*)  
**Status:** Problem formulation locked; RL solver formulation and benchmark selection pending literature review  
**Final Submission Deadline:** January 10, 2027 (code, written report, 10–20 slides)

---

## 1. Proposed Title

**Primary Title:**  
> **Divide, Communicate, and Integrate: When Can Parallel Heterogeneous Small Coding Agents Outperform a Single Frontier LLM under Cost and Latency Budgets?**

**Alternative Titles:**
- *Scaling Boundaries of Networked Coding Agents: When Can Budget-Constrained Heterogeneous Small LLMs Outperform a Single SOTA Model?*
- *Context Scaling vs. Communication Loss: Budgeted Parallel Collaboration of Heterogeneous Small Models for Repository-Level Coding*

---

## 2. Project Summary

Modern software engineering tasks often span large, multi-file codebases. A single state-of-the-art (SOTA) frontier LLM benefits from global shared context—incurring zero internal communication loss—but faces high inference cost, high sequential wall-clock latency, and performance degradation as context length grows. In contrast, a network of lower-cost, frozen heterogeneous small coding agents (e.g., Gemini Helium, ChatGPT Terra, Claude Sonnet) can divide a codebase into coupled modules, execute modules in parallel with bounded local contexts, and specialize across subtask types. However, this division of labor introduces inter-agent communication costs, context-compression information loss, and cross-module interface mismatches during integration.

This project investigates **under what conditions** a network of heterogeneous small coding agents outperforms a single frontier SOTA model across three performance measures: **end-to-end integration test pass rate (Quality)**, **total compute and communication cost (Cost)**, and **end-to-end parallel completion time (Wall-Clock Latency)**. We model multi-module coding as a budgeted orchestration problem over a task dependency graph, where an external reinforcement learning (RL) orchestrator jointly controls module-to-model assignment, inter-module communication granularity, and targeted post-integration repair. Combining analytical scaling conditions with real multi-file coding benchmark experiments via LLM APIs, we aim to map the 3D Pareto frontier and identify the phase-transition boundaries governed by task scale/context length, parallel speedup, module coupling, and compute/communication budget limits.

---

## 3. Motivation & Core Research Questions

The SI252 project prompt asks when a network of budget-constrained, heterogeneous small models with costly communication can outperform a single large model ("three cobblers outwitting Zhuge Liang", or 100,000 laptops versus a supercomputer). Repository-level coding is an ideal testbed for this question for three reasons:

1. **Natural Graph & Parallel Structure:** Multi-file software tasks decompose into coupled modules with explicit interfaces and dependency edges.
2. **Sharp Fundamental Trade-Off:** A single SOTA model avoids internal communication loss but degrades under long contexts and runs sequentially; parallel small agents keep local contexts short and cut wall-clock latency, but pay communication costs and suffer interface drift when context is compressed.
3. **Executable, Verifiable Feedback:** Compilers, unit tests, and integration tests provide concrete pass/fail feedback for both evaluation and iterative RL repair.

### Research Questions

- **RQ1 (Scaling & Phase-Transition Boundaries):** As task scale/context length $L$, module count $M$, and coupling density $|E|$ grow, under what compute and communication budgets does parallel collaboration of heterogeneous small coding agents outperform a single SOTA model on Quality, Cost, and Wall-Clock Latency?
- **RQ2 (Communication Cost vs. Information Loss):** How does inter-agent context compression (e.g., no sharing, interface contracts only, structured summaries, or full module context) trade token cost against cross-module interface misalignment?
- **RQ3 (Role of Heterogeneity & Adaptive RL Orchestration):** How much additional gain comes from an RL orchestrator that adapts module assignment, communication granularity, and post-integration repair to task structure—compared against a static multi-agent pipeline or homogeneous small models?
- **RQ4 (Empirical Pareto Frontier):** On real multi-file coding benchmarks evaluated with live LLM APIs, where do the empirical Pareto frontiers of the small-agent network and the single SOTA model intersect, and do the observed regimes match theoretical predictions?

---

## 4. Solver-Agnostic Problem Formulation

To keep the research problem rigorous before locking in a specific RL algorithm, we separate the **problem-level mathematical model** (fixed now) from the **RL orchestration solver** (to be finalized after literature review).

### 4.1 Task Dependency Graph

Represent a multi-module coding task as a dependency graph $G = (V, E)$:
- Each node $v \in V$ ($|V| = M$) is a code module or subtask with feature vector $\phi_v$ (e.g., module type, complexity) and local context size $L_v$.
- Total task context scale is $L = \sum_{v \in V} L_v + L_{\text{shared}}$.
- Each edge $e = (u, v) \in E$ represents an interface, type, or data dependency between modules $u$ and $v$. Graph coupling density (e.g., $|E|$ or average degree $\bar{d}$) captures coordination difficulty.

### 4.2 Competing Systems

1. **Single Frontier SOTA Model ($m_{\text{big}}$):**
   - Processes the full task context $L$ in a shared context window with **zero internal communication cost and zero internal interface mismatch**.
   - Exhibits context-length-dependent pass probability $P_{\text{big}}(L)$ (which decays at large $L$), high total token cost $C_{\text{big}}(L)$, and sequential wall-clock latency $T_{\text{big}}(L)$.

2. **Network of Frozen Heterogeneous Small Coding Agents ($\mathcal{M} = \{1, \dots, K\}$):**
   - Each model $m \in \mathcal{M}$ (e.g., Gemini Helium, ChatGPT Terra, Claude Sonnet) is treated as a frozen black-box agent with:
     - Module-dependent local success probability $p_m(v, L_v)$ (capturing **heterogeneous specialization** across module types and higher reliability at short local context $L_v \ll L$),
     - Compute cost $c_m(L_v)$ per invocation (much lower than $m_{\text{big}}$),
     - Inference latency $\tau_m(L_v)$.

### 4.3 Communication Granularity & Information Loss

Along each dependency edge $e = (u, v) \in E$, the orchestrator selects a discrete communication level $k_e \in \{0, 1, \dots, \bar{k}\}$, for example:
- $k_e = 0$: No cross-module context shared (minimum cost, maximum misalignment risk),
- $k_e = 1$: Interface signatures / API contracts only,
- $k_e = 2$: Contracts plus natural-language / AST behavioral summaries,
- $k_e = \bar{k}$: Full cross-module code context (maximum communication cost, minimum information loss).

Each communication level $k_e$ incurs:
- **Communication cost** $c_{\text{comm}}(e, k_e)$ (additional prompt/output tokens and serialization overhead, increasing in $k_e$),
- **Communication latency** $\tau_{\text{comm}}(e, k_e)$,
- **Residual information loss / interface mismatch probability** $\epsilon_e(k_e) \in [0, 1]$ (monotonically decreasing in $k_e$).

### 4.4 Orchestration Lifecycle & Budget Constraints

Execution proceeds over rounds $t = 0, 1, \dots, T_{\max}$ subject to a total compute budget $B^{\text{comp}}$ and communication budget $B^{\text{comm}}$ (or a combined monetary/token budget $B = B^{\text{comp}} + B^{\text{comm}}$):
1. **Initial Parallel Assignment & Communication ($t = 0$):** Assign each module $v \in V$ to a small model $a_v \in \mathcal{M}$ and assign each dependency edge $e \in E$ a communication level $k_e$. All modules execute in parallel (respecting any topological stages).
2. **Integration & Verification:** Merge module outputs and run executable unit tests (local module checks) and integration tests (cross-module interface/end-to-end checks).
3. **Targeted Post-Integration Repair ($t \ge 1$):** If integration fails and budget remains, the orchestrator observes the test feedback and chooses an action:
   - Re-implement or patch a failing module $v$ with a selected model $m \in \mathcal{M}$,
   - Upgrade communication level $k_e' > k_e$ along a conflicting edge $e$ to resolve information loss and re-sync adjacent modules, or
   - Terminate and submit the current codebase.

### 4.5 Three Performance Measures

For any orchestration policy $\pi$ on task $G$:
1. **Quality ($Q(\pi; G)$):** End-to-end integration test pass rate, $\mathbb{P}(\text{all module and integration tests pass})$.
2. **Total Cost ($C(\pi; G)$):** Cumulative compute and communication cost across all rounds,
   $$C(\pi; G) = \sum_{t=0}^{\tau} \left( \sum_{v \in \mathcal{V}_t} c_{a_{v,t}}(L_{v,t}) + \sum_{e \in \mathcal{E}_t} c_{\text{comm}}(e, k_{e,t}) \right),$$
   subject to $C(\pi; G) \le B$ (or separate compute/communication caps).
3. **Wall-Clock Latency ($T(\pi; G)$):** End-to-end parallel critical-path latency,
   $$T(\pi; G) = \sum_{t=0}^{\tau} \left( \max_{v \in \mathcal{V}_t} \tau_{a_{v,t}}(L_{v,t}) + \tau_{\text{comm}, t} + \tau_{\text{test}, t} \right).$$

**Definition of Outperforming:** The small-agent network outperforms $m_{\text{big}}$ in a task regime if it either (a) strictly Pareto-dominates $m_{\text{big}}$ in $(Q, -C, -T)$, or (b) achieves strictly higher integration pass rate $Q$ under matched total cost ($C \le C_{\text{big}}$) and/or matched wall-clock latency ($T \le T_{\text{big}}$).

---

## 5. Theoretical Analysis Plan & Testable Hypotheses

To answer *under what conditions* the network wins, we will derive clean analytical bounds under a stylized probabilistic model of local module reliability and edge alignment, then test those predictions empirically.

### Analytical Structure (First-Order Decomposition)

In a single-round parallel pass without repair, end-to-end success requires both local correctness on all $M$ modules and interface alignment on all $|E|$ dependency edges (under conditional independence as a first-order baseline, to be relaxed in analysis):
$$Q_{\text{net}}^{(0)}(\mathbf{a}, \mathbf{k}) \approx \left( \prod_{v \in V} p_{a_v}(v, L_v) \right) \left( \prod_{e \in E} \big(1 - \epsilon_e(k_e)\big) \right).$$
Comparing this (and its multi-round repair extension) against $P_{\text{big}}(L)$ yields explicit threshold conditions linking:
- Single-model context decay rate as $L$ increases,
- Local gain from splitting $L \to L_v \approx L/M$ plus heterogeneous specialization $\max_m p_m(v, L_v)$,
- Coordination penalty $\sum_{e \in E} \log\frac{1}{1 - \epsilon_e(k_e)}$ as a function of coupling $|E|$ and communication budget $B^{\text{comm}}$,
- Parallel speedup factor (scaling with $M$ up to critical-path and integration-round overhead).

### Core Hypotheses

- **H1 (Scale Crossover):** For small contexts $L < L^\star$, the single SOTA model dominates on Quality because it avoids inter-agent communication loss. Beyond a scale threshold $L > L^\star$, long-context degradation and sequential latency erode $m_{\text{big}}$, allowing parallel heterogeneous small agents to dominate on the $(Q, C, T)$ Pareto frontier.
- **H2 (Coupling & Communication Collapse):** Even at large scale $L$, when cross-module coupling $|E|$ exceeds a critical threshold relative to communication budget $B^{\text{comm}}$, compressed handoffs trigger cascading interface mismatches, causing the small-agent network to underperform $m_{\text{big}}$.
- **H3 (Adaptive Communication & Repair Gain):** Concentrating communication budget on high-coupling edges and using test-driven targeted repair recovers a large fraction of the interface-mismatch gap at much lower cost than full-context broadcasting.
- **H4 (Heterogeneity Advantage):** Routing diverse submodules to specialized heterogeneous small models outperforms any homogeneous small-model network of equal cost, especially when module error profiles are weakly correlated.

---

## 6. Role of RL & Candidate Formulations (Pending Literature Review)

**Fixed Design Choice:** The underlying small coding models remain **frozen black-box APIs** (no weight fine-tuning). RL acts as an external **orchestrator** that learns how to assign modules, allocate communication granularity, and direct post-integration repair under budget constraints. Because primary experiments rely on real LLM API calls, **high sample efficiency** (low-dimensional state/feature representation) is a hard requirement.

After the literature review, we will select one primary formulation from the following three SI252-aligned candidates:

| Candidate Formulation | What It Optimizes | Key Strengths | Main Trade-Off | SI252 Alignment |
| :--- | :--- | :--- | :--- | :--- |
| **1. Low-Dimensional Constrained MDP (CMDP) + Primal-Dual** | Joint initial assignment, edge communication levels, and multi-round repair under explicit compute/comm budgets | Dual variables directly give shadow prices of compute and communication; cleanly handles multi-round repair | Requires compact state abstraction to stay sample-efficient on real APIs | Directly listed in Course Project prompt |
| **2. Budgeted Contextual Bandit (Bandits with Knapsacks / LinUCB / TS)** | Task-conditioned choice of collaboration configuration (assignment + communication protocol) under budget constraints | Highest sample efficiency for finite real API task budgets; clean regret theory | Collapses multi-round repair dynamics into coarse arms unless paired with a lower-level rule | Direct extension of HW7 (UCB1, TS, Gradient Bandit) |
| **3. POMDP / Belief-State Fault Localization** | Post-integration repair when failing tests do not cleanly reveal whether a bug is local or caused by cross-module communication loss | Models hidden fault attribution and value of information (debug vs. re-communicate) explicitly | Harder to scale exact belief updates to large dependency graphs | Direct extension of HW6 (HMMs, belief states, value of sensing) |

---

## 7. Experimental Design (Real API-First)

### Primary Evaluation: Real Multi-File Coding Benchmarks

- **Task Suite:** Multi-file / repository-level coding tasks with executable unit and integration tests (exact benchmark/subset to be finalized after literature review, e.g., SWE-bench subsets or modular multi-file project benchmarks stratified by context length $L$ and cross-file coupling $|E|$).
- **Models:**
  - *Single Frontier Baseline:* One SOTA frontier coding model (e.g., Claude Fable or strongest available SOTA tier).
  - *Heterogeneous Small-Agent Pool:* 2–3 substantially cheaper small/mid-tier coding models with complementary speed/cost/strength profiles (e.g., Gemini Helium, ChatGPT Terra, Claude Sonnet).
- **Baselines to Compare:**
  1. Single SOTA model (single-shot and budget-matched iterative self-repair),
  2. Homogeneous small-model parallel network (all modules use the same small model),
  3. Static heterogeneous multi-agent pipeline (fixed role/module assignment + fixed communication level),
  4. RL-orchestrated heterogeneous network (adaptive assignment + adaptive communication granularity + targeted repair).
- **Reporting Standards:** Report all three metrics (Quality, Total Cost with compute/communication breakdown, Wall-Clock Latency) with uncertainty intervals across tasks/seeds, paired comparisons, and ablations isolating (i) heterogeneity, (ii) communication compression level, and (iii) repair budget.

### Supporting Simulation (Parameter-Calibrated Extrapolation)

To satisfy the course requirement for simulation and probe extreme scales ($L, M, |E|$) beyond API budget limits, we can calibrate a lightweight graph simulator directly from empirically measured single-model decay curves, per-module pass rates, communication-loss rates, and API latencies, then sweep full phase-transition heatmaps.

---

## 8. Literature Review Agenda & Open Decisions

Before finalizing the RL algorithm and starting implementation, conduct a focused literature review across four threads:

1. **Multi-Agent Coding & Task Decomposition:** Repository-level coding benchmarks with multi-file dependencies and executable integration tests (e.g., SWE-bench variants, modular multi-file benchmarks, MetaGPT/ChatDev/MapCoder-style decomposition).
2. **LLM Routing & Cost-Quality Pareto Optimization:** Budgeted routing and model cascading methods (e.g., RouteLLM, FrugalGPT, HybridLLM, AutoMix) and how they featurize tasks for sample-efficient routing.
3. **Multi-Agent Communication Topologies & Context Compression:** Methods quantifying inter-agent communication budgets, graph pruning, and context-compression loss (e.g., GPTSwarm, AgentPrune, MacNet).
4. **Long-Context Degradation in Coding LLMs:** Empirical studies characterizing how coding accuracy decays with repository context size $L$.

### Open Decisions to Close Right After Literature Review

- [ ] **Decision 1 (Benchmark & Dataset):** Choose the exact multi-file coding benchmark and task stratification (small / medium / large scale; low / high coupling).
- [ ] **Decision 2 (Exact Model Lineup):** Lock the SOTA baseline model and 2–3 small coding models, plus exact API pricing and concurrency setup.
- [ ] **Decision 3 (Communication Protocol Implementation):** Define the concrete prompt templates for communication levels $k \in \{0, 1, \dots, \bar{k}\}$ (None / Interface Contract / Summary / Full Context).
- [ ] **Decision 4 (RL Formulation):** Pick the primary RL formulation from Section 6 (CMDP + Primal-Dual, Budgeted Contextual Bandit, or POMDP) and confirm the exact theorem/bound to prove.

---

## 9. Proposed Timeline (Dec 21, 2026 – Jan 10, 2027)

| Window | Milestone | Deliverable |
| :--- | :--- | :--- |
| **Dec 21 – Dec 24** | Literature review & lock open decisions (benchmark, models, RL formulation) | Finalized design spec & pilot API cost estimate |
| **Dec 25 – Dec 29** | Build task dependency extractor, parallel multi-agent harness, communication levels, and baseline runs | Working codebase + single-SOTA vs. static multi-agent baseline results |
| **Dec 30 – Jan 4** | Implement RL orchestrator, run full API experiments + parameter-calibrated scaling simulations, complete theoretical derivations | Raw results, Pareto curves, phase-transition plots, verified proofs |
| **Jan 5 – Jan 10** | Write final report, build 10–20 slides, clean & package reproducible code | Final submission (due **Jan 10, 2027, 22:59**) |
