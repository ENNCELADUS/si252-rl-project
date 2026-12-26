# SWE plan: step 5 of the design, the policy and PPO

**Goal:** one network that directs teams of 1 to 20 workers, trained with PPO, and its comparison with the baselines of the [first plan](plan.md). It settles H13 to H16 of the [design](design.md#8-assumptions-to-test).

It starts only after the check of the room, and after the decision about the world.

## Choices

| Part | Choice | Reason |
|---|---|---|
| Teams | Each run has 20 places. A place without a worker has an infinite price, so no rule can use it. | One batch can mix all team sizes |
| Input | Numbers from the `View` and from the shared belief filter, the same as for the adaptive heuristic | A fair comparison |
| Tokens | One for the project, 16 for the modules, 20 for the workers. The 3 candidates of a module go through one shared encoder, and its sum joins the token of the module. | 37 tokens and not 85, so the training fits in 8 GB. The order of the candidates still does not matter. |
| Graph | A learned bias of the attention for each kind of edge: parent, child, ancestor, descendant, and what a worker knows about a module | No fixed places |
| Order | Item, then worker, then message. Each step sees the choice before it. | Design, section 6 |
| Critic | A second network. In the training only, it also sees the hidden states and values. | Less noise in the advantages. The policy never sees them, and the critic is not used after the training. |
| Value | The present true score plus the output of the critic | The critic learns only what still changes |
| Start | The network copies the better one of the tuned greedy and adaptive directors, for each team size. First the heuristic plays, then more and more the network, and the heuristic labels each state. | The network also learns states that its own errors cause |

## Tasks

- [x] **Task 8: network and director.** `src/cheap_teams/swe_ppo.py`: `Inputs`, `look(view, belief)`, `Net`, `Learned(net, sample)`.
  - Tests: no order that the rules do not allow. The chances of all orders of one state add up to 1. Another order of the workers, the modules or the candidates gives the same chances. A hidden value does not change them.
- [x] **Task 9: training.** `Runs` (projects that start again when they end), `copy_heuristic`, `train`.
  - Tests: the sum of the rewards of a project is its objective. On a small project (2 modules, 2 workers, tests without errors, money for 4 drafts), PPO comes within 2 points of the exact best plan, from dynamic programming. It needs an NVIDIA card.
  - With money for only 2.7 drafts, PPO stops 5 points below the best plan, with and without a start. There, a test first pays only if the policy already knows how to go on.
- [ ] **Task 10: runs.** `scripts/simulate_swe.py train` on WSL: 2 seeds with 600 updates, and one seed without the start. That one keeps the learning rates of a 600-update plan and stops at update 300, so we compare it with the other seeds at update 300. A batch is split into groups of similar team size and the learning step is compiled: this makes the learning about two times faster and changes the numbers only by rounding. The world without one mechanism: 150 more updates from seed 0. Choose between sampled and most likely orders on the tuning projects only.
- [ ] **Task 11: outputs** of [section 9](design.md#9-outputs) of the design, the figures and the results.
