# Can Three Cheap Models Beat One Strong Model?

Course project for SI252 Reinforcement Learning (*Networked Model Collaboration*).

The **SWE theory** is the main part of the project. It asks when many small models can build one software project better than one strong model with the same money limit. It is a simulation, and it reports score, dollars and hours separately.

The **SWE real test** lets the trained policies direct three real DeepSeek V4.1 Flash models on real open-source projects with hidden tests. The other sides are the same team with a greedy rule, GPT-6.1 Sol alone, and DeepSeek V4.1 Flash alone.

The **OI experiment** is a smaller theory and simulation, for one program: one cheap lead with two cheap testers against GPT-6.1 Sol.

**Status:** see the check boxes in the [roadmap](docs/roadmap.md#work-items).

## Documents

Read them in this order.

| Document | Question it answers |
|---|---|
| [Research question](docs/research-question.md) | What do we study, and what counts as a win? |
| [SWE theory](docs/swe/theory.md) | When to wait, what to read, how many drafts, and when a large team wins? |
| [SWE design](docs/swe/design.md) | How do up to 20 small models build one software project in simulation? |
| [SWE results](docs/swe/results.md) | What did the simulation of the software project show? |
| [SWE real test](docs/swe/real.md) | How do the trained policies direct real models on real projects? |
| [SWE plan](docs/swe/plan.md) | How did we change the simulation to the present design, and run everything again? |
| [OI theory](docs/oi/theory.md) | What is the problem in math, what follows from it, and why is it true? |
| [OI design](docs/oi/design.md) | How do we simulate it? |
| [OI results](docs/oi/results.md) | What did the simulation show? |
| [Roadmap](docs/roadmap.md) | What work is left? |
| [Literature review](docs/literature-review.md) | What is known already? |
| [Project brief](docs/project-brief.md) | What does the course require? |

## Development

Use Python 3.11 or later, Git and [uv](https://docs.astral.sh/uv/). Start in the project root.

Install once per clone:

```sh
uv sync
uv run --locked pre-commit install
```

The hook fixes staged Python files and runs the repository tests. Review and stage any fixes before you commit again.

Run the same checks as CI:

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m pytest -q -rs
```

## Simulation

**SWE theory.** With $8 and 1 or 5 points for an hour, ten small models that an RL policy directs get a higher score than one strong model. At 15 points for an hour, or with $50 or more, the strong model has the higher score. The policy is better than all tuned workflows and heuristics for ten and twenty small models ([results](docs/swe/results.md)). These commands make all of it again, and need an NVIDIA card:

```sh
uv run --locked python scripts/simulate_swe.py tune edges share room
uv run --locked python scripts/simulate_swe.py tune edges --teams "10/channel /10" "10/posts lose more" "10/no messages" "10/free memory"
uv run --locked python scripts/simulate_swe.py train --seed 0
uv run --locked python scripts/simulate_swe.py train --seed 1
uv run --locked python scripts/simulate_swe.py heat compare gaps checks use chart
uv run --locked python scripts/plot_swe.py
```

A training needs about 3 hours on an RTX 4060, and the tuning about 20. Two processes side by side give the most speed on one card. `python scripts/simulate_swe.py --help` shows how to run single parts, teams and cases.

**OI experiment.** This trains the RL rule and makes the results and figures again. You can also name single parts, for example `worlds figures`:

```sh
uv run --locked python scripts/simulate.py
```

On Linux with an NVIDIA card, add `--group gpu` after `--locked`. Then the training uses the card.

## Real test

It needs Linux (we use Ubuntu 26.04 under WSL), Docker with about 40 GB for the images, [bubblewrap](https://github.com/containers/bubblewrap) for the sandbox, and [pi](https://github.com/earendil-works/pi), the coding agent that runs each model:

```sh
sudo apt install bubblewrap
npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.11.0
```

Both models run on gateways of the school. Export `LLM_API_BASE` and `LLM_API_KEY` for DeepSeek, and `GATEWAY_API_BASE` and `GATEWAY_API_KEY` for GPT. This command gets the tasks of [DeepSWE](https://github.com/datacurve-ai/deep-swe), and selects and checks the large ones. It makes no model call:

```sh
uv run --locked python scripts/select_deepswe.py
```

These commands call the models, except the last one. Start them in `tmux`, and turn off the sleep mode of the computer (under WSL: of Windows). A command that starts again does only the runs that are not finished.

```sh
uv run --locked python scripts/run_test.py plan --role pilot
uv run --locked python scripts/run_test.py calibrate --role pilot
uv run --locked python scripts/run_test.py play --role pilot
uv run --locked python scripts/run_test.py score
```

The teams of the main test use policies and settings from a [new simulator](docs/swe/real.md#9-the-simulator-with-the-values-of-the-pilot), which has the values of the pilot. These commands make them on a GPU, in about 2 hours for each seed:

```sh
uv run --locked python scripts/train_pilot.py tune
uv run --locked python scripts/train_pilot.py train --seed 0
uv run --locked python scripts/train_pilot.py train --seed 1
```

Then `play --role pilot --phase "pilot 2" --side rl` tests the new policies on the pilot tasks. Use `--role main --repeats 3` for the main test, after its plans are made.

## Layout

- `src/cheap_teams/swe_rules.py`: the formulas T1 to T4 of the SWE theory
- `src/cheap_teams/swe_dag.py`, `swe_belief.py`: the simulator of a software project, and what a director can know
- `src/cheap_teams/swe_directors.py`, `swe_ppo.py`: the handcrafted directors, and the policy with its training
- `src/cheap_teams/swe_pilot.py`: the values of the pilot for the simulator and the belief, and the reward for a whole project
- `src/cheap_teams/swe_scenes.py`: other versions of the world, for the experiments
- `src/cheap_teams/lead.py`: the math model, the actions and their rules, the best plan and the formulas
- `src/cheap_teams/arena.py`, `ppo.py`: the simulator and the RL rule
- `src/cheap_teams/swe_real.py`: the simulated world with real jobs: the plan, the units and the workers
- `src/cheap_teams/team.py`, `pi_extension.ts`, `sandbox.py`: one real run with pi: agents, limits, tools and the log
- `src/cheap_teams/deepswe.py`: the containers of a software task, its patches and its official score
- `scripts/`: programs that make the results
- `data/deepswe_tasks.csv`: the selected software tasks. `data/deepswe/` has the benchmark, and Git ignores it.
- `results/results.sqlite`: simulation results and real runs. In Git, it has the source of each submitted program, but only the scores of the earlier programs of a run. `results/swe_policy_seed_*.pt`: the two trained policies of the SWE theory. `results/swe_pilot_policy_seed_*.pt`: the same two, trained further with the values of the pilot.
- `runs/`: full messages of the real runs. Git ignores them, because they contain the texts of the tasks.
