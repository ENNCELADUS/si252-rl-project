# Can Three Cheap Models Beat One Strong Model?

Course project for SI252 Reinforcement Learning (*Networked Model Collaboration*).

The **SWE theory** is the main part of the project. It asks when many cheap models can build one software project better than one strong model. It is a simulation.

The **OI experiment** uses olympiad problems. DeepSeek V4.1 Flash works with two small models, Gemma 4 26B and Qwen3.7 Flash. They solve hard problems against GPT-6.1 Sol, which works alone. Nobody sees the official score before the end, as in an exam. We study when the workers help, when communication pays, and if a rule learned by RL can direct the team.

**Status:** see the check boxes in the [roadmap](docs/roadmap.md#work-items).

## Documents

Read them in this order.

| Document | Question it answers |
|---|---|
| [Research question](docs/research-question.md) | What do we study, and what counts as a win? |
| [SWE theory](docs/swe/theory.md) | When to wait, what to read, how many drafts, and when a large team wins? |
| [SWE design](docs/swe/design.md) | How do up to 20 cheap models build one software project in simulation? |
| [SWE plan](docs/swe/plan.md) | How do we build the simulation, step by step? |
| [SWE plan for PPO](docs/swe/plan-ppo.md) | How do we build and train the policy? |
| [SWE results](docs/swe/results.md) | What did the simulation of the project show? |
| [OI theory](docs/oi/theory.md) | What is the problem in math, what follows from it, and why is it true? |
| [OI design](docs/oi/design.md) | How do we simulate it, and how do we test real models? |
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

**SWE theory.** These commands draw the figures, and make the final comparison again with the trained policies:

```sh
uv run --locked python scripts/plot_swe.py
uv run --locked --group gpu python scripts/simulate_swe.py compare
```

`python scripts/simulate_swe.py --help` shows all parts: tuning, the check of the room, the training and the other tables. One training with 600 updates needs about 1.5 to 3 hours on an RTX 4060.

**OI experiment.** This trains the RL rule and makes the results and figures again. You can also name single parts, for example `worlds figures`:

```sh
uv run --locked python scripts/simulate.py
```

On Linux with an NVIDIA card, add `--group gpu` after `--locked`. Then the training uses the card.

## Real test

It needs Linux (we use Ubuntu 26.04 under WSL), `g++`, [bubblewrap](https://github.com/containers/bubblewrap) for the sandbox, and [pi](https://github.com/earendil-works/pi), the coding agent that runs each model:

```sh
sudo apt install g++ bubblewrap time
npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.11.0
```

Put `OPENROUTER_API_KEY`, `GATEWAY_API_KEY` and `GATEWAY_API_BASE` in `.env`. The last two are for GPT-6.1 Sol on the school gateway. Get the benchmark once (23 GB):

```sh
mkdir -p data/liveoibench
base=https://huggingface.co/datasets/LiveOIBench
curl -L -o data/liveoibench/problems.parquet $base/LiveOIBench/resolve/main/data/liveoibench_v1.parquet
for year in 2024 2025; do
  curl -L -C - -o data/liveoibench/tests_$year.parquet $base/LiveOIBench_tests/resolve/main/liveoibench_testcases_v1_$year.parquet
done
```

These commands make **paid** calls, except the last one. The script stops before $100 in total. Start it in `tmux`, and turn off the sleep mode of the computer (under WSL: of Windows).

```sh
uv run --locked --env-file .env python scripts/run_test.py one --side rl --problem "COCI-2025-CONTEST_#4-benzinska"
uv run --locked --env-file .env python scripts/run_test.py pilot
uv run --locked --env-file .env python scripts/run_test.py blocks
uv run --locked python scripts/run_test.py score
```

Run `score` only when nothing else uses the processor. Beside other heavy work, right programs get too slow for the time limits and lose points.

## Layout

- `src/cheap_teams/swe_rules.py`: the formulas T1 to T4 of the SWE theory
- `src/cheap_teams/swe_dag.py`, `swe_belief.py`: the simulator of a software project, and what a director can know
- `src/cheap_teams/swe_directors.py`, `swe_ppo.py`: the handcrafted directors, and the policy with its training
- `src/cheap_teams/swe_scenes.py`: other versions of the world, for the experiments
- `src/cheap_teams/lead.py`: the math model, the actions and their rules, the best plan and the formulas
- `src/cheap_teams/arena.py`, `ppo.py`: the simulator and the RL rule
- `src/cheap_teams/team.py`, `pi_extension.ts`, `sandbox.py`: one real run with pi: jobs, limits and posts
- `src/cheap_teams/scorer.py`: the official score of a program
- `scripts/`: programs that make the results
- `data/problems.csv`: the selected problems. `data/liveoibench/` has the benchmark, and Git ignores it.
- `results/results.sqlite`: simulation results and real runs. `results/rule.npz`: the trained rule of the OI experiment. `results/swe_policy_seed_0.pt` and `swe_policy_seed_1.pt`: the two trained policies of the SWE theory.
- `runs/`: full messages of the real runs. Git ignores them, because they contain the problem statements.
