# Can Three Cheap Models Beat One Strong Model?

Course project for SI252 Reinforcement Learning (*Networked Model Collaboration*).

The **SWE theory** is the main part of the project. It asks when many small models can build one software project better than one strong model with the same money limit. It is a simulation, and it reports score, dollars and hours separately.

The **OI experiment** uses olympiad problems. DeepSeek V4.1 Flash works with two small models, Gemma 4 26B and Qwen3.7 Flash. They solve hard problems against GPT-6.1 Sol, which works alone. GPT solved all olympiad problems, so the real test now uses software tasks. Nobody sees the official score before the end, as in an exam. We study when the workers help, when communication pays, and if a rule learned by RL can direct the team.

**Status:** see the check boxes in the [roadmap](docs/roadmap.md#work-items).

## Documents

Read them in this order.

| Document | Question it answers |
|---|---|
| [Research question](docs/research-question.md) | What do we study, and what counts as a win? |
| [SWE theory](docs/swe/theory.md) | When to wait, what to read, how many drafts, and when a large team wins? |
| [SWE design](docs/swe/design.md) | How do up to 20 small models build one software project in simulation? |
| [SWE results](docs/swe/results.md) | What did the simulation of the software project show? |
| [SWE plan](docs/swe/plan.md) | How did we change the simulation to the present design, and run everything again? |
| [OI theory](docs/oi/theory.md) | What is the problem in math, what follows from it, and why is it true? |
| [OI design](docs/oi/design.md) | How do we simulate it, and how do we test real models? |
| [OI results](docs/oi/results.md) | What did the simulation and the real runs show? |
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

The software tasks need Docker, and about 30 GB for the images. This command gets the tasks of [DeepSWE](https://github.com/datacurve-ai/deep-swe), and checks the 24 that we use. It makes no paid call:

```sh
uv run --locked python scripts/select_deepswe.py
```

These commands make **paid** calls, except the last one. The script stops before $100 in total. Start it in `tmux`, and turn off the sleep mode of the computer (under WSL: of Windows).

```sh
uv run --locked --env-file .env python scripts/run_test.py one --side rl --problem "COCI-2025-CONTEST_#4-benzinska"
uv run --locked --env-file .env python scripts/run_test.py pilot
uv run --locked --env-file .env python scripts/run_test.py blocks
uv run --locked --env-file .env python scripts/run_test.py deepswe --role "wave 2"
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
- `src/cheap_teams/deepswe.py`: a real run on a software task, in containers, and its official score
- `src/cheap_teams/scorer.py`: the official score of an olympiad program
- `src/cheap_teams/statement.py`: corrections of the problem statements
- `scripts/`: programs that make the results
- `data/problems.csv`, `data/deepswe_tasks.csv`: the selected problems and software tasks. `data/liveoibench/` and `data/deepswe/` have the benchmarks, and Git ignores them.
- `results/results.sqlite`: simulation results and real runs. `results/rule.npz`: the trained rule of the OI experiment. `results/swe_policy_seed_*.pt`: the two trained policies of the SWE theory.
- `runs/`: full messages of the real runs. Git ignores them, because they contain the problem statements.
