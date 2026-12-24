# When Can a Team of Cheap Models Beat One Expensive Model?

Course project for SI252 Reinforcement Learning (*Networked Model Collaboration*).

An expensive model is strong, but each attempt costs a lot. We study when a team of cheap, different models can beat it with no more money or time, and how the team should share what it learns. The main work is mathematical modeling, theory and simulation. A small test on real models checks the predictions.

**Status:** see the check boxes in the [roadmap](docs/roadmap.md#work-items).

## Documents

Read them in this order.

| Document | Question it answers |
|---|---|
| [Research question](docs/research-question.md) | What do we study, what counts as a win, and what is new? |
| [Method](docs/method.md) | What is the problem in math, and how do we solve it? |
| [Proofs](docs/proofs.md) | Why are the results P1–P6 of the method true? |
| [Roadmap](docs/roadmap.md) | What do we test, what work is left, and what does each item deliver? |
| [Results](docs/results.md) | What did we find? |
| [Project brief](docs/project-brief.md) | What does the course require? |
| [Literature review](docs/literature-review.md) | What does the literature say, and how did it change the design? |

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

## Model API

[`cheap_teams.gateway`](src/cheap_teams/gateway.py) sends one prompt to `deepseek-pro`, `kimi` or `gpt-6.1-sol`. The answer has the same form for all three: text, finish reason and token usage. Put `GATEWAY_API_KEY`, `GATEWAY_API_BASE` and `GATEWAY_MODEL` (the default model) in `.env`, and let uv load the file. This command makes a paid call:

```sh
uv run --locked --env-file .env python -c "from cheap_teams.gateway import complete; print(complete('Say hello.'))"
```

For OpenRouter, set `OPENROUTER_API_KEY` in the local `.env` file. Keep the school key separate.
Select `deepseek/deepseek-v4.1-flash-1017`, `google/gemma-4-26b-a4b-it` or `qwen/qwen3.7-flash` by model ID. The client uses one fixed provider for each model.
This example makes one paid request per model without retries.

```sh
uv run --locked --env-file .env python - <<'PY'
from cheap_teams.gateway import OPENROUTER_MODELS, complete

for model in OPENROUTER_MODELS:
    print(complete("Reply with OK.", model=model, max_tokens=128, retries=0))
PY
```

The tests use a fake connection and make no API calls.

## Layout

- `src/cheap_teams/`: Python package
- `scripts/`: programs that fetch data and produce the results
- `tests/`: tests and repository rules
- `docs/`: research question, method, roadmap, literature review and project brief
- `docs/literature-review.sqlite`: detailed notes and sources behind the literature review
- `data/monkey_business.csv`: passes per problem in a [public dataset](https://huggingface.co/datasets/ScalingIntelligence/monkey_business) (MIT license)
- `results/results.sqlite`: experiment runs and results

Fit the public data again. This takes about a minute and replaces the item 2 tables and figure:

```sh
uv run --locked python scripts/fit_public_data.py
```

Compute the win/lose maps again. This takes about a minute and replaces the item 5 tables and figures:

```sh
uv run --locked python scripts/win_maps.py
```

Compare the share levels again (item 6). This takes about 30 seconds:

```sh
uv run --locked python scripts/share_levels.py
```

Compare the policies on random teams again (item 7). This takes about 15 minutes:

```sh
uv run --locked python scripts/compare_policies.py
```

Compute the learning curves again (item 8). This takes about 25 minutes:

```sh
uv run --locked python scripts/learning_curves.py
```

Compute the results for teams of eight models again (item 9). This takes about 25 minutes:

```sh
uv run --locked python scripts/large_team.py
```

Fetch the data again. This reads about 3 GB over the network and stores less than 1 MB:

```sh
uv run scripts/fetch_monkey_business.py data/monkey_business.csv
```

Read the notes on one topic (`novelty`, `model_realism`, `prior_math` or `experiment_soundness`):

```sh
sqlite3 docs/literature-review.sqlite "SELECT content FROM note WHERE topic = 'novelty' ORDER BY id"
```

Find every note that cites a paper:

```sh
sqlite3 -box docs/literature-review.sqlite "SELECT DISTINCT n.id, n.topic, n.kind FROM note n JOIN note_source s ON s.note_id = n.id WHERE s.url LIKE '%2611.09798%'"
```
