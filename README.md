# When Can a Team of Cheap Models Beat One Expensive Model?

Course project for SI252 Reinforcement Learning (*Networked Model Collaboration*).

An expensive model is strong, but each attempt costs a lot. We study when a team of cheap, different models can beat it with no more money or time, and how the team should share what it learns. The main work is mathematical modeling, theory and simulation. A small test on real models checks the predictions.

**Status:** design approved after the literature review. Next: roadmap items 2, 3 and 4. No research code yet.

## Documents

Read them in this order.

| Document | Question it answers |
|---|---|
| [Research question](docs/research-question.md) | What do we study, what counts as a win, and what is new? |
| [Method](docs/method.md) | What is the problem in math, and how do we solve it? |
| [Roadmap](docs/roadmap.md) | What do we test, what work is left, and what does each item deliver? |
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

## Layout

- `src/cheap_teams/`: Python package
- `tests/`: tests and repository rules
- `docs/`: research question, method, roadmap, literature review and project brief
- `docs/literature-review.sqlite`: detailed notes and sources behind the literature review
- `data/`: benchmarks and public datasets, created when the first one is added
- `results/results.sqlite`: experiment runs and results, created by the first experiment

Read the notes on one topic (`novelty`, `model_realism`, `prior_math` or `experiment_soundness`):

```sh
sqlite3 docs/literature-review.sqlite "SELECT content FROM note WHERE topic = 'novelty' ORDER BY id"
```

Find every note that cites a paper:

```sh
sqlite3 -box docs/literature-review.sqlite "SELECT DISTINCT n.id, n.topic, n.kind FROM note n JOIN note_source s ON s.note_id = n.id WHERE s.url LIKE '%2611.09798%'"
```
