"""Tunes the directors of the SWE simulation, and makes the outputs of
docs/swe/design.md.

Writes the tables `swe_...` in results/results.sqlite. Name parts to run only these.
"""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import torch

from cheap_teams.swe_dag import Project, Result, Team, draw, play, strong_team
from cheap_teams.swe_directors import DIRECTORS, near, settings

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "results/results.sqlite"
SIZES = (1, 3, 5, 10, 20)
TUNING, FINAL = 1_000, 2_000  # seeds. The training uses seeds from 10,000.
PROJECTS = 1_000  # for the results
BATCH = 16_384
# Rounds of the tuning: settings and projects. The best quarter of each round goes on,
# with three changed copies of each.
ROUNDS = ((256, 64), (128, 128), (64, 256), (16, 1024))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLUMNS = ("score", "money", "minutes", "objective")


def seeded(seed):
    return torch.Generator(DEVICE).manual_seed(seed)


def pick(values, rows):
    return type(values)(*(v[rows] for v in values))


def projects(seed: int, count: int, team: str) -> tuple[Project, Team]:
    """`team` is a number of cheap workers, or "strong 1" or "strong 3"."""
    copies = team.removeprefix("strong ")
    if copies == team:
        return draw(seeded(seed), count, int(team))
    project, _ = draw(seeded(seed), count, 1)
    return strong_team(seeded(seed + 1), project, int(copies))


def run(name, table, project, team, seed, informed=False) -> Result:
    """Plays each setting of `table` on each project: [setting, project]."""
    count, runs = len(next(iter(table.values()))), len(project.money)
    parts = []
    for rows in torch.arange(count * runs, device=DEVICE).split(BATCH):
        here = pick(project, rows % runs), pick(team, rows % runs)
        chosen = {key: values[rows // runs] for key, values in table.items()}
        director = DIRECTORS[name](chosen, known=here[1] if informed else None)
        parts.append(play(*here, director, seeded(seed + len(parts))))
    return Result(*(torch.cat(p).view(count, runs) for p in zip(*parts, strict=True)))


def tune(name: str, team: str) -> tuple[dict, float]:
    """The best setting on the tuning projects, and its objective there."""
    project, workers = projects(TUNING, max(p for _, p in ROUNDS), team)
    table = settings(name, ROUNDS[0][0], DEVICE)
    for turn, (count, runs) in enumerate(ROUNDS):
        table = {key: values[:count] for key, values in table.items()}
        rows = slice(0, runs)
        here = pick(project, rows), pick(workers, rows)
        value = run(name, table, *here, TUNING + 100 * turn).objective.mean(dim=1)
        best = value.argsort(descending=True)[: max(count // 4, 1)]
        table = {key: values[best] for key, values in table.items()}
        if turn + 1 < len(ROUNDS):
            more = [near(name, table, 10 * turn + i) for i in range(3)]
            following = ROUNDS[turn + 1][0]
            # The last round only compares, so it takes the best ones as they are.
            if following > len(best):
                table = {
                    k: torch.cat([v, *(m[k] for m in more)]) for k, v in table.items()
                }
    return {key: values[0].item() for key, values in table.items()}, value[
        best[0]
    ].item()


def store(table, columns, rows, keys):
    """Replaces the rows with the same first `keys` columns."""
    names, marks = ", ".join(columns), ", ".join("?" * len(columns))
    same = " AND ".join(f"{c} = ?" for c in columns[:keys])
    with closing(sqlite3.connect(DATABASE, timeout=60)) as db, db:
        db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({names})")
        db.executemany(f"DELETE FROM {table} WHERE {same}", [r[:keys] for r in rows])
        db.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)


def load(name, team):
    query = "SELECT setting FROM swe_tuned WHERE director = ? AND team = ?"
    with closing(sqlite3.connect(DATABASE)) as db:
        (text,) = db.execute(query, (name, team)).fetchone()
    return {k: torch.tensor([v], device=DEVICE) for k, v in json.loads(text).items()}


def interval(values):
    """Mean and half of the 95% interval over the projects, in points."""
    values = 100 * values
    return values.mean().item(), (1.96 * values.std() / len(values) ** 0.5).item()


def tune_all(teams):
    for team in teams:
        names = ("fixed", "adaptive") if "strong" in team else DIRECTORS
        for name in names:
            start = time.time()
            best, value = tune(name, team)
            row = (name, team, json.dumps(best), value)
            store("swe_tuned", ("director", "team", "setting", "objective"), [row], 2)
            print(f"{team:9} {name:10} {100 * value:6.2f}  {time.time() - start:.0f} s")


def room(teams):
    """All tuned directors on the projects for the results."""
    for team in teams:
        project, workers = projects(FINAL, PROJECTS, team)
        names = ["fixed", "adaptive"]
        if "strong" not in team:
            names = [*DIRECTORS, "informed"]
        results = {}
        for name in names:
            tuned = "adaptive" if name == "informed" else name
            table = load(tuned, team)
            how = dict(informed=name == "informed")
            results[name] = run(tuned, table, project, workers, FINAL + 7, **how)
        rows = []
        for name, result in results.items():
            means = [values.mean().item() for values in result]
            gap = interval((result.objective - results["fixed"].objective)[0])
            rows.append((name, team, *means, *gap))
            text = " ".join(f"{100 * m:7.2f}" for m in (means[0], means[3]))
            print(
                f"{team:9} {name:10} {text}  {gap[0]:6.2f} ± {gap[1]:.2f}", flush=True
            )
        columns = ("director", "team", *COLUMNS, "over_fixed", "error")
        store("swe_room", columns, rows, 2)


PARTS = {"tune": tune_all, "room": room}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="*", default=list(PARTS), help=", ".join(PARTS))
    teams = [*map(str, SIZES), "strong 1", "strong 3"]
    parser.add_argument("--teams", nargs="*", default=teams)
    options = parser.parse_args()
    for part in options.parts:
        PARTS[part](options.teams)


if __name__ == "__main__":
    main()
