"""Tunes the directors of the SWE simulation, and makes the outputs of
docs/swe/design.md.

Writes the tables `swe_...` in results/results.sqlite. Name parts to run only these.
"""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from functools import partial
from pathlib import Path

import torch

from cheap_teams.swe_dag import Project, Result, Team, draw, play, strong_team
from cheap_teams.swe_directors import DIRECTORS, near, settings
from cheap_teams.swe_ppo import (
    Learned,
    Runs,
    Settings,
    Teacher,
    copy_heuristic,
    make,
    random_teams,
    save,
    train,
)

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "results/results.sqlite"
SIZES = (1, 3, 5, 10, 20)
# Seeds of the projects. The decision about the world used ROOM, so FINAL is separate.
TUNING, ROOM, FINAL, TRAINING = 1_000, 2_000, 5_000, 10_000
PROJECTS = 1_000  # for the results
BATCH = 16_384
# Rounds of the tuning: settings and projects. The best ones go on, so that they and
# three changed copies of each fill the next round. The last round only compares.
ROUNDS = ((256, 64), (128, 128), (64, 256), (16, 1024))
COPIES = 400  # updates that copy the heuristic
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
        assert len(next(iter(table.values()))) == count
        rows = slice(0, runs)
        here = pick(project, rows), pick(workers, rows)
        value = run(name, table, *here, TUNING + 100 * turn).objective.mean(dim=1)
        best = value.argsort(descending=True)
        if turn + 1 < len(ROUNDS):
            following = ROUNDS[turn + 1][0]
            last = turn + 2 == len(ROUNDS)
            best = best[: following if last else following // 4]
        table = {key: values[best] for key, values in table.items()}
        if turn + 2 < len(ROUNDS):
            more = [table, *(near(name, table, 10 * turn + i) for i in range(3))]
            table = {key: torch.cat([m[key] for m in more]) for key in table}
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


def load_setting(name, team) -> dict:
    query = "SELECT setting FROM swe_tuned WHERE director = ? AND team = ?"
    with closing(sqlite3.connect(DATABASE)) as db:
        (text,) = db.execute(query, (name, team)).fetchone()
    return json.loads(text)


def load(name, team):
    setting = load_setting(name, team)
    return {key: torch.tensor([v], device=DEVICE) for key, v in setting.items()}


def interval(values):
    """Mean and half of the 95% interval over the projects, in points."""
    values = 100 * values
    return values.mean().item(), (1.96 * values.std() / len(values) ** 0.5).item()


def tune_all(teams, only):
    for team in teams:
        names = ("fixed", "adaptive") if "strong" in team else DIRECTORS
        for name in only or names:
            start = time.time()
            best, value = tune(name, team)
            row = (name, team, json.dumps(best), value)
            store("swe_tuned", ("director", "team", "setting", "objective"), [row], 2)
            print(
                f"{team:9} {name:10} {100 * value:6.2f}  {time.time() - start:.0f} s",
                flush=True,
            )


def room(teams, _):
    """All tuned directors on the projects for the results."""
    for team in teams:
        project, workers = projects(ROOM, PROJECTS, team)
        names = ["fixed", "adaptive"]
        if "strong" not in team:
            names = [*DIRECTORS, "informed"]
        results = {}
        for name in names:
            tuned = "adaptive" if name == "informed" else name
            table = load(tuned, team)
            how = dict(informed=name == "informed")
            results[name] = run(tuned, table, project, workers, ROOM + 7, **how)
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


def run_net(net, project, team, seed, heat=1.0) -> Result:
    """Plays each project once with the policy. The results are [1, project]."""
    result = play(project, team, Learned(net, heat, seed), seeded(seed))
    return Result(*(values[None] for values in result))


def train_policy(seed: int, start: bool, updates: int):
    """Copies the tuned heuristic if `start`, then improves the policy with PPO."""
    name = f"seed {seed}" if start else f"seed {seed}, no start"
    path = ROOT / f"results/swe_policy_{seed}{'' if start else '_no_start'}.pt"
    torch.manual_seed(seed)
    rng = seeded(TRAINING + seed)
    net, critic = make(rng)
    runs = Runs(lambda count: random_teams(rng, count), 1024)
    checks = {team: projects(TUNING, 1024, team) for team in ("3", "10", "20")}
    begin, columns = time.time(), ("policy", "step", "measure", "value")

    def check(step):
        rows = []
        for team, (project, workers) in checks.items():
            result = run_net(net, project, workers, TUNING + 1)
            rows.append(
                (name, step, f"objective {team}", result.objective.mean().item())
            )
        store("swe_training", columns, rows, 3)
        text = "  ".join(f"{m[10:]}: {100 * v:.2f}" for _, _, m, v in rows)
        print(f"{name} {step:5} {time.time() - begin:6.0f} s | {text}", flush=True)
        save(net, path)

    def after(update, numbers):
        rows = [(name, update, key, value) for key, value in numbers.items()]
        store("swe_training", columns, rows, 3)
        if update % 10 == 0:
            text = "  ".join(f"{k} {v:.4f}" for k, v in numbers.items())
            print(f"{name} {update:5} {time.time() - begin:6.0f} s {text}", flush=True)
        if (update + 1) % 50 == 0:
            check(update + 1)

    if start:
        tuned = {n: load_setting("adaptive", str(n)) for n in SIZES}
        say = partial(print, name, flush=True)
        teacher = Teacher(tuned, DEVICE)
        copy_heuristic(net, runs, teacher, rng, COPIES, say=say)
        check(0)
    train(net, critic, runs, rng, Settings(updates=updates), after)
    check(updates)


PARTS = {"tune": tune_all, "room": room}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "parts", nargs="*", default=list(PARTS), help=", ".join([*PARTS, "train"])
    )
    teams = [*map(str, SIZES), "strong 1", "strong 3"]
    parser.add_argument("--teams", nargs="*", default=teams)
    parser.add_argument("--directors", nargs="*", help="tune only these")
    parser.add_argument("--seed", type=int, default=0, help="of the training")
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--no-start", action="store_true", help="do not copy first")
    options = parser.parse_args()
    for part in options.parts:
        if part == "train":
            train_policy(options.seed, not options.no_start, options.updates)
        else:
            PARTS[part](options.teams, options.directors)


if __name__ == "__main__":
    main()
