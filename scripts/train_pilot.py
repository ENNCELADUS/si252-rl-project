"""Tunes the heuristics and trains the policies further, in the simulator with the
values of the pilot (docs/swe/real.md).

uv run --locked python scripts/train_pilot.py tune
uv run --locked python scripts/train_pilot.py train --seed 0
"""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from functools import partial
from pathlib import Path

import torch

from cheap_teams import swe_pilot
from cheap_teams.swe_dag import RIGHT, keep, play
from cheap_teams.swe_directors import DIRECTORS, near, settings
from cheap_teams.swe_ppo import Learned, Runs, Settings, load, make, save, train

RESULTS = Path(__file__).resolve().parents[1] / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BEFORE, AFTER = "swe_policy_seed_{}.pt", "swe_pilot_policy_seed_{}.pt"
# Seeds of the projects: for the tuning, for the comparison, and for the training.
TUNING, FINAL, TRAINING = 21_000, 22_000, 23_000
HEURISTICS = ("fixed", "greedy", "adaptive")
# Rounds of the tuning: settings and projects for each. The best quarter goes on, and
# three changed copies of each one fill the next round.
ROUNDS = ((256, 64), (128, 256), (16, 2048))
PROJECTS = 2_000
MEASURES = ("objective", "solved", "right", "delivered", "dollars", "minutes")


def store(table, columns, rows, same) -> None:
    """Replaces the rows that have the same first `same` columns."""
    where = " AND ".join(f"{column} = ?" for column in columns[:same])
    with closing(sqlite3.connect(RESULTS / "results.sqlite", timeout=60)) as db, db:
        db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(columns)})")
        db.executemany(f"DELETE FROM {table} WHERE {where}", {r[:same] for r in rows})
        marks = ", ".join("?" * len(columns))
        db.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)


def measure(director, seed: int, count: int, copies: int = 1) -> torch.Tensor:
    """[MEASURES, copies]: the mean of `count` projects. Each copy of the projects can
    have other settings."""
    rng = torch.Generator(DEVICE).manual_seed(seed)
    world = swe_pilot.teams(rng, count)
    rows = torch.arange(count, device=DEVICE).repeat(copies)
    project, team = keep(world.project, rows), keep(world.team, rows)
    parts, left = [], []

    class Seen(swe_pilot.Whole):
        def __init__(self, *parts):
            super().__init__(*parts)
            self.paid = world.paid[rows]  # the same for each copy

        def result(self):  # `play` asks for it when half of the runs are done
            real = self.project.real
            right, live = self.live_state == RIGHT, self.live >= 0
            values = [
                left[0],
                (right | ~real).all(dim=1),
                right.sum(dim=1) / real.sum(dim=1),
                live.sum(dim=1) / real.sum(dim=1),
            ]
            parts.append(torch.stack([v.double() for v in values])[:, self.done])
            return super().result()

    def look(world, view, order, runs):
        left[:] = [runs]

    result = play(project, team, director, rng, world=Seen, look=look)
    values = torch.cat(parts, dim=1)
    values = values[1:, values[0].argsort()].float()
    values = torch.stack([result.objective, *values, result.money, result.minutes])
    return values.view(len(MEASURES), copies, count).mean(dim=2)


def say(name, values) -> None:
    pairs = zip(MEASURES, values.tolist(), strict=True)
    print(f"{name:24}", "  ".join(f"{k} {v:.3f}" for k, v in pairs), flush=True)


def heuristic(name: str, table: dict, seed: int, count: int) -> torch.Tensor:
    copies = len(next(iter(table.values())))
    each = {k: v.to(DEVICE).repeat_interleave(count) for k, v in table.items()}
    return measure(DIRECTORS[name](each), seed, count, copies)


def tune(_) -> None:
    for name in HEURISTICS:
        table = settings(name, ROUNDS[0][0], DEVICE)
        for number, (copies, count) in enumerate(ROUNDS):
            values = heuristic(name, table, TUNING + number, count)[0]
            best = values.argsort(descending=True)
            if number + 1 < len(ROUNDS):
                best = best[: ROUNDS[number + 1][0] // 4]
                table = {k: v[best] for k, v in table.items()}
                copied = [near(name, table, 10 * number + n) for n in range(3)]
                table = {
                    k: torch.cat([v, *(c[k] for c in copied)]) for k, v in table.items()
                }
        table = {k: v[best[:1]] for k, v in table.items()}
        values = heuristic(name, table, FINAL, PROJECTS)[:, 0]
        setting = json.dumps({k: v.item() for k, v in table.items()})
        columns = ("director", *MEASURES, "setting")
        store("swe_pilot_tuned", columns, [(name, *values.tolist(), setting)], 1)
        say(name, values)
        print(setting, flush=True)


def train_policy(options) -> None:
    seed, begin = options.seed, time.time()
    torch.manual_seed(seed)
    rng = torch.Generator(DEVICE).manual_seed(TRAINING + seed)
    net = load(RESULTS / BEFORE.format(seed), DEVICE)
    _, critic = make(rng, teams=swe_pilot.teams)
    columns = ("policy", "step", *MEASURES)

    def check(step):
        values = measure(Learned(net, seed=0), FINAL, PROJECTS)[:, 0]
        store("swe_pilot_training", columns, [(seed, step, *values.tolist())], 2)
        say(f"policy {seed} step {step}", values)

    def after(update, numbers):
        done = update + 1
        if done % 25 == 0 or done == options.updates:
            check(done)
            text = "  ".join(f"{k} {v:.3f}" for k, v in numbers.items())
            print(f"{time.time() - begin:.0f} s  {text}", flush=True)

    check(0)
    runs = Runs(partial(swe_pilot.teams, rng), options.runs)
    plan = Settings(updates=options.updates, entropy=options.entropy)
    train(net, critic, runs, rng, plan, after)
    save(net, RESULTS / AFTER.format(seed))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("tune", "train"))
    parser.add_argument("--seed", type=int, choices=(0, 1), default=0)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--runs", type=int, default=1024)
    parser.add_argument("--entropy", type=float, default=0.01)
    options = parser.parse_args()
    swe_pilot.fit()
    {"tune": tune, "train": train_policy}[options.command](options)


if __name__ == "__main__":
    main()
