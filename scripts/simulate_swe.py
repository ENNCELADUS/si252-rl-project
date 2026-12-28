"""Tunes the directors of the SWE simulation, and makes the outputs of
docs/swe/design.md.

Writes the tables `swe_...` in results/results.sqlite. Name the parts to run.
A case is a money limit in dollars and the points for an hour.
"""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from itertools import product
from pathlib import Path

import torch

from cheap_teams.swe_dag import Result, World, play
from cheap_teams.swe_directors import DIRECTORS, END, GRID, at_edge, near, settings
from cheap_teams.swe_ppo import Learned
from cheap_teams.swe_scenes import projects, scene

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "results/results.sqlite"
SIZES = (1, 3, 5, 10, 20)
LIMITS, HOURS = (8, 20, 50, 150), (1, 5, 15)
CASES = tuple(product(LIMITS, HOURS))
CHECKS = ((8, 1), (50, 5))  # for the teams in another scene
# Seeds of the projects. The decision about the world uses ROOM, so FINAL is separate.
TUNING, ROOM, FINAL, TRAINING = 1_000, 2_000, 5_000, 10_000
PROJECTS = 1_000  # for the room and the results
BATCH = 16_384
# Rounds of the tuning: settings and projects for each case. The best ones go on, so
# that they and three changed copies of each fill the next round. The last round only
# compares.
ROUNDS = ((64, 48), (32, 128), (16, 256), (4, 1024))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ("director", "team", "limit_usd", "hour")
MEANS = ("score", "dollars", "hours", "objective", "cut", "idle")


def seeded(seed):
    return torch.Generator(DEVICE).manual_seed(seed)


def pick(values, rows):
    return type(values)(*(v[rows] for v in values))


def run(name, table, project, team, seed, informed=False, world=World) -> Result:
    """Plays each setting of `table` on each project: [setting, project]."""
    count, runs = len(next(iter(table.values()))), len(project.money)
    parts = []
    for rows in torch.arange(count * runs, device=DEVICE).split(BATCH):
        here = pick(project, rows % runs), pick(team, rows % runs)
        chosen = {key: values[rows // runs] for key, values in table.items()}
        director = DIRECTORS[name](chosen, known=here[1] if informed else None)
        parts.append(play(*here, director, seeded(seed + len(parts)), world))
    return Result(*(torch.cat(p).view(count, runs) for p in zip(*parts, strict=True)))


def idle(result: Result):
    """The projects without a job."""
    return (result.money == 0).float()


def means(result: Result) -> list[float]:
    """The columns MEANS."""
    hours = result.minutes / 60
    values = result._replace(minutes=hours), (idle(result),)
    return [v.float().mean().item() for part in values for v in part]


def tune(name: str, team: str, cases=CASES, rounds=ROUNDS) -> dict:
    """For each case: the best setting on the tuning projects, its objective and its
    share of projects without a job. A case does not depend on the others."""
    return {case: _tune(name, team, case, rounds) for case in cases}


def _tune(name, team, case, rounds):
    project, workers = projects(seeded(TUNING), max(p for _, p in rounds), team, *case)
    world, _ = scene(team)
    table = settings(name, rounds[0][0], DEVICE)
    for turn, (count, runs) in enumerate(rounds):
        assert len(next(iter(table.values()))) == count
        rows = slice(0, runs)
        here = pick(project, rows), pick(workers, rows)
        result = run(name, table, *here, TUNING + 100 * turn, world=world)
        value = result.objective.mean(dim=1)
        best = value.argsort(descending=True)
        if turn + 1 < len(rounds):
            following = rounds[turn + 1][0]
            last = turn + 2 == len(rounds)
            best = best[: following if last else following // 4]
        table = {key: values[best] for key, values in table.items()}
        if turn + 2 < len(rounds):
            more = [table, *(near(name, table, 10 * turn + i) for i in range(3))]
            table = {key: torch.cat([m[key] for m in more]) for key in table}
    # Rounded, because the grid has 0.3 and a 32-bit number is 0.30000001.
    setting = {key: round(values[0].item(), 6) for key, values in table.items()}
    return setting, value[best[0]].item(), idle(result)[best[0]].mean().item()


def store(table, columns, rows, keys):
    """Replaces the rows with the same first `keys` columns."""
    names, marks = ", ".join(columns), ", ".join("?" * len(columns))
    same = " AND ".join(f"{c} = ?" for c in columns[:keys])
    with closing(sqlite3.connect(DATABASE, timeout=60)) as db, db:
        db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({names})")
        db.executemany(f"DELETE FROM {table} WHERE {same}", [r[:keys] for r in rows])
        db.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)


def label(name, team, case):
    return f"{team:18} {name:10} ${case[0]:<4} {case[1]:3}"


def tuned(name, team, case) -> tuple[dict, float]:
    """The setting of the tuning, and its objective there."""
    query = """SELECT setting, objective FROM swe_tuned
        WHERE director = ? AND team = ? AND limit_usd = ? AND hour = ?"""
    with closing(sqlite3.connect(DATABASE, timeout=60)) as db:
        row = db.execute(query, (name, team, *case)).fetchone()
    if row is None:
        limit, hour = case
        raise ValueError(
            f"{name} is not tuned for team {team!r} with ${limit} and {hour} points"
            " for an hour"
        )
    return json.loads(row[0]), row[1]


def load(name, team, case) -> dict[str, torch.Tensor]:
    setting, _ = tuned(name, team, case)
    return {key: torch.tensor([v], device=DEVICE) for key, v in setting.items()}


def heuristic(team, case) -> str:
    """The better one of the greedy and the adaptive director, by the tuning."""
    return max(("greedy", "adaptive"), key=lambda name: tuned(name, team, case)[1])


def reference(case) -> str:
    """The best director of one strong model, by the tuning."""
    names = directors("strong 1")
    return max(names, key=lambda name: tuned(name, "strong 1", case)[1])


def interval(values):
    """Mean and half of the 95% interval over the projects."""
    return values.mean().item(), (1.96 * values.std() / len(values) ** 0.5).item()


def run_net(net, project, team, seed, heat=1.0, world=World, look=None) -> Result:
    """Plays each project once with the policy. The results are [1, project]."""
    policy = Learned(net, heat, seed + 1)
    result = play(project, team, policy, seeded(seed), world, look)
    return Result(*(values[None] for values in result))


def directors(team) -> list[str]:
    """The directors that are tuned for a team. A strong team has no broadcast."""
    return [name for name in DIRECTORS if name != "broadcast" or "strong" not in team]


def chosen_cases(team, options):
    cases = CHECKS if "/" in team else CASES
    return [c for c in cases if c[0] in options.limits and c[1] in options.hours]


def selected(options):
    """All that the command line selects: team, director, case."""
    for team in options.teams:
        for name in directors(team):
            if name in options.directors:
                for case in chosen_cases(team, options):
                    yield team, name, case


def tune_all(options):
    """The best setting of each director for each team and case."""
    for team, name, case in selected(options):
        start = time.time()
        setting, value, share = tune(name, team, [case])[case]
        row = (name, team, *case, json.dumps(setting), value, share)
        store("swe_tuned", (*KEYS, "setting", "objective", "idle"), [row], 4)
        text = f"{100 * value:6.2f}  idle {share:4.0%}  {time.time() - start:.0f} s"
        print(label(name, team, case), text, flush=True)


def edges(options):
    """The tuned settings at an edge of the grid that can still move."""
    count = 0
    for team, name, case in selected(options):
        setting, _ = tuned(name, team, case)
        for key in at_edge(name, setting):
            count += 1
            print(label(name, team, case), f"{key} = {setting[key]}", flush=True)
    print(count, "settings at an edge")


def speed(options):
    """How long projects are, and how long the simulator needs, with one setting that
    has no planned end."""
    runs = 256
    for team in options.teams:
        world, _ = scene(team)
        for case in ((8, 1), (50, 5), (150, 1)):
            start = time.time()
            project, workers = projects(seeded(TUNING), runs, team, *case)
            table = {
                key: torch.full((runs,), float(values[len(values) // 2]), device=DEVICE)
                for key, values in GRID["adaptive"].items()
            }
            table |= {key: table[key] * 0 + END[key][-1] for key in ("hours", "spend")}
            orders = torch.zeros(runs, device=DEVICE)

            def look(world, view, order, rows, orders=orders):
                orders[rows] += ~world.done

            director = DIRECTORS["adaptive"](table)
            result = play(project, workers, director, seeded(TUNING), world, look)
            print(
                label("adaptive", team, case),
                f"orders {orders.mean().item():5.0f}, most {orders.max().item():5.0f}",
                f" {result.minutes.mean().item() / 60:5.2f} h",
                f" cut {result.cut.float().mean().item():4.0%}",
                f" {time.time() - start:.0f} s",
                flush=True,
            )


def room(options):
    """All tuned directors on projects that nothing was tuned on."""
    for team in options.teams:
        world, _ = scene(team)
        gaps = {}
        for case in chosen_cases(team, options):
            project, workers = projects(seeded(ROOM), PROJECTS, team, *case)
            names = {name: name for name in directors(team)}
            if "strong" not in team:
                names["informed"] = "adaptive"
            results = {}
            for name, source in names.items():
                how = dict(informed=name == "informed", world=world)
                table = load(source, team, case)
                results[name] = run(source, table, project, workers, ROOM + 7, **how)
            rows = []
            for name, result in results.items():
                gap = (result.objective - results["fixed"].objective)[0]
                gaps.setdefault(name, []).append(gap)
                score, money, hours, objective, cut, share = means(result)
                rows.append((name, team, *case, *means(result), *interval(gap)))
                print(
                    label(name, team, case),
                    f"score {100 * score:5.1f}  ${money:6.2f}  {hours:5.2f} h",
                    f" objective {100 * objective:6.2f}  cut {cut:4.0%}",
                    f" idle {share:4.0%}  - fixed: {in_points(gap)}",
                    flush=True,
                )
            columns = (*KEYS, *MEANS, "over_fixed", "error")
            store("swe_room", columns, rows, 4)
        if team == "10":
            for name in ("adaptive", "informed"):
                mean = torch.stack(gaps[name]).mean(dim=0)
                text = f"{name} - fixed, mean of {len(gaps[name])} cases:"
                print(team, text, in_points(mean), flush=True)


def in_points(values):
    mean, error = interval(100 * values)
    return f"{mean:.2f} ± {error:.2f}"


PARTS = {"speed": speed, "tune": tune_all, "edges": edges, "room": room}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", choices=PARTS)
    teams = [*map(str, SIZES), "strong 1", "strong 3"]
    parser.add_argument("--teams", nargs="+", default=teams)
    parser.add_argument(
        "--directors",
        nargs="+",
        choices=DIRECTORS,
        default=[*DIRECTORS],
        help="tune only these, and show only their edges",
    )
    only = dict(nargs="+", type=float, help="only the cases with these values")
    parser.add_argument("--limits", choices=LIMITS, default=LIMITS, **only)
    parser.add_argument("--hours", choices=HOURS, default=HOURS, **only)
    options = parser.parse_args()
    for part in options.parts:
        PARTS[part](options)


if __name__ == "__main__":
    main()
