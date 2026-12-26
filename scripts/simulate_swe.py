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
from itertools import product
from pathlib import Path

import torch

from cheap_teams.swe_dag import (
    BUG,
    COMPACT,
    DELIVER,
    DRAFT,
    FIX,
    INTEGRATE,
    JOIN,
    PREPARE,
    RIGHT,
    SIMPLE,
    SPEED,
    UNIT,
    WAIT,
    Result,
    World,
    play,
    tables,
)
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
from cheap_teams.swe_ppo import load as load_net
from cheap_teams.swe_scenes import LIMITS, MECHANISMS, RICHER, projects, scene

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "results/results.sqlite"
SIZES = (1, 3, 5, 10, 20)
# Seeds of the projects. The decision about the world used ROOM, so FINAL is separate.
TUNING, ROOM, FINAL, TRAINING = 1_000, 2_000, 5_000, 10_000
PROJECTS, PLAYS = 1_000, 4  # for the results: projects, and plays of each
HEATS = (0, 0.5, 1)  # 0: the most likely order, 1: an order by chance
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


def tune(name: str, team: str) -> tuple[dict, float]:
    """The best setting on the tuning projects, and its objective there."""
    project, workers = projects(seeded(TUNING), max(p for _, p in ROUNDS), team)
    world, _ = scene(team)
    table = settings(name, ROUNDS[0][0], DEVICE)
    for turn, (count, runs) in enumerate(ROUNDS):
        assert len(next(iter(table.values()))) == count
        rows = slice(0, runs)
        here = pick(project, rows), pick(workers, rows)
        value = run(name, table, *here, TUNING + 100 * turn, world=world)
        value = value.objective.mean(dim=1)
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


def heuristic(team) -> str:
    """The better one of the greedy and the adaptive director, by the tuning."""
    query = """SELECT director FROM swe_tuned WHERE team = ?
        AND director IN ('greedy', 'adaptive') ORDER BY objective DESC LIMIT 1"""
    with closing(sqlite3.connect(DATABASE)) as db:
        return db.execute(query, (team,)).fetchone()[0]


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
        project, workers = projects(seeded(ROOM), PROJECTS, team)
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


def run_net(net, project, team, seed, heat=1.0, world=World, look=None) -> Result:
    """Plays each project once with the policy. The results are [1, project]."""
    policy = Learned(net, heat, seed + 1)
    result = play(project, team, policy, seeded(seed), world, look)
    return Result(*(values[None] for values in result))


def policy_path(name: str) -> Path:
    """`name` is "seed 0", "seed 0, no start" or "seed 0, no ripple"."""
    return ROOT / f"results/swe_policy_{name.replace(', ', '_').replace(' ', '_')}.pt"


def train_policy(seed: int, start: bool, updates: int, kind: str = "", stop=None):
    """Copies the tuned heuristic if `start`, then improves the policy with PPO. With
    `kind`, it trains the finished policy a little more in this other world."""
    name = f"seed {seed}" + (f", {kind}" if kind else "" if start else ", no start")
    path, tail = policy_path(name), f"/{kind}" if kind else ""
    torch.manual_seed(seed)
    rng = seeded(TRAINING + seed + (500 if kind else 0))
    net, critic = make(rng)
    if kind:
        net.load_state_dict(load_net(policy_path(f"seed {seed}"), DEVICE).state_dict())
    world, change = scene(f"10{tail}")
    fresh = partial(random_teams, rng, world=world, change=change)
    runs = Runs(fresh, 1024)
    teams = [f"{n}{tail}" for n in (3, 10, 20)]
    checks = {team: projects(seeded(TUNING), 1024, team) for team in teams}
    begin, columns = time.time(), ("policy", "step", "measure", "value")

    def check(step):
        rows = []
        for team, (project, workers) in checks.items():
            result = run_net(net, project, workers, TUNING + 1, world=world)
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

    if start and not kind:
        tuned = {n: load_setting(heuristic(str(n)), str(n)) for n in SIZES}
        say = partial(print, name, flush=True)
        teacher = Teacher(tuned, DEVICE)
        copy_heuristic(net, runs, teacher, rng, COPIES, say=say)
        check(0)
        runs.finished.clear()
    how = dict(rate=1e-4) if kind else {}
    plan = Settings(updates=updates, stop=stop, **how)
    train(net, critic, runs, rng, plan, after)
    check(stop or updates)


def finished(kind=""):
    """The names of the policies for this world, as in `policy_path`."""
    if kind in MECHANISMS:
        names = [f"seed 0, {kind}"]
    else:
        names = [*(f"seed {i}" for i in range(2)), "seed 0, no start"]
    return [name for name in names if policy_path(name).exists()]


def choose_heat(*_):
    """How the policies order: by chance, or always the most likely order. The tuning
    projects decide."""
    rows = []
    for name in finished():
        net = load_net(policy_path(name), DEVICE)
        for team in ("3", "10", "20"):
            here = projects(seeded(TUNING), 1024, team)
            for heat in HEATS:
                value = run_net(net, *here, TUNING + 1, heat).objective.mean().item()
                rows.append((name, team, heat, value))
                print(f"{name} {team:3} heat {heat}: {100 * value:.2f}", flush=True)
    store("swe_heat", ("policy", "team", "heat", "objective"), rows, 3)


def best_heat() -> float:
    query = """SELECT heat FROM swe_heat WHERE policy NOT LIKE '%,%'
        GROUP BY heat ORDER BY AVG(objective) DESC LIMIT 1"""
    with closing(sqlite3.connect(DATABASE)) as db:
        return db.execute(query).fetchone()[0]


def play_all(team: str, looks=None, plays=PLAYS, names=None) -> dict[str, Result]:
    """Mean result of each director on each project for the results. `looks` gives an
    observer for a director."""
    size, _, kind = team.partition("/")
    # Nobody knows that workers can fail, so nobody is tuned for it. The win map uses
    # the settings of the usual world too.
    same = kind in ("failures", "usual") or RICHER.fullmatch(kind)
    tuned_for = size if same else team
    world, _ = scene(team)
    here = projects(seeded(FINAL), PROJECTS, team)
    rows = torch.arange(PROJECTS, device=DEVICE).repeat(plays)
    project, workers = (pick(part, rows) for part in here)
    if names is None and "strong" in team:
        names = ["fixed", "adaptive"]
    names = names or [*DIRECTORS, "informed", *finished(kind)]
    results = {}
    for name in names:
        look = looks and looks(name)
        if name.startswith("seed"):
            net = load_net(policy_path(name), DEVICE)
            how = dict(heat=best_heat(), world=world, look=look)
            result = run_net(net, project, workers, FINAL + 7, **how)
        else:
            tuned = "adaptive" if name == "informed" else name
            table = {k: v.expand(len(rows)) for k, v in load(tuned, tuned_for).items()}
            known = workers if name == "informed" else None
            director = DIRECTORS[tuned](table, known=known)
            result = play(project, workers, director, seeded(FINAL + 7), world, look)
        results[name] = Result(*(v.view(plays, PROJECTS).mean(dim=0) for v in result))
    results["heuristic"] = results[heuristic(tuned_for)]
    seeds = [results[n] for n in names if n.startswith("seed") and "start" not in n]
    if seeds:
        parts = zip(*seeds, strict=True)
        results["RL"] = Result(*(torch.stack(part).mean(dim=0) for part in parts))
    return results


def compare(teams, _):
    """The main results: means, and the differences on the same projects."""
    everything = {team: play_all(team) for team in teams}
    means, gaps = [], []

    def gap(team, name, other_team, other, values):
        """`values` are differences for each project."""
        for column, value in values.items():
            row = value.mean().item(), 1.96 * value.std().item() / len(value) ** 0.5
            gaps.append((team, name, other_team, other, column, *row))

    def minus(a, b):
        return {c: getattr(a, c) - getattr(b, c) for c in COLUMNS}

    for team, results in everything.items():
        for name, result in results.items():
            means.append((team, name, *(v.mean().item() for v in result)))
            for other in ("fixed", "greedy", "adaptive", "heuristic"):
                if other in results and name != other:
                    gap(team, name, team, other, minus(result, results[other]))
            for strong in ("strong 1", "strong 3"):
                if strong in everything and "strong" not in team:
                    against = everything[strong]["heuristic"]
                    values = minus(result, against)
                    del values["objective"]  # it has no price for the strong money
                    gap(team, name, strong, "heuristic", values)
                    wins = (result.score >= against.score) & (
                        (result.money <= against.money)
                        & (result.minutes <= against.minutes)
                    )
                    gap(team, name, strong, "heuristic", {"wins": wins.float()})
    if {"3", "20"} <= set(teams):  # H15 and H16
        few, many = everything["3"], everything["20"]
        for name in few.keys() & many.keys():
            change = many[name].objective - few[name].objective
            fixed = many["fixed"].objective - few["fixed"].objective
            gap("20 - 3", name, "", "", {"objective": change})
            gap("20 - 3", name, "20 - 3", "fixed", {"objective": change - fixed})
    store("swe_results", ("team", "director", *COLUMNS), means, 2)
    columns = ("team", "director", "other_team", "other", "measure", "gap", "error")
    store("swe_gaps", columns, gaps, 5)
    for team, name, *values in means:
        print(f"{team:20} {name:18}", *(f"{v:9.4f}" for v in values), flush=True)
    for team, name, other_team, other, column, value, error in gaps:
        if column == "objective" and other in ("", "fixed", "heuristic"):
            text = f"{100 * value:6.2f} ± {100 * error:.2f}"
            print(f"{team:20} {name:18} - {other_team} {other:9} {text}", flush=True)


def win_map(*_):
    """Against one strong model: teams with more money, and other false alarms."""
    strong = play_all("strong 1")["heuristic"]
    rows = []
    for size in ("3", "10", "20"):
        names = [heuristic(size), *(n for n in finished() if "start" not in n)]
        for money, false in product((1, 2, 4, 8), (0.05, 0.15, 0.3)):
            team = f"{size}/money {money} false {false}"
            results = play_all(team, plays=1, names=names)
            for name in ("RL", "heuristic"):
                gaps = [getattr(results[name], c) - getattr(strong, c) for c in COLUMNS]
                error = 1.96 * gaps[0].std().item() / PROJECTS**0.5
                means = (gap.mean().item() for gap in gaps[:3])
                rows.append((size, money, false, name, *means, error))
                print(*rows[-1], flush=True)
    columns = (
        "team",
        "money_factor",
        "alarms",
        "director",
        "score",
        "money",
        "minutes",
        "score_error",
    )
    store("swe_win_map", columns, rows, 4)


JOBS = {
    DRAFT: "draft",
    PREPARE: "mocks",
    JOIN: "integration test",
    UNIT: "unit test",
    FIX: "fix",
    COMPACT: "compact",
}
PLACES = ("hub", "inner module", "leaf")
LEVELS = ("no message", "only the verdict", "summary", "full text")


class Habits:
    """Counts what a director does. It can read the hidden values of the world."""

    def __init__(self, runs):
        self.table = torch.zeros((4, len(JOBS), 3), device=DEVICE)
        self.levels = torch.zeros((len(JOBS), 4), device=DEVICE)
        self.drafted = torch.zeros((runs, 16), device=DEVICE)
        self.real = torch.zeros_like(self.drafted, dtype=torch.bool)
        self.sums, self.counts, self.runs = {}, {}, runs

    def add(self, name, values):
        self.sums[name] = self.sums.get(name, 0) + values.double().sum().item()
        self.counts[name] = self.counts.get(name, 0) + values.numel()

    def __call__(self, world, view, order, runs):
        t, item, worker = tables(DEVICE), order[0], order[1]
        on = ~world.done
        job, module = t.job[item], t.module[item]
        self.real[runs] = view.real
        works = (on & (job <= COMPACT)).nonzero()[:, 0]
        r, w, j, m = works, worker[works], job[works], module[works]
        children = view.parents[r, :, m].sum(dim=1)
        place = torch.where(children >= 4, 0, torch.where(children > 0, 1, 2))
        one = torch.ones(len(r), device=DEVICE)
        self.table.index_put_((view.tier[r, w], j, place), one, accumulate=True)
        # Messages, only where there is something to read.
        slot = t.slot[item[r]]
        slot = torch.where(j == JOIN, view.live[r, m].clamp(min=0), slot)
        posts = (view.post_time[r, m, slot] >= 0).sum(dim=1)
        reads = (posts > 0) & ((j == JOIN) | (j == UNIT) | (j == FIX))
        level = t.level[order[2][r]] + 1
        self.levels.index_put_((j[reads], level[reads]), one[reads], accumulate=True)
        most = torch.tensor([1, 3, 1, 3, 10**6, 0], device=DEVICE)
        read = torch.minimum(posts, most[t.which[order[2][r]]])
        self.add("posts read for a fix", read[reads & (j == FIX)])
        self.add("posts read for a test", read[reads & (j != FIX)])
        # Waits and compacts.
        idle = (view.job < 0) & view.price.isfinite()
        self.add("orders to wait with a free worker", (idle.any(1) & (job == WAIT))[on])
        compact = j == COMPACT
        self.add("tokens before a compact", view.context[r, w][compact])
        # Drafts before the parents are integrated, and before they are tested.
        draft = j == DRAFT
        early = (view.parents[r, m] & (view.live[r] < 0)).any(dim=1)
        has = view.parents[r, m].any(dim=1)
        self.add("drafts before all parents are integrated", early[draft & has])
        beside = (view.exists | view.writing)[r, m].any(dim=1)
        self.add("drafts that are a second candidate", beside[draft])
        self.drafted[runs[r[draft]], m[draft]] += 1
        # How good is the chosen tester, compared with its team?
        find = world.team.find
        good = find[..., SIMPLE : SPEED + 1].mean(dim=2) - find[..., RIGHT]
        here = view.price.isfinite()
        mean = (good * here).sum(dim=1) / here.sum(dim=1)
        better = good[r, w] - mean[r]
        third = (3 * (1 - view.minutes / view.full_minutes)).long().clamp(max=2)[r]
        tests = (j == JOIN) | (j == UNIT)
        for i, name in enumerate(("first", "second", "last")):
            chosen = better[tests & (third == i)]
            self.add(f"quality of the testers, {name} third", chosen)
        wrong = world.state != RIGHT
        put = (on & (job == INTEGRATE)).nonzero()[:, 0]
        at = put, module[put], t.slot[item[put]]
        self.add("integrated programs that are wrong", wrong[at])
        self.add("integrated with a reported bug", view.verdicts[at][:, :, BUG].any(1))

    def rows(self):
        for name, value in self.sums.items():
            yield name, value / max(self.counts[name], 1)
        for i, name in JOBS.items():
            yield f"jobs for each project: {name}", self.table[:, i].sum() / self.runs
            for k, level in enumerate(LEVELS):
                if self.levels[i].sum() > 0:
                    share = self.levels[i, k] / self.levels[i].sum()
                    yield f"messages for a {name}: {level}", share
        out = ((self.drafted == 0) & self.real).sum() / self.real.sum()
        yield "modules without a draft", out


def habits(teams, _):
    """What each director does, on the projects for the results."""
    for team in teams:
        if "strong" in team:
            continue
        seen = {}

        def looks(name, seen=seen):
            seen[name] = Habits(PROJECTS)
            return seen[name]

        play_all(team, looks, plays=1)
        rows, cells = [], []
        for name, habit in seen.items():
            rows += [(team, name, what, float(value)) for what, value in habit.rows()]
            for (tier, job, place), count in cells_of(habit.table):
                cells.append((team, name, tier + 1, JOBS[job], PLACES[place], count))
        store("swe_habits", ("team", "director", "habit", "value"), rows, 3)
        columns = ("team", "director", "tier", "job", "place", "jobs")
        store("swe_jobs", columns, cells, 5)
        print(team, "habits stored", flush=True)


def cells_of(table):
    for index in torch.cartesian_prod(*(torch.arange(n) for n in table.shape)).tolist():
        yield index, table[tuple(index)].item() / PROJECTS


def chart(*_):
    """All jobs of one project, for the time chart: the project where the gain of the
    policy over the fixed workflow is the median."""
    results = play_all("10", plays=1)
    gain = results["seed 0"].objective - results["fixed"].objective
    chosen = gain.argsort()[PROJECTS // 2].item()
    rows = []

    def looks(name):
        def look(world, view, order, runs):
            here = (runs == chosen).nonzero()[:, 0]
            if len(here) and not world.done[here[0]]:
                r, t = here[0], tables(DEVICE)
                now = (view.full_minutes - view.minutes)[r].item()
                item, worker = order[0][r], order[1][r].item()
                job, module = t.job[item].item(), t.module[item].item()
                if job not in (WAIT, DELIVER):
                    rows.append((name, len(rows), now, worker, job, module))
                busy = (view.job[r] >= 0).tolist()
                seen.append((name, now, busy))

        return look

    seen = []
    play_all("10", looks, plays=1)
    ended = []
    for name, number, now, worker, job, module in rows:
        later = [t for n, t, busy in seen if n == name and t > now and not busy[worker]]
        end = now if job == INTEGRATE else min(later, default=None)
        ended.append((name, number, chosen, now, end, worker, job, module))
    columns = ("director", "number", "project", "begin", "end", "worker", "job")
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("DROP TABLE IF EXISTS swe_chart")
    store("swe_chart", (*columns, "module"), ended, 2)
    print(
        "project", chosen, "gain", gain[chosen].item(), len(ended), "jobs", flush=True
    )


PARTS = {
    "tune": tune_all,
    "room": room,
    "heat": choose_heat,
    "compare": compare,
    "map": win_map,
    "habits": habits,
    "chart": chart,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", help=", ".join([*PARTS, "train"]))
    teams = [*map(str, SIZES), "strong 1", "strong 3"]
    parser.add_argument("--teams", nargs="*", default=teams)
    parser.add_argument("--directors", nargs="*", help="tune only these")
    parser.add_argument("--seed", type=int, default=0, help="of the training")
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--stop", type=int, help="end the plan of --updates here")
    parser.add_argument("--no-start", action="store_true", help="do not copy first")
    others = ", ".join([*LIMITS, *MECHANISMS, "failures"])
    parser.add_argument("--world", default="", help=f"train more in: {others}")
    options = parser.parse_args()
    for part in options.parts:
        if part == "train":
            start = not options.no_start
            train_policy(
                options.seed, start, options.updates, options.world, options.stop
            )
        else:
            PARTS[part](options.teams, options.directors)


if __name__ == "__main__":
    main()
