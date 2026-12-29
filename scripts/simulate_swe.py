"""Tunes the directors of the SWE simulation, and makes the outputs of
docs/swe/design.md.

Writes the tables `swe_...` in results/results.sqlite. Name the parts to run. Each one
needs the parts before it. More processes can share a part with --teams.
A case is a money limit in dollars and the points for an hour.
"""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from functools import partial
from itertools import pairwise, product
from pathlib import Path

import torch

from cheap_teams.swe_dag import (
    COMPACT,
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
    who,
)
from cheap_teams.swe_directors import DIRECTORS, END, GRID, near, past_edge, settings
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
from cheap_teams.swe_scenes import projects, scene

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "results/results.sqlite"
RUNS = ROOT / "runs/swe"  # the results of each project, for the part `gaps`
SIZES = (1, 3, 5, 10, 20)
LIMITS, HOURS = (8, 20, 50, 150), (1, 5, 15)
CASES = tuple(product(LIMITS, HOURS))
CHECKS = ((8, 1), (50, 5))  # for the teams in another scene
SCENES = ("channel /10", "posts lose more", "no messages", "free memory", "failures")
SCENES = tuple(f"10/{scene}" for scene in SCENES)
TRAINED = (*map(str, SIZES), "strong 1")  # the teams that the policy directs
SEEDS = (0, 1)  # of the policies
# Seeds of the projects. The decision about the world uses ROOM, so FINAL is separate.
TUNING, ROOM, FINAL, TRAINING = 1_000, 2_000, 5_000, 10_000
EDGES, EDGE_PROJECTS = (1_600, 1_700), 2_048  # two sets for the steps past an edge
PROJECTS, PLAYS = 1_000, 4  # for the room and the results, and plays for the results
CHECKED = 256  # tuning projects for each check during the training
COPIES = 400  # updates that copy the heuristic
HEATS = (0, 1)  # 0: the most likely order, 1: an order by chance
BATCH = 16_384
# Rounds of the tuning: settings and projects for each case. The best ones go on, so
# that they and three changed copies of each fill the next round. The last round only
# compares.
ROUNDS = ((64, 48), (32, 128), (16, 256), (4, 1024))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ("director", "team", "limit_usd", "hour")
MEANS = ("score", "dollars", "hours", "objective", "cut", "idle")
OBJECTIVE, IDLE = MEANS.index("objective"), MEANS.index("idle")
JOBS = {
    DRAFT: "draft",
    PREPARE: "mocks",
    JOIN: "integration test",
    UNIT: "unit test",
    FIX: "fix",
    COMPACT: "compact",
    INTEGRATE: "integrate",
}
PLACES = ("hub", "inner module", "leaf", "none")


def seeded(seed):
    return torch.Generator(DEVICE).manual_seed(seed)


def pick(values, rows):
    return type(values)(*(v[rows] for v in values))


def grid_of(name) -> str:
    return "adaptive" if name == "informed" else name


def run(name, table, project, team, seed, world=World) -> Result:
    """Plays each setting of `table` on each project: [setting, project]."""
    count, runs = len(next(iter(table.values()))), len(project.money)
    parts = []
    for rows in torch.arange(count * runs, device=DEVICE).split(BATCH):
        here = pick(project, rows % runs), pick(team, rows % runs)
        chosen = {key: values[rows // runs] for key, values in table.items()}
        known = here[1] if name == "informed" else None
        director = DIRECTORS[grid_of(name)](chosen, known=known)
        parts.append(play(*here, director, seeded(seed + len(parts)), world))
    return Result(*(torch.cat(p).view(count, runs) for p in zip(*parts, strict=True)))


def idle(result: Result):
    """The projects without a job."""
    return (result.money == 0).float()


def measures(result: Result) -> torch.Tensor:
    """The columns MEANS for each project: [MEANS, ...]."""
    result = result._replace(minutes=result.minutes / 60)
    return torch.stack([values.float() for values in (*result, idle(result))])


def means(result: Result) -> list[float]:
    return measures(result).flatten(1).mean(dim=1).tolist()


def tune(name: str, team: str, cases=CASES, rounds=ROUNDS) -> dict:
    """For each case: the best setting on the tuning projects, its objective and its
    share of projects without a job. A case does not depend on the others."""
    return {case: _tune(name, team, case, rounds) for case in cases}


def _tune(name, team, case, rounds):
    project, workers = projects(seeded(TUNING), max(p for _, p in rounds), team, *case)
    world, _ = scene(team)
    grid = grid_of(name)
    table = settings(grid, rounds[0][0], DEVICE)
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
            more = [table, *(near(grid, table, 10 * turn + i) for i in range(3))]
            table = {key: torch.cat([m[key] for m in more]) for key in table}
    # Rounded, because the grid has 0.3 and a 32-bit number is 0.30000001.
    setting = {key: round(values[0].item(), 6) for key, values in table.items()}
    return setting, value[best[0]].item(), idle(result)[best[0]].mean().item()


def store(table, columns, rows, keys, old=()):
    """Replaces the rows with the same first `keys` columns, or all rows if it is 0.
    `old` has more keys to delete, also if they get no new row."""
    names, marks = ", ".join(columns), ", ".join("?" * len(columns))
    same = " AND ".join(f"{c} = ?" for c in columns[:keys]) or "TRUE"
    with closing(sqlite3.connect(DATABASE, timeout=60)) as db, db:
        db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({names})")
        old = [*old, *(r[:keys] for r in rows)]
        db.executemany(f"DELETE FROM {table} WHERE {same}", old)
        db.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)


def ask(query, *values) -> list[tuple]:
    with closing(sqlite3.connect(DATABASE, timeout=60)) as db:
        return db.execute(query, values).fetchall()


def label(name, team, case):
    return f"{team:18} {name:10} ${case[0]:<4} {case[1]:3}"


def tuned(name, team, case) -> tuple[dict, float]:
    """The setting of the tuning, and its objective there."""
    query = """SELECT setting, objective FROM swe_tuned
        WHERE director = ? AND team = ? AND limit_usd = ? AND hour = ?"""
    rows = ask(query, name, team, *case)
    if not rows:
        limit, hour = case
        raise ValueError(
            f"{name} is not tuned for team {team!r} with ${limit} and {hour} points"
            " for an hour"
        )
    ((setting, objective),) = rows
    return json.loads(setting), objective


def load(name, team, case) -> dict[str, torch.Tensor]:
    setting, _ = tuned(name, team, case)
    return {key: torch.tensor([v], device=DEVICE) for key, v in setting.items()}


def best(names, team, case) -> str:
    """The best one of these directors, by the tuning."""
    return max(names, key=lambda name: tuned(name, team, case)[1])


def heuristic(team, case) -> str:
    """The better one of the greedy and the adaptive director."""
    return best(("greedy", "adaptive"), team, case)


def reference(case) -> str:
    """The best tuned director of one strong model."""
    return best(directors("strong 1"), "strong 1", case)


def interval(values):
    """Mean and half of the 95% interval over the projects."""
    return values.mean().item(), (1.96 * values.std() / len(values) ** 0.5).item()


def on_tuning(net, team, cases, count, heat=1.0) -> torch.Tensor:
    """The policy on the tuning projects, all cases in one batch: [MEANS, case,
    project]."""
    parts = [projects(seeded(TUNING), count, team, *case) for case in cases]
    project, workers = (
        type(some[0])(*(torch.cat(values) for values in zip(*some, strict=True)))
        for some in zip(*parts, strict=True)
    )
    policy = Learned(net, heat, TUNING + 2)
    result = play(project, workers, policy, seeded(TUNING + 1))
    return measures(result).view(len(MEANS), len(cases), count)


def directors(team) -> list[str]:
    """The directors that a team can have. A strong team has no broadcast."""
    return [name for name in DIRECTORS if name != "broadcast" or "strong" not in team]


def tuned_directors(team) -> list[str]:
    """Also the adaptive one that knows the true values of the workers, for the room."""
    small = "strong" not in team and "/" not in team
    return directors(team) + ["informed"] * small


def cases_of(team):
    return CHECKS if "/" in team else CASES


def chosen_cases(cases, options):
    return [c for c in cases if c[0] in options.limits and c[1] in options.hours]


def selected(options):
    """All that the command line selects: team, director, case."""
    for team in options.teams:
        for name in tuned_directors(team):
            if name in options.directors:
                for case in chosen_cases(cases_of(team), options):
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


def share(options):
    """Each case can also take the setting that the tuning found for another limit with
    the same value of an hour. This is one more last round of the tuning."""
    runs, seed = ROUNDS[-1][1], TUNING + 100 * (len(ROUNDS) - 1)
    for team, name in dict.fromkeys(job[:2] for job in selected(options)):
        world, _ = scene(team)
        for hour in options.hours:
            cases = [
                c for c in cases_of(team) if c[1] == hour and c[0] in options.limits
            ]
            if len(cases) < 2:
                continue
            found = [tuned(name, team, case)[0] for case in cases]
            found = [s for i, s in enumerate(found) if s not in found[:i]]
            table = {
                key: torch.tensor([float(s[key]) for s in found], device=DEVICE)
                for key in found[0]
            }
            rows = []
            for case in cases:
                here = projects(seeded(TUNING), runs, team, *case)
                result = run(name, table, *here, seed, world=world)
                value, empty = result.objective.mean(dim=1), idle(result).mean(dim=1)
                i = value.argmax().item()
                text = json.dumps(found[i])
                changed = found[i] != tuned(name, team, case)[0]
                rows.append((name, team, *case, text, value[i].item(), empty[i].item()))
                text = f"{100 * value[i].item():6.2f}  {'changed' if changed else ''}"
                print(label(name, team, case), text, flush=True)
            store("swe_tuned", (*KEYS, "setting", "objective", "idle"), rows, 4)


def edges(options):
    """Does one step past the edge of a grid help the tuned settings? A gain counts only
    if both sets of new projects show it. The second set is for the steps that helped on
    the first one."""
    count = helped = 0
    for team, name, case in selected(options):
        setting, _ = tuned(name, team, case)
        steps = past_edge(grid_of(name), setting)
        count += len(steps)
        world, rows = scene(team)[0], []
        for seed in EDGES:
            if not steps:
                break
            table = load(name, team, case)
            table = {k: v.repeat(1 + len(steps)) for k, v in table.items()}
            for row, (key, step) in enumerate(steps.items(), 1):
                table[key][row] = step
            here = projects(seeded(seed), EDGE_PROJECTS, team, *case)
            objective = run(name, table, *here, seed + 7, world=world).objective
            for (key, step), values in zip(
                list(steps.items()), objective[1:], strict=True
            ):
                gain, error = interval(values - objective[0])
                rows.append(
                    (name, team, *case, key, setting[key], step, seed, gain, error)
                )
                text = f"{key} {setting[key]:g} -> {step:g} "
                text += f" {100 * gain:+.2f} ± {100 * error:.2f}"
                print(label(name, team, case), text, flush=True)
                if gain <= error:
                    del steps[key]
        columns = ("setting", "value", "step", "seed", "gain", "error")
        store("swe_edges", (*KEYS, *columns), rows, 4, old=[(name, team, *case)])
        helped += len(steps)
        for key in steps:
            print(label(name, team, case), f"a wider grid of {key} helps", flush=True)
    print(f"{helped} of {count} steps past an edge help")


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
        for case in chosen_cases(cases_of(team), options):
            project, workers = projects(seeded(ROOM), PROJECTS, team, *case)
            results = {}
            for name in tuned_directors(team):
                table, here = load(name, team, case), (project, workers, ROOM + 7)
                results[name] = run(name, table, *here, world)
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


def policy_path(seed) -> Path:
    return DATABASE.with_name(f"swe_policy_seed_{seed}.pt")


def train_policy(options):
    """Copies the best heuristic of each team and case, then improves the policy with
    PPO. Both seeds copy the same heuristics."""
    policy, begin = str(options.seed), time.time()
    # Only a training that comes to its end leaves a policy.
    policy_path(options.seed).unlink(missing_ok=True)
    torch.manual_seed(options.seed)
    rng = seeded(TRAINING + options.seed)
    copied = {
        (team, *case): tuned(heuristic(team, case), team, case)[0]
        for team in TRAINED
        for case in CASES
    }
    net, critic = make(rng)
    runs = Runs(partial(random_teams, rng), options.runs)
    plan = Settings(updates=options.updates, steps=options.steps, stop=options.stop)
    cases = (*CHECKS, (CHECKS[-1][0], HOURS[-1]))
    columns = ("policy", "step", "measure", "value")

    def rows_of(step, start, team, values):
        """`values` is [MEANS, case, project]."""
        for name in ("objective", "hours", "cut", "idle"):
            for case, value in zip(cases, values[MEANS.index(name)], strict=True):
                measure = f"{start}{name} {team} ${case[0]} {case[1]}"
                yield policy, step, measure, value.mean().item()

    teacher, rows = {}, []
    for team in ("3", "10", "20", "strong 1"):
        parts = []
        for case in cases:
            name, here = heuristic(team, case), (seeded(TUNING), CHECKED, team, *case)
            table = load(name, team, case)
            parts.append(measures(run(name, table, *projects(*here), TUNING + 1)))
        teacher[team] = torch.cat(parts, dim=1)
        rows += rows_of(0, "teacher ", team, teacher[team])
    store("swe_training", columns, rows, 1)  # also deletes an earlier training

    def check(step):
        rows, lazy = [], []
        for team, before in teacher.items():
            values = on_tuning(net, team, cases, CHECKED)
            rows += rows_of(step, "", team, values)
            shares = before[IDLE].mean(dim=1), values[IDLE].mean(dim=1)
            for case, old, new in zip(cases, *shares, strict=True):
                if new > 0.3 and old < 0.1:
                    lazy.append(f"team {team} with ${case[0]} and {case[1]} points")
        store("swe_training", columns, rows, 3)
        for *_, measure, value in rows:
            if not measure.startswith("hours"):
                text = f"{measure:30} {100 * value:6.2f}"
                print(f"policy {policy} {step:4} {text}", flush=True)
        # Before the policy changes, this only shows how good the copy is. PPO starts
        # after the updates of the critic, and it can repair the copy.
        if lazy and step > plan.only_critic:
            raise RuntimeError(
                f"after {step} updates, more than 30% of the projects end without a job"
                f" for {', '.join(lazy)}"
            )

    def after(update, numbers):
        nonlocal begin
        card = torch.cuda.max_memory_reserved() / 1e9
        numbers |= dict(seconds=time.time() - begin, memory=card)
        rows = [(policy, update, key, value) for key, value in numbers.items()]
        store("swe_training", columns, rows, 3)
        text = "  ".join(f"{key} {value:.3f}" for key, value in numbers.items())
        print(f"policy {policy} {update:4} {text}", flush=True)
        done = update + 1
        if done == 25 or done % 50 == 0 or done == (plan.stop or plan.updates):
            check(done)
        begin = time.time()

    say = partial(print, "policy", policy, flush=True)
    copy_heuristic(net, runs, Teacher(copied, DEVICE), rng, COPIES, say=say)
    runs.finished.clear()
    check(0)
    print(f"policy {policy} copied after {time.time() - begin:.0f} s", flush=True)
    begin = time.time()
    train(net, critic, runs, rng, plan, after)
    save(net, policy_path(options.seed))


def choose_heat(options):
    """How the policies give their orders: by chance, or always the most likely one."""
    count = ROUNDS[-1][1]  # the projects that gave the objective of the other directors
    for team in options.teams:
        cases = chosen_cases(CASES, options)
        if team not in TRAINED:
            continue
        for seed, heat in product(SEEDS, HEATS):
            start = time.time()
            net = load_net(policy_path(seed), DEVICE)
            values = on_tuning(net, team, cases, count, heat)[OBJECTIVE].mean(dim=1)
            rows = [
                (str(seed), team, *case, heat, value)
                for case, value in zip(cases, values.tolist(), strict=True)
            ]
            columns = ("policy", *KEYS[1:], "heat", "objective")
            store("swe_heat", columns, rows, 5)
            text = f"{100 * values.mean().item():6.2f}  {time.time() - start:.0f} s"
            print(f"policy {seed}  {team:9} heat {heat} {text}", flush=True)


def best_heat() -> float:
    """One choice for both policies, all teams and all cases."""
    rows = ask(
        """SELECT heat, COUNT(*) FROM swe_heat GROUP BY heat
        ORDER BY AVG(objective) DESC"""
    )
    count = len(SEEDS) * len(TRAINED) * len(CASES)
    if sorted(rows) != [(heat, count) for heat in HEATS]:
        raise ValueError("run the part heat first, for all teams and cases")
    return rows[0][0]


def fable(case) -> tuple[str, float]:
    """The better director of one strong model on the tuning projects, and its
    objective there: the best tuned one, or the mean of the policies."""
    name = reference(case)
    value = tuned(name, "strong 1", case)[1]
    query = """SELECT AVG(objective) FROM swe_heat
        WHERE team = 'strong 1' AND limit_usd = ? AND hour = ? AND heat = ?"""
    ((learned,),) = ask(query, *case, best_heat())
    return ("rl", learned) if learned > value else (name, value)


def tuned_for(team) -> str:
    """Nobody knows that workers can fail, so nobody is tuned for it."""
    return "10" if team == "10/failures" else team


def policies() -> list[str]:
    return [f"rl {seed}" for seed in SEEDS]


def final(name, team, case, rows, look=None, first=None, any_worker=False) -> Result:
    """Plays these projects for the results. `first` leaves only so many workers."""
    project, workers = projects(seeded(FINAL), PROJECTS, team, *case)
    project, workers = pick(project, rows), pick(workers, rows)
    if first is not None:
        price = workers.price.clone()
        price[:, first:] = torch.inf
        workers = workers._replace(price=price)
    if name in policies():
        net = load_net(policy_path(name.removeprefix("rl ")), DEVICE)
        director = Learned(net, best_heat(), FINAL + 8, any_worker=any_worker)
    else:
        table = load(name, tuned_for(team), case)
        director = DIRECTORS[name]({k: v.expand(len(rows)) for k, v in table.items()})
    world, _ = scene(team)
    return play(project, workers, director, seeded(FINAL + 7), world, look)


def final_means(*args, **how) -> torch.Tensor:
    """All projects for the results, as means over the plays: [MEANS, project]."""
    rows = torch.arange(PROJECTS, device=DEVICE).repeat(PLAYS)
    result = final(*args, rows, **how)
    return measures(result).view(len(MEANS), PLAYS, PROJECTS).mean(dim=1)


def results_path(team, case) -> Path:
    return RUNS / f"{team.replace('/', ' in ')} ${case[0]} {case[1]}.pt"


def compare(options):
    """The results of all directors. The part `gaps` compares them."""
    RUNS.mkdir(parents=True, exist_ok=True)
    for team in options.teams:
        # The policy never saw three strong models.
        learned = policies() if team in (*TRAINED, *SCENES) else []
        for case in chosen_cases(cases_of(team), options):
            results = {}
            for name in (*directors(team), *learned):
                start = time.time()
                results[name] = final_means(name, team, case)
                show(name, team, case, results[name], f"{time.time() - start:.0f} s")
            if learned:
                seeds = [results[name] for name in learned]
                results["rl"] = torch.stack(seeds).mean(dim=0)
                show("rl", team, case, results["rl"])
            rows = [
                (name, team, *case, *values.mean(dim=1).tolist())
                for name, values in results.items()
            ]
            store("swe_results", (*KEYS, *MEANS), rows, 4)
            torch.save(results, results_path(team, case))


def show(name, team, case, values, text=""):
    score, money, hours, objective, cut, share = values.mean(dim=1).tolist()
    print(
        label(name, team, case),
        f"score {100 * score:5.1f}  ${money:6.2f}  {hours:5.2f} h",
        f" objective {100 * objective:6.2f}  cut {cut:4.0%}  idle {share:4.0%}  {text}",
        flush=True,
    )


def played(team, case) -> dict[str, torch.Tensor]:
    """The results of `compare`, also under the names that the tuning gives."""
    results = torch.load(results_path(team, case), map_location=DEVICE)
    own = tuned_for(team)
    results["best heuristic"] = results[heuristic(own, case)]
    results["best baseline"] = results[best(directors(team), own, case)]
    if team == "strong 1":
        results["fable"] = results[fable(case)[0]]
    return results


def gaps(options):
    """Differences on the same projects, for each case and as a mean over the cases. It
    needs all cases, so --limits and --hours change nothing."""
    learned = (*policies(), "rl")
    for team in options.teams:
        if team not in (*TRAINED, *SCENES):
            continue
        cases, rows = cases_of(team), []
        here = {case: played(team, case) for case in cases}

        def add(name, other, other_team, there, here=here, rows=rows, team=team):
            parts = {case: here[case][name] - there[case][other] for case in here}
            parts["all", "all"] = torch.stack(list(parts.values())).mean(dim=0)
            for (limit, hour), values in parts.items():
                key = (name, team, limit, hour, other, other_team, hour)
                for measure, value in zip(MEANS[:4], values, strict=False):
                    rows.append((*key, measure, *interval(value)))

        for name in learned:
            for other in (*directors(team), "best heuristic"):
                add(name, other, team, here)
        if team in SCENES:
            usual = {case: played("10", case) for case in cases}
            for name in (*directors(team), "best heuristic", *learned):
                add(name, name, "10", usual)
        else:
            for name, (hour, more) in product(learned, pairwise(HOURS)):
                i = MEANS.index("hours")
                parts = {
                    limit: here[limit, hour][name][i] - here[limit, more][name][i]
                    for limit in LIMITS
                }
                parts["all"] = torch.stack(list(parts.values())).mean(dim=0)
                for limit, value in parts.items():
                    key = (name, team, limit, hour, name, team, more, "hours")
                    rows.append((*key, *interval(value)))
        if team == "10":
            few = {case: played("3", case) for case in cases}
            for name in learned:
                add(name, name, "3", few)
        if team == "strong 1":
            chosen = [(*case, *fable(case)) for case in cases]
            store("swe_fable", (*KEYS[2:], "director", "objective"), chosen, 2)
        elif team not in SCENES:
            strong = {case: played("strong 1", case) for case in cases}
            for name in (*learned, "best baseline"):
                add(name, "fable", "strong 1", strong)
        others = ("other", "other_team", "other_hour", "measure")
        store("swe_gaps", (*KEYS, *others, "gap", "error"), rows, 8)
        for name, _, limit, hour, *key, measure, gap, error in rows:
            if limit == "all" and measure in ("objective", "hours"):
                unit = 100 if measure == "objective" else 1
                text = f"{unit * gap:6.2f} ± {unit * error:.2f} {measure}"
                other = " ".join(map(str, key))
                print(f"{team:18} {name:14} {hour} - {other:32} {text}", flush=True)


def checks(options):
    """The policy and the baselines in other worlds."""
    options = argparse.Namespace(**{**vars(options), "teams": SCENES})
    compare(options)
    gaps(options)


class Habits:
    """Sees all orders of a small team, and measures how it uses its workers."""

    def __init__(self, plays, count, workers):
        self.shape, runs = (plays, count), plays * count
        self.minutes = torch.zeros(runs, device=DEVICE)
        self.busy = torch.zeros((runs, workers), device=DEVICE)
        self.jobs = torch.zeros((3, COMPACT + 1, len(PLACES)), device=DEVICE)
        self.tests = []  # run, minute, and how much better the tester is

    def __call__(self, world, view, order, runs):
        t, item, worker = tables(DEVICE), order[0], order[1]
        on, job, module = ~world.done, t.job[item], t.module[item]
        r = (on & (job == WAIT)).nonzero()[:, 0]
        passed = world.end[r].amin(dim=1).clamp(max=world.guard) - world.now[r]
        self.minutes[runs[r]] += passed
        self.busy[runs[r]] += passed[:, None] * (world.job[r] >= 0)

        r = (on & (job <= COMPACT)).nonzero()[:, 0]
        tier, children = view.tier[r, worker[r]], view.parents[r, :, module[r]].sum(1)
        place = torch.where(children >= 4, 0, torch.where(children > 0, 1, 2))
        place = place.masked_fill(job[r] == COMPACT, PLACES.index("none"))
        one = torch.ones(len(r), device=DEVICE)
        self.jobs.index_put_((tier, job[r], place), one, accumulate=True)

        # Only tests with a choice: more than one free tester of this tier.
        find = world.team.find
        good = find[..., SIMPLE : SPEED + 1].mean(dim=2) - find[..., RIGHT]
        free = who(view, item) & (view.tier == view.tier.gather(1, worker[:, None]))
        count = free.sum(dim=1)
        better = good.gather(1, worker[:, None])[:, 0] - (good * free).sum(1) / count
        r = (on & ((job == JOIN) | (job == UNIT)) & (count > 1)).nonzero()[:, 0]
        self.tests.append((runs[r], view.now[r], better[r]))

    def measures(self) -> dict[str, torch.Tensor]:
        """Means over the plays of each project. The quality of the testers is NaN for
        a project without such a test."""
        work = self.busy.sum(dim=1)
        same_time = work / self.minutes.clamp(min=1e-9)
        shares = self.busy / work.clamp(min=1e-9)[:, None]
        effective = (work > 0) / shares.square().sum(dim=1).clamp(min=1e-9)
        values = {
            "jobs at the same time": same_time,
            "share of busy minutes": same_time / self.busy.shape[1],
            "effective workers": effective,
        }
        values = {name: v.view(self.shape).mean(dim=0) for name, v in values.items()}
        run, now, better = (torch.cat(part) for part in zip(*self.tests, strict=True))
        part = now / self.minutes[run].clamp(min=1e-9)
        thirds = {"first third": part < 1 / 3, "last third": part >= 2 / 3}
        for name, here in thirds.items():
            total = torch.zeros((2, self.shape[1]), device=DEVICE)
            both = torch.stack([better[here], torch.ones_like(better[here])])
            total.index_add_(1, run[here] % self.shape[1], both)
            values[f"testers, {name}"] = total[0] / total[1]
        return values


def use(options):
    """How the policies and the best heuristic use ten workers, and if they find the
    good testers of ten and twenty."""
    sizes = [team for team in ("10", "20") if team in options.teams]
    for team, case in product(sizes, chosen_cases(CHECKS, options)):
        seen, jobs = {}, {}
        for name in (*policies(), "best heuristic"):
            start = time.time()
            real = heuristic(team, case) if name == "best heuristic" else name
            habits = Habits(PLAYS, PROJECTS, int(team))
            values = final_means(real, team, case, look=habits)
            seen[name] = habits.measures()
            jobs[name] = habits.jobs / (PLAYS * PROJECTS)
            if team == "10" and name in policies():
                few = final_means(real, team, case, first=3)
                random = final_means(real, team, case, any_worker=True)
                gain = "value of the other workers", "value of the choice"
                cut = "cut with three workers", "cut with a random worker"
                for other, one, two in zip((few, random), gain, cut, strict=True):
                    seen[name][one] = (values - other)[OBJECTIVE]
                    seen[name][two] = other[MEANS.index("cut")]
            print(label(name, team, case), f"{time.time() - start:.0f} s", flush=True)
        seen["rl"] = {
            measure: torch.stack([seen[name][measure] for name in policies()]).nanmean(
                dim=0
            )
            for measure in seen[policies()[0]]
        }
        jobs["rl"] = torch.stack([jobs[name] for name in policies()]).mean(dim=0)
        rows = []
        for name, values in seen.items():
            for measure, value in values.items():
                value = value[~value.isnan()]
                if len(value) > 1 and (team == "10" or measure.startswith("testers")):
                    rows.append((name, team, *case, measure, *interval(value)))
                    text = "{:7.3f} ± {:.3f}".format(*rows[-1][-2:])
                    print(label(name, team, case), f"{measure:28} {text}", flush=True)
        store("swe_use", (*KEYS, "measure", "value", "error"), rows, 4)
        if team == "10":
            cells = [
                (name, team, *case, tier, JOBS[job], place, table[tier, job, i].item())
                for name, table in jobs.items()
                for tier, job in product(range(3), range(COMPACT + 1))
                for i, place in enumerate(PLACES)
                if (place == "none") == (job == COMPACT)
            ]
            store("swe_jobs", (*KEYS, "tier", "job", "place", "jobs"), cells, 4)


def chart(_):
    """All jobs of one project: the one where the objective of the policies with ten
    workers is the median of the projects for the results."""
    case = CHECKS[-1]
    number = played("10", case)["rl"][OBJECTIVE].median(dim=0).indices.item()
    strong = fable(case)[0]
    rows = []
    for name, team in (
        ("rl 0", "10"),
        ("fixed", "10"),
        ("rl 0" if strong == "rl" else strong, "strong 1"),
    ):
        bars = {}  # begin and worker -> end, job, module

        def look(world, view, order, runs, bars=bars):
            t, now = tables(DEVICE), world.now[0].item()
            for i in (world.job[0] >= 0).nonzero()[:, 0].tolist():
                job, module = world.job[0, i].item(), world.at[0, i, 0].item()
                module = None if job == COMPACT else module
                bars[world.start[0, i].item(), i] = world.end[0, i].item(), job, module
            if t.job[order[0][0]] == INTEGRATE:
                module = t.module[order[0][0]].item()
                bars[now, f"module {module}"] = now, INTEGRATE, module

        one = torch.tensor([number], device=DEVICE)
        last = final(name, team, case, one, look).minutes.item()
        ordered = sorted(bars.items(), key=lambda bar: bar[0][0])
        for place, ((begin, worker), (end, job, module)) in enumerate(ordered):
            worker = None if job == INTEGRATE else worker
            # A job that still runs at the end is lost.
            hours = begin / 60, min(end, last) / 60
            key = (name, team, *case, place, number)
            rows.append((*key, *hours, worker, JOBS[job], module))
        print(label(name, team, case), f"project {number}, {len(bars)} bars")
    columns = ("number", "project", "begin", "end", "worker", "job", "module")
    store("swe_chart", (*KEYS, *columns), rows, 0)


PARTS = {
    "speed": speed,
    "tune": tune_all,
    "share": share,
    "edges": edges,
    "room": room,
    "train": train_policy,
    "heat": choose_heat,
    "compare": compare,
    "gaps": gaps,
    "checks": checks,
    "use": use,
    "chart": chart,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", choices=PARTS)
    teams = [*map(str, SIZES), "strong 1", "strong 3"]
    parser.add_argument("--teams", nargs="+", default=teams)
    parser.add_argument(
        "--directors",
        nargs="+",
        choices=[*DIRECTORS, "informed"],
        default=[*DIRECTORS, "informed"],
        help="tune only these, and check only their edges",
    )
    only = dict(nargs="+", type=float, help="only the cases with these values")
    parser.add_argument("--limits", choices=LIMITS, default=LIMITS, **only)
    parser.add_argument("--hours", choices=HOURS, default=HOURS, **only)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0, help="to train")
    plan = Settings()
    parser.add_argument("--updates", type=int, default=plan.updates)
    parser.add_argument("--stop", type=int, help="end the plan of --updates here")
    text = "orders of a collection for each project"
    parser.add_argument("--steps", type=int, default=plan.steps, help=text)
    text = "projects side by side in the training"
    parser.add_argument("--runs", type=int, default=1024, help=text)
    options = parser.parse_args()
    for part in options.parts:
        PARTS[part](options)


if __name__ == "__main__":
    main()
