"""Roadmap item 8: how fast do PSRL and PPO learn an unknown team of three models?

Points lost are measured against the exact planner that knows the team. Writes the
tables learn_scores, learn_new_team, learn_training and learn_recorded of
results/results.sqlite, and the figure docs/figures/learning.png. Takes about 25
minutes.
Usage: uv run python scripts/learning_curves.py
"""

from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from fit_public_data import ATTEMPTS, load, write
from win_maps import COLORS, INK, MUTED, cheap_models, finish

from cheap_teams.arena import Arena, Rules
from cheap_teams.policies import ExactPlanner, SimpleRule
from cheap_teams.ppo import Net, adapt, play, train
from cheap_teams.psrl import psrl
from cheap_teams.random_teams import Team, draw_teams
from cheap_teams.stages import Problem, SampledLevel, evaluate

RULES = Rules(stages=5, budget=24, rounds=5, sizes=(0, 1, 2, 4, 8))
TEAMS, TASKS = 96, 50  # new teams, and tasks in a row for each of them
FIRST_TEAM = 1000  # seed of the first new team
ALONE = 32  # teams for which PPO starts from nothing
REPEATS = 50  # simulated sequences of tasks for each team, to score PPO
UPDATES, ALONE_UPDATES = 160, 160
TRAINED = "PPO, trained on random teams"
ALONE_NAME = "PPO, trained on the new team"
KNOWN = "simple rule that knows the team"
RUNS = 32  # runs of each learner on the recorded attempts of each task


def new_team(i):
    return draw_teams(np.random.default_rng(FIRST_TEAM + i), 3)


def problem_of(team):
    return Problem(
        team.levels(), RULES.stages, RULES.budget, RULES.rounds, None, RULES.sizes
    )


def many(teams, count):
    """The teams as one table, `count` times each."""
    return Team(
        *(np.repeat(np.stack(part), count, axis=0) for part in zip(*teams, strict=True))
    )


def scores_of(actor, teams, seed=0):
    """Mean share of stages passed for each team and each task."""
    rows = many(teams, REPEATS)
    arena = Arena(
        RULES,
        lambda n: Team(*(part[:n] for part in rows)),
        len(teams) * REPEATS,
        TASKS,
        np.random.default_rng(seed),
    )
    return play(actor, arena).reshape(len(teams), REPEATS, TASKS).mean(axis=1)


def psrl_job(i):
    """Scores of PSRL on one new team, and of the policies that know the team."""
    problem = problem_of(new_team(i))
    best = ExactPlanner(problem).value(RULES.budget, RULES.rounds)
    simple = evaluate(problem, SimpleRule(problem)).passed
    policies = psrl(
        problem, int(new_team(i).reading), ExactPlanner, TASKS, np.random.default_rng(i)
    )
    return best, simple, [evaluate(problem, policy).passed for policy in policies]


def ppo_job(i):
    """Scores of PPO during training: on random teams, or on the one new team `i`."""
    rng = np.random.default_rng(i or 0)
    alone = i is not None
    teams = [new_team(i)] if alone else [new_team(k) for k in range(TEAMS)]

    def draw(count):
        return many(teams, count) if alone else draw_teams(rng, 3, (count,))

    actor = Net(3, rng)
    updates = ALONE_UPDATES if alone else UPDATES
    arena = Arena(RULES, draw, 64 if alone else 512, TASKS, rng)
    curve = [(0, scores_of(actor, teams))]
    for update, tasks in enumerate(train(actor, arena, rng, updates), 1):
        if update in (1, 2, 5, 10, 20, 40, 80, 160):
            curve.append((int(tasks), scores_of(actor, teams)))
    return curve, actor.params


def recorded_job(job):
    """Learners on recorded attempts, which do not follow our law of pass chances.

    Each stage is a random recorded problem. The notes change nothing, but cost money.
    """
    task, chances, params, seed = job
    result, notes = SampledLevel(chances, 3), SampledLevel(chances, 4)
    problem = Problem(
        (result, result, notes),
        RULES.stages,
        RULES.budget,
        RULES.rounds,
        None,
        RULES.sizes,
    )
    best = ExactPlanner(problem).value(RULES.budget, RULES.rounds)
    actor = Net(3, np.random.default_rng(0))
    actor.params = params
    policies = {
        "PSRL": psrl(problem, 1, ExactPlanner, TASKS, np.random.default_rng(seed)),
        TRAINED: adapt(actor, problem, 1, TASKS, np.random.default_rng(seed)),
        KNOWN: [SimpleRule(problem)] * TASKS,
    }
    return [
        (task, name, [100 * (best - evaluate(problem, p).passed) for p in found])
        for name, found in policies.items()
    ]


def interval(lost):
    """Mean and 95% interval over teams. `lost` has one row for each team."""
    pick = np.random.default_rng(0).integers(len(lost), size=(4000, len(lost)))
    means = lost[pick].mean(axis=1)
    return lost.mean(axis=0), *np.percentile(means, [2.5, 97.5], axis=0)


def blocks(setting, method, training, lost):
    """One row for each run and each ten tasks. `lost[run, task]` are points."""
    return [
        (setting, method, training, run, n, float(line[n - 10 : n].mean()))
        for run, line in enumerate(lost)
        for n in range(10, TASKS + 1, 10)
    ]


def tables(scores):
    """The table of all scores, and summaries that compare each method with PSRL."""

    def lost(setting, method, training, tasks, runs=None):
        key = setting, method, training, tasks
        own = sorted(r for r in scores if (*r[:3], r[4]) == key)
        return np.array([r[5] for r in own][:runs])

    def row(setting, method, training, tasks, runs=None):
        """Mean and interval of the points lost, and of the difference to PSRL."""
        own = lost(setting, method, training, tasks, runs)
        more = own - lost(setting, "PSRL", 0, tasks, runs)  # same teams or same runs
        return *map(float, interval(own)), *map(float, interval(more))

    # Training sizes in the order of training.
    kinds = dict.fromkeys((r[0], r[1], r[2]) for r in scores)
    last = {(setting, method): training for setting, method, training in kinds}
    by_ten = [
        (setting, method, n, *row(setting, method, training, n))
        for (setting, method), training in last.items()
        if method != ALONE_NAME
        for n in range(10, TASKS + 1, 10)
    ]
    # The same teams and the same tasks 41 to 50 for each method.
    training_rows = [
        (method, training, *row(setting, method, training, TASKS, ALONE))
        for setting, method, training in kinds
        if setting == "new teams" and method != KNOWN
    ]
    columns = "points_lost, low, high, more_than_psrl, more_low, more_high"
    return {
        "learn_scores": (
            "setting, method, training_tasks, run, tasks, points_lost",
            scores,
        ),
        "learn_new_team": (
            f"method, tasks, {columns}",
            [r[1:] for r in by_ten if r[0] == "new teams"],
        ),
        "learn_training": (f"method, training_tasks, {columns}", training_rows),
        "learn_recorded": (
            f"task, method, tasks, {columns}",
            [r for r in by_ten if r[0] != "new teams"],
        ),
    }


def plot(new_team_rows, training_rows):
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)

    def line(axis, part, name, color):
        x, mean, low, high = np.array(part).T
        axis.plot(x, mean, color=color, lw=2, label=name)
        axis.fill_between(x, low, high, color=color, alpha=0.15)

    for name, color in (("PSRL", COLORS[0]), (TRAINED, COLORS[1]), (KNOWN, MUTED)):
        part = [row[1:5] for row in new_team_rows if row[0] == name]
        line(axes[0], part, name, color)
    part = [row[1:5] for row in training_rows if row[0] == ALONE_NAME and row[1]]
    line(axes[1], part, ALONE_NAME, COLORS[2])
    same = next(row[2] for row in training_rows if row[0] == "PSRL")
    axes[1].axhline(same, color=COLORS[0], ls="--", lw=1.5, label="PSRL, same teams")
    axes[0].set_xlabel("Tasks with the new team")
    axes[1].set_xlabel("Training tasks with the new team, before tasks 41-50")
    axes[1].set_xscale("log")
    axes[0].set_ylim(0)
    axes[0].set_ylabel("Points lost to the exact planner")
    for axis in axes:
        axis.legend(frameon=False)
    finish(figure, axes, "learning.png")


def main():
    data = load()
    chances = {
        task: np.column_stack([data[task][n] for n in cheap_models(data[task])])
        / ATTEMPTS
        for task in ("MATH", "CodeContests")
    }
    with Pool(7) as pool:
        trained = pool.apply_async(ppo_job, (None,))
        alone = pool.map_async(ppo_job, range(ALONE), chunksize=1)
        best, simple, sampled = zip(*pool.map(psrl_job, range(TEAMS), 1), strict=True)
        trained, params = trained.get()
        alone = [curve for curve, _ in alone.get()]
        jobs = [
            (t, p, params, seed) for t, p in chances.items() for seed in range(RUNS)
        ]
        recorded = [row for rows in pool.map(recorded_job, jobs, 1) for row in rows]

    best = np.array(best)[:, None]
    simple = np.repeat(np.array(simple)[:, None], TASKS, axis=1)
    scores = [
        *blocks("new teams", "PSRL", 0, 100 * (best - np.array(sampled))),
        *blocks("new teams", KNOWN, 0, 100 * (best - simple)),
    ]
    for tasks, found in trained:
        scores += blocks("new teams", TRAINED, tasks, 100 * (best - found))
    steps = []
    for step in zip(*alone, strict=True):
        steps.append(round(np.mean([n for n, _ in step])))
        found = np.concatenate([part for _, part in step])
        lost = 100 * (best[:ALONE] - found)
        scores += blocks("new teams", ALONE_NAME, steps[-1], lost)
    for key in dict.fromkeys(row[:2] for row in recorded):
        lost = np.array([row[2] for row in recorded if row[:2] == key])
        scores += blocks(*key, 0, lost)

    found = tables(scores)
    write(found)
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED})
    plot(found["learn_new_team"][1], found["learn_training"][1])


if __name__ == "__main__":
    main()
