"""Roadmap item 6: what should the team share at each budget?

Level R shares the best solution. Level F shares also the notes. No data shows how much
F changes pass chances, overlap and reading cost, so the maps cover a range of each.
Writes the tables share_map, share_stages and share_value of results/results.sqlite,
and the figures docs/figures/share-*.png.
Usage: uv run python scripts/share_levels.py
"""

from itertools import product
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from fit_public_data import ATTEMPTS, load, write
from matplotlib.colors import ListedColormap
from win_maps import COLORS, INK, MUTED, finish, fitted, sampled_ranks

from cheap_teams.baselines import no_sharing
from cheap_teams.fit import measured_overlap
from cheap_teams.one_stage import Model, fail_parts, quantile
from cheap_teams.policies import ExactPlanner
from cheap_teams.stages import Problem, SampledLevel

TASKS = ("MATH", "CodeContests")
GAINS = np.linspace(1, 2, 21)  # mean pass chance with F, divided by that with R
COSTS = np.linspace(0, 1, 21)  # extra reading for F, divided by the cost of an attempt
# How F helps: `beta` makes most stages easier. `alpha` makes models less often stuck.
# The last value is the part of the missing overlap that F adds.
EFFECTS = (("beta", 0.0), ("beta", 0.5), ("alpha", 0.0))
BUDGETS = np.geomspace(1, 1000, 25)  # in attempts at level R
SHARES = np.column_stack([np.linspace(0, 1, 21), np.linspace(1, 0, 21)])
SMALLEST = 0.001  # a smaller difference in pass chance counts as equal
STAGES, ROUNDS = 5, 10
UNITS = 4  # price of an attempt at level R, in units of money
PACK = {"MATH": 1, "CodeContests": 10}  # attempts that the planner buys together


def with_notes(skill, gain, how):
    """Skill at level F, with a mean pass chance that is `gain` times higher."""
    alpha, beta = skill
    mean = alpha / (alpha + beta)
    mean = min(mean * gain, 0.98)
    if how == "beta":
        return alpha, alpha * (1 / mean - 1)
    return beta * mean / (1 - mean), beta


def team_fail(skills, rho, attempts):
    """Failure chance of the best split of each (not whole) number of attempts."""
    splits = (attempts[:, None, None] * SHARES).reshape(-1, 2)
    independent, shared = fail_parts([Model(*s) for s in skills], splits)
    fails = rho * shared + (1 - rho) * independent
    return fails.reshape(len(attempts), -1).min(axis=1)


def order_of(lead):
    """How the better level changes with the budget. `lead` is F minus R."""
    signs = np.sign(np.where(np.abs(lead) < SMALLEST, 0, lead))
    signs = signs[signs != 0]
    if not len(signs):
        return "equal"
    changes = signs[np.append(True, signs[1:] != signs[:-1])]
    names = {1: "F", -1: "R"}
    return " then ".join(names[s] for s in changes)


def map_job(job):
    """One-stage map for one task and one effect of the notes."""
    task, skills, rho, (how, joins) = job
    result = team_fail(skills, rho, BUDGETS)
    rows = []
    for gain in GAINS:
        better = [with_notes(s, gain, how) for s in skills]
        for cost in COSTS:
            notes = team_fail(better, rho + joins * (1 - rho), BUDGETS / (1 + cost))
            order = order_of(result - notes)
            rows.append((task, how, joins, gain, cost, order))
    return rows


def level(skills, rho, price, pack):
    ranks = sampled_ranks(11)
    ranks = np.where(ranks[:, -1:] < rho, ranks[:, :1], ranks[:, :2])
    chances = [quantile(*s, u) for s, u in zip(skills, ranks.T, strict=True)]
    return SampledLevel(1 - (1 - np.column_stack(chances)) ** pack, price)


def stage_job(job):
    """Tasks with several stages: always R, always F, and the best choice."""
    task, skills, rho, (how, joins), gain, reading = job
    pack = PACK[task]
    first = level(skills, rho, UNITS, pack)
    better = [with_notes(s, gain, how) for s in skills]
    notes = level(better, rho + joins * (1 - rho), UNITS + reading, pack)
    attempts = 40
    options = {
        "always R": (first, first),
        "always F": (first, notes),
        "best choice": (first, first, notes),
    }
    budgets = range(2, attempts + 1, 2)
    effect = task, how, joins, gain, reading / UNITS
    rows = []
    for name, levels in options.items():
        problem = Problem(
            levels, STAGES, attempts * UNITS, ROUNDS, 30, (0, 1, 2, 4, 8, 16)
        )
        planner = ExactPlanner(problem)
        rows += [
            (*effect, name, b * pack, planner.value(b * UNITS, ROUNDS)) for b in budgets
        ]
    return rows


def value_job(job):
    """Value of sharing results: level R against no sharing, without a time limit."""
    task, skills, rho = job
    attempts = 30
    first = level(skills, rho, 1, PACK[task])
    problem = Problem((first, first), STAGES, attempts, attempts)
    planner = ExactPlanner(problem)
    alone = no_sharing(first, STAGES, attempts)
    single = [
        ExactPlanner(Problem((one, one), STAGES, attempts, attempts))
        for one in (SampledLevel(first.chances[:, [i]]) for i in (0, 1))
    ]
    return [
        (
            task,
            rho,
            b * PACK[task],
            planner.value(b, attempts),
            alone[b],
            max(p.value(b, attempts) for p in single),
        )
        for b in (5, 10, 20, 30)
    ]


ORDERS = ("R", "R then F", "equal", "F then R", "F", "other")
SHADES = ("#f47230", "#f9c3a3", "#f0f0f0", "#a9cbf5", "#257de0", "#999999")
TITLES = {
    ("beta", 0.0): "F makes most stages easier",
    ("beta", 0.5): "The same, and models think more alike",
    ("alpha", 0.0): "F makes models less often stuck",
}


def plot_map(rows):
    figure, axes = plt.subplots(2, 3, figsize=(10, 6.4), sharex=True, sharey=True)
    for (i, task), (j, effect) in product(enumerate(TASKS), enumerate(EFFECTS)):
        part = [r[5] for r in rows if r[0] == task and r[1:3] == effect]
        codes = [ORDERS.index(o) if o in ORDERS else 5 for o in part]
        grid = np.array(codes).reshape(len(GAINS), len(COSTS)).T
        axes[i, j].pcolormesh(
            GAINS, COSTS, grid, cmap=ListedColormap(SHADES), vmin=-0.5, vmax=5.5
        )
        if i == 0:
            axes[i, j].set_title(TITLES[effect], fontsize=9)
        else:
            axes[i, j].set_xlabel("Mean pass chance, F divided by R")
    for axis, task in zip(axes[:, 0], TASKS, strict=True):
        axis.set_ylabel(f"{task}\nExtra reading cost of F")
    labels = (
        "R at every budget",
        "R on small, F on large",
        "No difference",
        "F on small, R on large",
        "F at every budget",
        "More than one change",
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SHADES]
    figure.legend(
        handles, labels, frameon=False, loc="center left", bbox_to_anchor=(0.8, 0.5)
    )
    finish(figure, axes, "share-map.png", right=0.8)


def plot_stages(rows, shown):
    figure, axes = plt.subplots(1, len(shown), figsize=(10, 3.4), sharey=True)
    for axis, (title, effect) in zip(axes, shown, strict=True):
        found = {(r[5], r[6]): r[7] for r in rows if r[:5] == effect}
        budgets = sorted({b for _, b in found})
        for name, color in (("always R", COLORS[1]), ("always F", COLORS[0])):
            lost = [100 * (found["best choice", b] - found[name, b]) for b in budgets]
            axis.plot(budgets, lost, color=color, lw=2, label=f"A{name[1:]}")
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("Budget in cheap attempts")
    axes[0].set_ylim(-0.2)
    axes[0].set_ylabel("Points lost to the best choice")
    axes[0].legend(frameon=False)
    finish(figure, axes, "share-stages.png")


def main():
    data = load()
    teams = {}
    for task in TASKS:
        names, skills, _ = fitted(data[task])
        names = names[:2]
        rho = measured_overlap([data[task][n] for n in names], ATTEMPTS, 100)
        teams[task] = [tuple(skills[n].values()) for n in names], rho
    maps = [(t, *teams[t], e) for t in TASKS for e in EFFECTS]
    stages = [
        (t, *teams[t], e, gain, reading)
        for t in TASKS
        for e in EFFECTS
        for gain, reading in ((1.25, 1), (1.5, 1), (1.5, 2))
    ]
    overlaps = [(t, teams[t][0], x) for t in TASKS for x in (0, 0.5, 0.7, teams[t][1])]
    with Pool(6) as pool:
        stage = pool.map_async(stage_job, stages, chunksize=1)
        value = pool.map_async(value_job, overlaps, chunksize=1)
        share_map = [row for rows in pool.map(map_job, maps, 1) for row in rows]
        stage = [row for rows in stage.get() for row in rows]
        value = [row for rows in value.get() for row in rows]
    effect = "task, how, overlap_added, gain, reading_cost"
    write(
        {
            "share_map": (f"{effect}, better", share_map),
            "share_stages": (f"{effect}, policy, budget, value", stage),
            "share_value": (
                "task, rho, budget, result_shared, no_sharing, best_single",
                value,
            ),
        }
    )
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED})
    plot_map(share_map)
    plot_stages(
        stage,
        [
            (TITLES[how, joins], ("MATH", how, joins, 1.25, 0.25))
            for how, joins in EFFECTS
        ],
    )


if __name__ == "__main__":
    main()
