"""Roadmap item 9: teams of eight models, for which exact planning is not possible.

All teams are new to the learners. Writes the tables large_team_scores, large_team,
large_team_known, large_team_check and large_team_training of results/results.sqlite,
and the figure docs/figures/large-team.png. Takes about 25 minutes.
Usage: uv run python scripts/large_team.py
"""

from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from fit_public_data import write
from learning_curves import RULES, TASKS, interval, problem_of
from win_maps import COLORS, INK, MUTED, finish

from cheap_teams.arena import Arena
from cheap_teams.policies import BestFew, ExactPlanner, SimpleRule, StageShares
from cheap_teams.ppo import Net, adapt, train
from cheap_teams.psrl import psrl
from cheap_teams.random_teams import draw_teams
from cheap_teams.stages import evaluate

MODELS, TEAMS = 8, 48
FIRST_TEAM = 2000  # seed of the first new team
UPDATES = {3: 160, MODELS: 120}  # size of the random teams in training: PPO updates
KNOWN = {
    "plan for the best three": BestFew,
    "plan for the best one": lambda problem: BestFew(problem, 1),
    "simple rule": SimpleRule,
    "simple rule, stage shares": StageShares,
}
CHECKED = {4: 48, 5: 14}  # size: new teams for which we also make the exact plan
PLANNED = "PSRL, plan for the best three"
LEARNERS = {
    PLANNED: COLORS[0],
    "PSRL, simple rule": COLORS[2],
    f"PPO, trained on teams of {MODELS}": COLORS[1],
    "PPO, trained on teams of 3": MUTED,
}


def train_job(models):
    """Parameters of PPO after training on random teams, and the tasks this took."""
    rng = np.random.default_rng(0)
    arena = Arena(RULES, lambda n: draw_teams(rng, models, (n,)), 512, TASKS, rng)
    actor = Net(3, rng)
    for tasks in train(actor, arena, rng, UPDATES[models]):
        pass
    return actor.params, int(tasks)


def scores(problem, policies):
    return [evaluate(problem, policy).passed for policy in policies]


def psrl_job(job):
    """Scores of PSRL with one of its two ways to plan, on one new team."""
    seed, name = job
    team = draw_teams(np.random.default_rng(FIRST_TEAM + seed), MODELS)
    planner = BestFew if name == PLANNED else SimpleRule
    rng, problem = np.random.default_rng(seed), problem_of(team)
    return scores(problem, psrl(problem, int(team.reading), planner, TASKS, rng))


def ppo_job(job):
    seed, params = job
    team = draw_teams(np.random.default_rng(FIRST_TEAM + seed), MODELS)
    rng, problem = np.random.default_rng(seed), problem_of(team)
    actor = Net(3, rng)
    actor.params = params
    return scores(problem, adapt(actor, problem, int(team.reading), TASKS, rng))


def known_job(seed):
    """Scores of the policies that know the team."""
    problem = problem_of(draw_teams(np.random.default_rng(FIRST_TEAM + seed), MODELS))
    return scores(problem, (make(problem) for make in KNOWN.values()))


def check_job(job):
    """Points that the plan for the best three loses to the exact plan."""
    models, seed = job
    problem = problem_of(draw_teams(np.random.default_rng(FIRST_TEAM + seed), models))
    best, few = scores(problem, (ExactPlanner(problem), BestFew(problem)))
    return models, seed, 100 * (best - few)


def check(pool):
    """Compare the plan for the best three with the exact plan for smaller teams."""
    jobs = [(models, seed) for models in (5, 4) for seed in range(CHECKED[models])]
    return "models, team, points_lost", pool.map(check_job, jobs, 1)


def tables(scores):
    """The table of all scores, and summaries over the teams."""

    def passed(name, blocks):
        """Points of each team, as the mean of some blocks of ten tasks."""
        own = sorted(r for r in scores if r[0] == name and r[2] in blocks)
        return np.array([[r[3] for r in own if r[2] == n] for n in blocks]).mean(0)

    best = 100 * passed("plan for the best three", [0])
    ends = range(10, TASKS + 1, 10)
    known_rows = []
    for name in KNOWN:
        own = 100 * passed(name, [0])
        known_rows.append((name, *interval(own), *interval(best - own)))
    rows = []
    for name in LEARNERS:
        for label, blocks in (*((n, [n]) for n in ends), ("all", ends)):
            own, planned = 100 * passed(name, blocks), 100 * passed(PLANNED, blocks)
            rows.append((name, label, *interval(best - own), *interval(planned - own)))
    return {
        "large_team_scores": ("method, team, tasks, passed", scores),
        "large_team": (
            "method, tasks, points_lost, low, high, "
            "more_than_planned, more_low, more_high",
            rows,
        ),
        "large_team_known": (
            "policy, passed, passed_low, passed_high, points_lost, low, high",
            known_rows,
        ),
    }


def main():
    seeds = range(TEAMS)
    names = list(LEARNERS)
    with Pool(7) as pool:
        nets = pool.map_async(train_job, (MODELS, 3), chunksize=1)
        known = np.array(pool.map(known_job, seeds, 1))
        found = {
            name: pool.map_async(psrl_job, [(s, name) for s in seeds], 1)
            for name in names[:2]
        }
        found = {name: result.get() for name, result in found.items()}
        for name, (params, _) in zip(names[2:], nets.get(), strict=True):
            found[name] = pool.map(ppo_job, [(s, params) for s in seeds], 1)
        checked = check(pool)
    scores = [
        (name, team, 0, float(known[team, i]))
        for i, name in enumerate(KNOWN)
        for team in seeds
    ]
    for name, values in found.items():
        scores += [
            (name, team, n, float(np.mean(line[n - 10 : n])))
            for team, line in enumerate(values)
            for n in range(10, TASKS + 1, 10)
        ]
    summaries = tables(scores)
    trained = [
        (models, UPDATES[models], tasks)
        for models, (_, tasks) in zip((MODELS, 3), nets.get(), strict=True)
    ]
    write(
        {
            **summaries,
            "large_team_check": checked,
            "large_team_training": ("models, updates, tasks", trained),
        }
    )
    rows = summaries["large_team"][1]
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED})
    figure, axis = plt.subplots(figsize=(6.5, 3.8))
    for name, color in LEARNERS.items():
        part = np.array([r[1:5] for r in rows if r[0] == name and r[1] != "all"])
        axis.plot(part[:, 0], part[:, 1], color=color, lw=2, label=name)
        axis.fill_between(part[:, 0], part[:, 2], part[:, 3], color=color, alpha=0.12)
    axis.axhline(0, color=INK, lw=1)
    axis.set_xlabel("Tasks with the new team")
    axis.set_ylabel("Points lost to the plan for the best three\nthat knows the team")
    axis.legend(frameon=False)
    finish(figure, [axis], "large-team.png")


if __name__ == "__main__":
    main()
