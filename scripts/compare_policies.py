"""Roadmap item 7: how much is exact planning worth?

Compares policies on random teams from the ranges of the public data. Scores are exact.
Writes the tables team, policy_score, policy_loss, policy_cases and policy_notes of
results/results.sqlite, and the figure docs/figures/planning-gain.png. Takes about 15
minutes.
Usage: uv run python scripts/compare_policies.py
"""

from itertools import product
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from fit_public_data import load, write
from win_maps import COLORS, INK, MUTED, finish, fitted

from cheap_teams.baselines import no_sharing
from cheap_teams.policies import EqualTurns, ExactPlanner, SimpleRule, StageShares
from cheap_teams.random_teams import Team, draw_teams
from cheap_teams.stages import Level, Problem, evaluate

TEAMS = 100
STAGES = 5
BUDGET, ROUNDS = 48, 10  # an attempt costs 2 to 4 units
CASES = [(b, t) for b in (8, 16, 32, 48) for t in (5, 10)]
SIZES = (0, 1, 2, 3, 4, 6, 8)  # attempts of one model in one round
GAINS = (1.0, 1.1, 1.25, 1.5)  # mean pass chance at level F, divided by that at R
NOTES_BUDGET, NOTES_TEAMS = 32, 50


class PlannerShares(SimpleRule):
    """The simple rule, but the planner chooses the share level."""

    def __init__(self, problem, planner):
        super().__init__(problem)
        self.share = planner.share


def single_values(levels, budget):
    """Planner of each model alone, with any number of attempts in a round.

    It also stands for a team of copies, because copies share their pass chance.
    """
    return [
        ExactPlanner(
            Problem(
                tuple(Level((v.models[i],), 0) for v in levels), STAGES, budget, ROUNDS
            )
        )
        for i in range(len(levels[0].models))
    ]


def team_job(seed):
    team = draw_teams(np.random.default_rng(seed), 3)
    levels = team.levels()
    planner = ExactPlanner(Problem(levels, STAGES, BUDGET, ROUNDS, None, SIZES))
    singles = single_values(levels, BUDGET)
    alone = no_sharing(levels[0], STAGES, BUDGET)
    rows = []
    for budget, rounds in CASES:
        problem = Problem(levels, STAGES, budget, rounds, None, SIZES)
        scores = {
            "exact planner": planner.value(budget, rounds),
            "simple rule": evaluate(problem, SimpleRule(problem)).passed,
            "simple rule, planner shares": evaluate(
                problem, PlannerShares(problem, planner)
            ).passed,
            "simple rule, stage shares": evaluate(problem, StageShares(problem)).passed,
            "equal turns": evaluate(problem, EqualTurns(problem)).passed,
            "best single model": max(p.value(budget, rounds) for p in singles),
            "no sharing": alone[budget],
        }
        rows += [(seed, budget, rounds, name, v) for name, v in scores.items()]
    numbers = [float(x) for part in team for x in np.atleast_1d(part)]
    return (seed, *numbers), rows


def notes_job(job):
    """Points that the simple rule and the best single model lose for one team."""
    source, gain, team = job
    levels = team.levels()
    planner = ExactPlanner(Problem(levels, STAGES, NOTES_BUDGET, ROUNDS, None, SIZES))
    singles = single_values(levels, NOTES_BUDGET)
    rows = []
    for rounds in (5, ROUNDS):
        best = planner.value(NOTES_BUDGET, rounds)
        problem = Problem(levels, STAGES, NOTES_BUDGET, rounds, None, SIZES)
        simple = evaluate(problem, SimpleRule(problem)).passed
        single = max(p.value(NOTES_BUDGET, rounds) for p in singles)
        key = source, gain, int(team.reading)
        rows.append((*key, 100 * (best - simple), 100 * (best - single)))
    return rows


def notes_teams():
    """Teams for each gain of F: random ones, and ones with skills of public data."""
    data = load()
    for gain in GAINS:
        for seed, reading in product(range(NOTES_TEAMS), (0, 1, 2)):
            team = draw_teams(np.random.default_rng(seed), 3)
            notes = {"gain": np.array(gain), "reading": np.array(reading)}
            yield "random teams", gain, team._replace(**notes)
        for task in ("MATH", "CodeContests"):
            names, skills, rho = fitted(data[task])
            alpha, beta = np.array([tuple(skills[n].values()) for n in names]).T
            for reading, unstuck in product((0, 1, 2), (False, True)):
                yield (
                    task,
                    gain,
                    Team(
                        alpha,
                        beta,
                        np.array(rho),
                        np.array(gain),
                        np.array(unstuck),
                        np.array(0.25),
                        np.full(len(names), 3),
                        np.array(reading),
                    ),
                )


def cases(teams, scores):
    """Mean loss for kinds of random team, over the budgets of 32 and 48."""
    value = {row[:4]: row[4] for row in scores}
    lost = {}
    for name in ("simple rule", "best single model"):
        rows = [
            [
                100 * (value[t, *case, "exact planner"] - value[t, *case, name])
                for case in CASES
                if case[0] >= 32
            ]
            for t in range(TEAMS)
        ]
        lost[name] = np.mean(rows, axis=1)
    table = np.array(teams)
    alpha, gain, unstuck, reading = (
        table[:, 1:4].mean(axis=1),
        table[:, 8],
        table[:, 9],
        table[:, -1],
    )
    kinds = {
        "all": alpha > 0,
        "mean alpha below 0.1": alpha < 0.1,
        "mean alpha from 0.1 to 0.4": (alpha >= 0.1) & (alpha < 0.4),
        "mean alpha from 0.4": alpha >= 0.4,
        "gain of F below 1.1, free": (gain < 1.1) & (reading == 0),
        "gain of F below 1.1, reading costs money": (gain < 1.1) & (reading > 0),
        "gain of F from 1.1, free": (gain >= 1.1) & (reading == 0),
        "gain of F from 1.1, reading costs money": (gain >= 1.1) & (reading > 0),
        "F raises alpha": unstuck == 1,
        "F lowers beta": unstuck == 0,
    }
    return [
        (name, int(rows.sum()), *(float(part[rows].mean()) for part in lost.values()))
        for name, rows in kinds.items()
    ]


def losses(scores):
    """Points lost to the exact planner: mean, 95% interval, share of teams above 1."""
    value = {row[:4]: row[4] for row in scores}
    pick = np.random.default_rng(0).integers(TEAMS, size=(4000, TEAMS))
    rows = []
    for (budget, rounds), name in product(CASES, dict.fromkeys(r[3] for r in scores)):
        lost = 100 * np.array(
            [
                value[t, budget, rounds, "exact planner"]
                - value[t, budget, rounds, name]
                for t in range(TEAMS)
            ]
        )
        low, high = np.percentile(lost[pick].mean(axis=1), [2.5, 97.5])
        rows.append(
            (budget, rounds, name, lost.mean(), low, high, float(np.mean(lost > 1)))
        )
    return rows


def plot(rows):
    shown = {
        "simple rule": COLORS[0],
        "simple rule, stage shares": COLORS[1],
        "best single model": COLORS[2],
    }
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for axis, rounds in zip(axes, (5, 10), strict=True):
        for name, color in shown.items():
            part = np.array(
                [(r[0], *r[3:6]) for r in rows if r[1] == rounds and r[2] == name]
            )
            axis.plot(part[:, 0], part[:, 1], color=color, lw=2, label=name)
            axis.fill_between(
                part[:, 0], part[:, 2], part[:, 3], color=color, alpha=0.15
            )
        axis.axhline(1, color=MUTED, lw=1, ls=":")
        axis.set_title(f"{rounds} rounds", fontsize=9)
        axis.set_xlabel("Budget (one attempt costs 2 to 4)")
    axes[0].set_ylabel("Points lost to the exact planner")
    axes[0].legend(frameon=False)
    finish(figure, axes, "planning-gain.png")


def main():
    with Pool(6) as pool:
        teams, scores = zip(*pool.map(team_job, range(TEAMS), chunksize=1), strict=True)
        notes = pool.map(notes_job, notes_teams(), chunksize=1)
    notes = [row for rows in notes for row in rows]
    groups = {row[:3]: [r[3:] for r in notes if r[:3] == row[:3]] for row in notes}
    scores = [row for rows in scores for row in rows]
    lost = losses(scores)
    write(
        {
            "team": (
                "team, alpha_1, alpha_2, alpha_3, beta_1, beta_2, beta_3, rho, gain, "
                "unstuck, joins, price_1, price_2, price_3, reading",
                teams,
            ),
            "policy_score": ("team, budget, rounds, policy, passed", scores),
            "policy_loss": (
                "budget, rounds, policy, points_lost, low, high, above_1_point",
                lost,
            ),
            "policy_cases": (
                "teams_with, teams, simple_rule_loss, single_model_loss",
                cases(teams, scores),
            ),
            "policy_notes": (
                "teams, gain, reading, simple_rule_loss, single_model_loss",
                [(*k, *np.mean(rows, axis=0).tolist()) for k, rows in groups.items()],
            ),
        }
    )
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED})
    plot(lost)


if __name__ == "__main__":
    main()
