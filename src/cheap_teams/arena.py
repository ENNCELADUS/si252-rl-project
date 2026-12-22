"""Many simulated tasks at the same time, for PPO.

One episode is a sequence of tasks with one team. A round is built from small choices:
one more step for a model, run the round, or a share level after a pass. So the number
of choices grows with the number of models, not with the number of possible rounds.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from cheap_teams.one_stage import quantile
from cheap_teams.random_teams import Team

SAME_TASK, NEW_TASK, NEW_TEAM = 0, 1, 2


class Rules(NamedTuple):
    stages: int
    budget: int
    rounds: int
    sizes: tuple[int, ...]  # attempts of one model in one round


class View(NamedTuple):
    """All that a policy sees, with one row for each task."""

    passed: np.ndarray
    level: np.ndarray  # 0 at stage 1, 1 for R, 2 for F
    failures: np.ndarray  # of each model at this stage
    pending: np.ndarray  # attempts of each model planned for the next round
    money: np.ndarray
    rounds: np.ndarray
    sharing: np.ndarray  # true if the choice is now a share level
    price: np.ndarray
    reading: np.ndarray
    history: np.ndarray  # [task, model, notes, 4] counts from earlier tasks: passes,
    # fails, stages tried, stages passed
    tasks: np.ndarray  # number of earlier tasks with this team


def next_sizes(rules: Rules) -> np.ndarray:
    """Next allowed size after each size. 0 means that there is none."""
    after = np.zeros(max(rules.sizes) + 1, int)
    after[list(rules.sizes[:-1])] = rules.sizes[1:]
    return after


def costs(view: View) -> np.ndarray:
    return view.price + ((view.level == 2) * view.reading)[:, None]


def allowed(view: View, rules: Rules) -> np.ndarray:
    """Allowed choices: one step for each model, run, R, F."""
    more = next_sizes(rules)[view.pending]
    cost = costs(view)
    left = view.money - (view.pending * cost).sum(axis=1)
    step = (more > 0) & ((more - view.pending) * cost <= left[:, None])
    # At least one model must still be affordable with F.
    notes = view.price.min(axis=1) + view.reading <= view.money
    return np.column_stack(
        [
            step & ~view.sharing[:, None],
            view.pending.any(axis=1) & ~view.sharing,
            view.sharing,
            view.sharing & notes,
        ]
    )


def features(view: View, rules: Rules) -> tuple[np.ndarray, np.ndarray]:
    """Inputs of the network: numbers for each model, and numbers for the full team."""
    cost = costs(view)
    counts = view.history.astype(float)
    passes, fails, tried, solved = np.moveaxis(counts, -1, 0)
    per_model = np.concatenate(
        [
            np.stack(
                [
                    view.price / 4,
                    cost / np.maximum(view.money, 1)[:, None],
                    np.log1p(view.failures),
                    np.log1p(view.pending),
                ],
                axis=-1,
            ),
            np.log1p(passes) / 3,
            np.log1p(fails) / 3,
            np.log1p(tried) / 3,
            (passes + 0.3) / (passes + fails + 1),
            (solved + 0.3) / (tried + 1),
        ],
        axis=-1,
    )
    team = np.column_stack(
        [
            view.passed / rules.stages,
            view.money / rules.budget,
            view.rounds / rules.rounds,
            view.level == 0,
            view.level == 2,
            view.sharing,
            view.reading / 2,
            np.log1p(view.tasks) / 3,
        ]
    )
    return per_model.astype(np.float32), team.astype(np.float32)


class Arena:
    """`count` sequences of `tasks` tasks. `teams(count)` gives new random teams."""

    def __init__(
        self,
        rules: Rules,
        teams: Callable[[int], Team],
        count: int,
        tasks: int,
        rng: np.random.Generator,
    ):
        self.rules, self.teams, self.tasks, self.rng = rules, teams, tasks, rng
        first = teams(count)
        self.models = first.price.shape[1]
        shape = (count, self.models)
        self.alpha, self.beta = np.zeros((2, count, 2, self.models))
        self.rho = np.zeros((count, 2))
        self.chance = np.zeros(shape)
        # Counts of the current stage and of the current task.
        self.tried, self.won = np.zeros((2, *shape), int)
        self.fresh = np.zeros((*shape, 2, 4), int)
        self.view = View(
            *np.zeros((2, count), int),
            *np.zeros((2, *shape), int),
            *np.zeros((2, count), int),
            np.zeros(count, bool),
            np.zeros(shape, int),
            np.zeros(count, int),
            np.zeros((*shape, 2, 4), int),
            np.zeros(count, int),
        )
        everyone = np.arange(count)
        self._enter(everyone, first)
        self._start(everyone)

    def _enter(self, rows, team):
        """Gives new teams to these rows."""
        for notes in (0, 1):
            self.alpha[rows, notes], self.beta[rows, notes] = team.skills(bool(notes))
            self.rho[rows, notes] = team.overlap(notes)
        self.view.price[rows], self.view.reading[rows] = team.price, team.reading
        self.view.history[rows] = 0
        self.view.tasks[rows] = 0

    def _start(self, rows):
        """Starts a new task in these rows."""
        view = self.view
        for part in (view.passed, view.level, view.failures, view.pending):
            part[rows] = 0
        view.money[rows], view.rounds[rows] = self.rules.budget, self.rules.rounds
        view.sharing[rows] = False
        self.fresh[rows] = 0
        self._draw(rows)

    def _draw(self, rows):
        """Hidden pass chances for a new stage, from the law in docs/method.md."""
        notes = (self.view.level[rows] == 2).astype(int)
        u = self.rng.random((len(rows), self.models))
        joined = self.rng.random(len(rows)) < self.rho[rows, notes]
        u = np.where(joined[:, None], u[:, :1], u)
        self.chance[rows] = quantile(self.alpha[rows, notes], self.beta[rows, notes], u)
        self.tried[rows] = self.won[rows] = 0

    def _close(self, rows):
        """Adds the counts of the stage that ends to those of the task."""
        tried, won = self.tried[rows], self.won[rows]
        notes = (self.view.level[rows] == 2).astype(int)
        self.fresh[rows, :, notes] += np.stack(
            [won, tried - won, tried > 0, won > 0], axis=-1
        )
        self.tried[rows] = self.won[rows] = 0

    def step(self, choice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Reward of each row, and what comes next: same task, new task or new team."""
        view, models = self.view, self.models
        reward = np.zeros(len(choice))

        rows = np.flatnonzero(choice < models)
        sizes = view.pending[rows, choice[rows]]
        view.pending[rows, choice[rows]] = next_sizes(self.rules)[sizes]

        rows = np.flatnonzero(choice == models)
        if len(rows):
            round_ = view.pending[rows]
            view.money[rows] -= (round_ * costs(view)[rows]).sum(axis=1)
            view.rounds[rows] -= 1
            found = self.rng.binomial(round_, self.chance[rows])
            self.tried[rows] += round_
            self.won[rows] += found
            view.failures[rows] += round_
            view.pending[rows] = 0
            passed = rows[found.any(axis=1)]
            self._close(passed)
            reward[passed] = 1 / self.rules.stages
            view.passed[passed] += 1
            view.failures[passed] = view.level[passed] = 0
            view.sharing[passed] = True

        rows = np.flatnonzero(choice > models)
        if len(rows):
            view.level[rows] = choice[rows] - models
            view.sharing[rows] = False
            self._draw(rows)

        over = (
            (view.passed == self.rules.stages)
            | (view.rounds == 0)
            | (view.money < costs(view).min(axis=1))
        )
        rows = np.flatnonzero(over)
        after = np.zeros(len(choice), int)
        if len(rows):
            self._close(rows)
            view.history[rows] += self.fresh[rows]
            view.tasks[rows] += 1
            after[rows] = NEW_TASK
            done = rows[view.tasks[rows] == self.tasks]
            if len(done):
                after[done] = NEW_TEAM
                self._enter(done, self.teams(len(done)))
            self._start(rows)
        return reward, after
