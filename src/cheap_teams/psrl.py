"""Posterior sampling (PSRL) for a team with unknown skills, overlap and notes.

For each new task: draw one team from the posterior, plan for it, act, and update.
"""

from collections.abc import Callable

import numpy as np
from scipy.special import betaln, expit, log_expit, logsumexp

from cheap_teams.one_stage import quantile
from cheap_teams.random_teams import Team, cube_size, team_at
from cheap_teams.stages import Problem, simulate, stage_counts

# Nodes for the integral over U, as in one_stage.py. They get wider toward the ends, so
# few nodes are enough also for data that are very unlikely for a team.
_STEP = 0.08
_X = np.arange(-3.52, 3.52 + _STEP / 2, _STEP)
_T = 2 * np.sinh(_X)
_LOG_WEIGHTS = np.log(2 * _STEP * np.cosh(_X)) + log_expit(_T) + log_expit(-_T)
_TINY = np.finfo(float).tiny


def log_likelihood(team: Team, notes: np.ndarray, passes, fails) -> np.ndarray:
    """Log chance of the recorded stages for each of many teams.

    `notes[s]` is true if stage `s` was at level F. `passes[s, i]` and `fails[s, i]`
    count the attempts of model `i`.
    """
    total = np.zeros(len(team.rho))
    for level in (False, True):
        rows = notes == level
        if not rows.any():
            continue
        won, lost = passes[rows].astype(float), fails[rows].astype(float)
        a, b = (x[:, None, :] for x in team.skills(level))
        alone = (betaln(a + won, b + lost) - betaln(a, b)).sum(axis=-1)
        a, b = (np.moveaxis(x, 1, 2) for x in (a, b))
        p = quantile(a, b, expit(_T))
        log_pass = np.log(np.maximum(p, _TINY))
        log_fail = np.log1p(-np.minimum(p, 1 - 1e-16))
        shared = logsumexp(won @ log_pass + lost @ log_fail + _LOG_WEIGHTS, axis=-1)
        rho = team.overlap(level)[:, None]
        total += np.logaddexp(np.log(rho) + shared, np.log1p(-rho) + alone).sum(axis=1)
    return total


class Posterior:
    """Metropolis–Hastings chains over the unit cube of random_teams.py."""

    def __init__(self, price, reading, rng: np.random.Generator, chains: int = 16):
        self.rng = rng
        self.price = np.tile(price, (chains, 1))
        self.reading = np.tile(reading, chains)
        self.models = self.price.shape[1]
        self.points = rng.random((chains, cube_size(self.models)))
        self.notes = np.zeros(0, bool)
        self.passes = self.fails = np.zeros((0, self.models), int)
        self.accepted = []  # share of accepted moves in each update

    def _score(self, points):
        team = team_at(points, self.price, self.reading)
        return log_likelihood(team, self.notes, self.passes, self.fails)

    def add(self, record: list) -> None:
        """Adds the rounds of one task, as `simulate` records them."""
        for level, tried, won in stage_counts(record):
            self.notes = np.append(self.notes, level == 2)
            self.passes = np.vstack([self.passes, won])
            self.fails = np.vstack([self.fails, tried - won])

    def update(self, steps: int) -> None:
        """Moves every chain. A move changes a random part of the coordinates."""
        rng, shape = self.rng, self.points.shape
        score, moved = self._score(self.points), 0.0
        for _ in range(steps):
            # Small moves fit a sharp posterior, and large ones fit a flat one.
            size = 10 ** rng.uniform(-2, 0, (shape[0], 1))
            change = rng.random(shape) < rng.choice([0.15, 0.5, 1], (shape[0], 1))
            step = self.points + size * change * rng.normal(size=shape)
            step = 1 - np.abs(1 - np.mod(step, 2))  # reflected at 0 and 1
            new = self._score(step)
            accept = np.log(rng.random(shape[0])) < new - score
            self.points[accept], score[accept] = step[accept], new[accept]
            moved += accept.mean() / steps
        self.accepted.append(moved)

    def draw(self) -> Team:
        i = self.rng.integers(len(self.points))
        return team_at(self.points[i], self.price[i], self.reading[i])


def psrl(
    problem: Problem,
    reading: int,
    planner: Callable,
    tasks: int,
    rng: np.random.Generator,
    steps: int = 40,
):
    """Yields the policy for each task on the true `problem`, then learns from it."""
    posterior = Posterior(problem.levels[0].costs, reading, rng)
    for task in range(tasks):
        if task:
            posterior.update(steps)
        guess = problem.with_levels(posterior.draw().levels())
        policy = planner(guess)
        yield policy
        record = []
        simulate(problem, policy, rng, record)
        posterior.add(record)
