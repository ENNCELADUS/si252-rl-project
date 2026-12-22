"""Random teams from the ranges of the public data. Also the prior of the learners.

A team is a point in a unit cube, plus the prices that everybody knows. A uniform point
in the cube is a draw from the prior.
"""

from typing import NamedTuple

import numpy as np

from cheap_teams.one_stage import Model
from cheap_teams.stages import Level

TOP = 0.98  # highest mean pass chance with notes


class Team(NamedTuple):
    """One team, or many teams with one more axis in front of each array."""

    alpha: np.ndarray  # one value for each model
    beta: np.ndarray
    rho: np.ndarray
    gain: np.ndarray  # mean pass chance at level F, divided by that at level R
    unstuck: np.ndarray  # true if F raises alpha, false if it lowers beta
    joins: np.ndarray  # part of the missing overlap that F adds
    price: np.ndarray  # whole units of money for one attempt of each model
    reading: np.ndarray  # extra units for one attempt at level F

    def skills(self, notes: bool) -> tuple[np.ndarray, np.ndarray]:
        if not notes:
            return self.alpha, self.beta
        gain, unstuck = np.expand_dims(self.gain, -1), np.expand_dims(self.unstuck, -1)
        return with_notes(self.alpha, self.beta, gain, unstuck)

    def overlap(self, notes: bool) -> np.ndarray:
        return self.rho + notes * self.joins * (1 - self.rho)

    def levels(self) -> tuple[Level, Level, Level]:
        """Levels of stage 1, of R and of F, for one team."""

        def level(notes):
            costs = self.price + notes * self.reading
            rows = zip(*self.skills(notes), costs, strict=True)
            models = tuple(Model(float(a), float(b), int(c)) for a, b, c in rows)
            return Level(models, float(self.overlap(notes)))

        result = level(False)
        return result, result, level(True)


def with_notes(alpha, beta, gain, unstuck):
    """Skills at level F, with a mean pass chance that is `gain` times higher."""
    mean = np.minimum(alpha / (alpha + beta) * gain, TOP)
    return (
        np.where(unstuck, beta * mean / (1 - mean), alpha),
        np.where(unstuck, beta, alpha * (1 / mean - 1)),
    )


def cube_size(models: int) -> int:
    return 2 * models + 5


def team_at(point: np.ndarray, price: np.ndarray, reading: np.ndarray) -> Team:
    """Team at a point of the unit cube. All arrays can have more axes in front."""
    models = price.shape[-1]
    if point.shape[-1] != cube_size(models):
        raise ValueError(f"{models} models need {cube_size(models)} numbers")

    def between(low, high, z):
        return low * (high / low) ** z

    # The models of one task have similar values of alpha, as in the public data.
    task, rho, gain, unstuck, joins = np.moveaxis(point[..., :5], -1, 0)
    return Team(
        alpha=between(0.03, 1.6, task[..., None])
        * between(0.8, 1.25, point[..., 5 : 5 + models]),
        beta=between(0.15, 5, point[..., 5 + models :]),
        rho=0.65 + 0.3 * rho,
        gain=1 + 0.5 * gain,
        unstuck=unstuck < 0.5,
        joins=0.5 * joins,
        price=price,
        reading=reading,
    )


def draw_teams(rng: np.random.Generator, models: int, shape: tuple = ()) -> Team:
    return team_at(
        rng.random((*shape, cube_size(models))),
        rng.integers(2, 5, (*shape, models)),
        rng.integers(0, 3, shape),
    )
