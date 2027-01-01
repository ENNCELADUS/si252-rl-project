"""The SWE simulator with values from the pilot on real projects (docs/swe/real.md).

`fit` changes the tables of the process in place, for the simulator and for the belief.
So call it before the first world, and never mix both versions in one process.
"""

from cheap_teams import swe_belief
from cheap_teams.swe_dag import (
    _POOL,
    GAPS,
    RANGES,
    RIGHT,
    TIERS,
    World,
    _log_between,
    draw,
)

TEAM = 3  # equal workers
SHARE = 0.5  # of the score for the share of right modules. The rest needs all of them.
# Only the 5 pilot tasks gave these values. The ranges are wider than the
# measurements, so that the policy does not learn one exact world.
VALUES = {
    "strong": [(0.97, 0.999), (0.95, 0.997), (0.90, 0.99)],  # now the workers
    "limit": (6.0, 9.0),
    "hour": (3.0, 8.0),
    "silent": (0.0, 0.1),
    "ripple": (0.0, 0.3),
}
PAID = (0.4, 3.0)  # real price of the jobs of a project / list price, log scale
SMALL = {"minutes": (1.0, 5.0), "false": (0.01, 0.10), "find": (0.1, 0.5)}


def fit() -> None:
    RANGES.update(VALUES)
    for name, pair in SMALL.items():
        TIERS[name][0] = pair
    GAPS[:] = [(1.0, 1.0)] * 3
    _POOL[:TEAM] = [0] * TEAM  # all are the best small model
    middle, first = swe_belief.middles()
    swe_belief.MIDDLE.update(middle)
    swe_belief.FIRST.update(first)


class Whole(World):
    """A real task is solved only if everything is right, so this pays extra. And its
    jobs do not cost the list price. A director sees this only in the money left."""

    def __init__(self, project, team, rng):
        super().__init__(project, team, rng)
        self.paid = _log_between(rng, PAID, self.runs)

    def _begin(self, r, *order):
        before = self.money[r]
        super()._begin(r, *order)
        price = (before - self.money[r]) * self.paid[r]
        self.money[r] = (before - price).clamp(min=0)

    def result(self):
        result, real = super().result(), self.project.real
        right = ((self.live_state == RIGHT) | ~real).all(dim=1)
        score = SHARE * result.score + (1 - SHARE) * right
        return result._replace(
            score=score, objective=result.objective + score - result.score
        )


def teams(rng, runs: int) -> World:
    """New projects with modules of equal value, and a team of equal workers."""
    project, team = draw(rng, runs, TEAM)
    real = project.real
    project = project._replace(value=real / real.sum(dim=1, keepdim=True))
    team = team._replace(family=0 * team.family, rating=0 * team.rating)
    return Whole(project, team, rng)
