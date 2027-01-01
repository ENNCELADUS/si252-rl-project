"""The SWE simulator with values from the pilot on real projects (docs/swe/real.md).

`fit` changes the tables of the process in place, for the simulator and for the belief.
So call it before the first world, and never mix both versions in one process.
"""

import torch

from cheap_teams import swe_belief
from cheap_teams.swe_dag import (
    _POOL,
    DRAFT,
    EMPTY,
    FIX,
    GAPS,
    HIDDEN,
    INTERFACE,
    NONE,
    RANGES,
    RIGHT,
    SIMPLE,
    TIERS,
    World,
    _log_between,
    draw,
)

TEAM, PRICE = 3, 0.12  # equal workers, and their list price for a draft
# Only the 5 pilot tasks gave these values. The ranges are wider than the
# measurements, so that the policy does not learn one exact world.
VALUES = {
    "strong": [(0.96, 0.998), (0.92, 0.995), (0.84, 0.985)],  # now the workers
    "limit": (6.0, 9.0),
    "hour": (3.0, 8.0),
    "silent": (0.0, 0.1),
    "ripple": (0.0, 0.3),
}
# In the pilot, unit tests and repairs led to complete solutions. So bugs that a unit
# test cannot see (INTERFACE and HIDDEN) keep only this part of their share.
UNSEEN = 0.25
PAID = (0.3, 3.0)  # real price of the jobs of a project / list price, log scale
SMALL = {"minutes": (1.0, 5.0), "false": (0.01, 0.10), "find": (0.5, 0.95)}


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
    """A real task is solved only if everything is right, so only this pays. And its
    jobs do not cost the list price: like in a real run, a job reserves the list price,
    and the director sees the real price when the job ends."""

    guard = 175  # minutes: the real limit without the plan

    def __init__(self, project, team, rng):
        super().__init__(project, team, rng)
        self.paid = _log_between(rng, PAID, self.runs)
        self.reserved = torch.zeros_like(team.price)

    def _reserve(self, r, worker, before):
        self.reserved[r, worker] = before - self.money[r]
        return before < self.reserved[r, worker] * self.paid[r]

    def _begin(self, r, job, module, slot, worker, *post):
        before = self.money[r]
        super()._begin(r, job, module, slot, worker, *post)
        poor = self._reserve(r, worker, before)
        # The money ends before the job: no version and no verdict.
        nothing = torch.where((job == DRAFT) | (job == FIX), EMPTY, NONE)
        at = r, worker
        self.outcome[at] = torch.where(poor, nothing, self.outcome[at])

    def _compact(self, r, worker):
        before = self.money[r]
        super()._compact(r, worker)
        self._reserve(r, worker, before)

    def _advance(self, r):
        busy = self.job >= 0
        super()._advance(r)
        ended = self.reserved * (busy & (self.job < 0))
        self.money -= ended.sum(dim=1) * (self.paid - 1)
        self.money.clamp_(min=0)

    def result(self):
        result, real = super().result(), self.project.real
        score = ((self.live_state == RIGHT) | ~real).all(dim=1).float()
        return result._replace(
            score=score, objective=result.objective + score - result.score
        )


def teams(rng, runs: int) -> World:
    """New projects with modules of equal value, and a team of equal workers."""
    project, team = draw(rng, runs, TEAM)
    real = project.real
    kinds = project.kinds.clone()  # the first kind is SIMPLE
    kinds[:, [INTERFACE - SIMPLE, HIDDEN - SIMPLE]] *= UNSEEN
    project = project._replace(
        value=real / real.sum(dim=1, keepdim=True),
        kinds=kinds / kinds.sum(dim=1, keepdim=True),
    )
    team = team._replace(family=0 * team.family, rating=0 * team.rating)
    team = team._replace(price=torch.full_like(team.price, PRICE))
    return Whole(project, team, rng)
