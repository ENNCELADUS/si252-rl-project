"""Other versions of the world of the SWE simulation, for the experiments.

A team is named by a text: "10" is 10 cheap workers, "strong 3" is three strong models,
and "10/no ripple" is 10 workers in the scene "no ripple".
"""

import torch

from cheap_teams.swe_dag import (
    FRESH,
    M,
    Project,
    Team,
    World,
    draw,
    strong_team,
)


class OneDraft(World):
    """A module gets a second draft never."""

    def items(self, cost=None, rich=False):
        items = super().items(cost, rich)
        begun = ((self.state >= 0) | self.writing).any(dim=2)
        items[:, :M] &= ~begun
        return items


class NoMessages(World):
    """Nobody can read a post. The verdicts stay visible."""

    def view(self):
        view = super().view()
        return view._replace(post_time=torch.full_like(view.post_time, -1.0))


class FreeMemory(World):
    """Each worker knows all modules, and its context never gets long."""

    def __init__(self, *args):
        super().__init__(*args)
        self.known[:] = True

    def step(self, *order):
        super().step(*order)
        self.context[:], self.known[:] = FRESH, True


class Failures(World):
    """After 30 minutes, 3 of 10 workers give no results any more, and 3 of
    10 need 4 times the minutes. No director knows that this can happen."""

    def __init__(self, project, team, rng):
        super().__init__(project, team, rng)
        self.healthy, self.fate = team, self._random(self.runs, self.workers)

    def step(self, *order):
        late = (self.now > 30)[:, None]
        silent, speed = self.healthy.silent, self.healthy.speed
        self.team = self.healthy._replace(
            silent=torch.where(late & (self.fate < 0.3), 1.0, silent),
            speed=torch.where(late & (self.fate > 0.7), 4 * speed, speed),
        )
        super().step(*order)


# What changes in the hidden values of the project, or in the rules.
CHANGES = {
    # Nothing. The control for the policies that train more in another world.
    "usual": lambda p: {},
    "posts lose more": lambda p: dict(loss=p.loss + 0.5 * (1 - p.loss)),
    "overload x3": lambda p: dict(overload=3 * p.overload),
    "copying x3": lambda p: dict(copy=(3 * p.copy).clamp(max=0.9)),
    "channel /10": lambda p: dict(rate=p.rate / 10),
    "no ripple": lambda p: dict(ripple=0 * p.ripple),
}
RULES = {
    "one draft": OneDraft,
    "no messages": NoMessages,
    "free memory": FreeMemory,
    "failures": Failures,
}
LIMITS = ("posts lose more", "overload x3", "copying x3", "channel /10")
MECHANISMS = ("usual", "no ripple", "one draft", "no messages", "free memory")


def scene(name: str) -> tuple[type[World], object]:
    """The rules of a team, and the change of its projects."""
    _, _, kind = name.partition("/")
    if kind and not (kind in CHANGES or kind in RULES):
        raise ValueError(f"no scene {kind!r}")
    change = CHANGES.get(kind, lambda _: {})
    return RULES.get(kind, World), lambda p: p._replace(**change(p))


def projects(
    rng: torch.Generator, count: int, name: str, limit=None, hour=None
) -> tuple[Project, Team]:
    """Projects and their teams. `limit` in dollars and `hour` in points are the same
    for all projects, or drawn for each one if they are None."""
    team, _, _ = name.partition("/")
    _, change = scene(name)
    copies = team.removeprefix("strong ")
    if copies == team:
        project, workers = draw(rng, count, int(team))
    else:
        project, _ = draw(rng, count, 1)
        project, workers = strong_team(rng, project, int(copies))
    if limit is not None:
        project = project._replace(money=torch.full_like(project.money, limit))
    if hour is not None:
        project = project._replace(hour=torch.full_like(project.hour, hour))
    return change(project), workers
