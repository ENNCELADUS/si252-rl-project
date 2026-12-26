"""Checks the directors of the SWE simulation that need no learning."""

import math

import pytest
import torch
from test_swe_dag import seeded

from cheap_teams.swe_dag import (
    COMPACT,
    DRAFT,
    INTEGRATE,
    NO_LIMIT,
    World,
    draw,
    play,
    strong_team,
    tables,
    what,
    who,
)
from cheap_teams.swe_directors import DIRECTORS, Adaptive, Fixed, settings


def watch(name, runs, workers, look, **changes):
    """Plays random settings. Calls `look` before each order."""
    project, team = draw(seeded(), runs, workers)
    table = settings(name, runs, "cpu")
    for key, value in changes.items():
        table[key] = torch.full((runs,), float(value))
    world, director = World(project, team, seeded(1)), DIRECTORS[name](table)
    for _ in range(6000):
        if world.done.all():
            return world
        view = world.view()
        order = director(view)
        look(world, view, order, ~world.done)
        world.step(*order)
    raise AssertionError("a project does not end")


@pytest.mark.parametrize("workers", [1, 3, 5, 10, 20])
@pytest.mark.parametrize("name", DIRECTORS)
def test_each_order_is_allowed_and_each_project_ends(name, workers):
    rows = torch.arange(100)

    def look(world, view, order, on):
        item, worker, message, _ = order
        assert view.items[rows, item][on].all()
        needs = on & (tables("cpu").job[item] <= COMPACT)
        assert who(view, item)[rows, worker][needs].all()
        assert what(view, item, worker)[rows, message][needs].all()

    watch(name, 100, workers, look)


def early_drafts(name, **changes):
    """Drafts, and how many of them start before each parent is integrated."""
    total, rows, t = torch.zeros(2), torch.arange(200), tables("cpu")

    def look(world, view, order, on):
        item = order[0]
        draft = on & (t.job[item] == DRAFT)
        waits = view.parents[rows, t.module[item]] & (view.live < 0)
        total[0] += draft.sum()
        total[1] += (draft & waits.any(dim=1)).sum()

    watch(name, 200, 5, look, **changes)
    return total.tolist()


@pytest.mark.parametrize(
    "name, closed, open_", [("fixed", 1, 0), ("adaptive", 0.1, 99)]
)
def test_a_gate_stops_the_drafts_of_children(name, closed, open_):
    drafts, early = early_drafts(name, gate=closed)
    assert drafts > 200 and early == 0
    drafts, early = early_drafts(name, gate=open_)
    assert early > 0.1 * drafts


def test_broadcast_reads_more_posts_for_each_job_in_a_large_team():
    posts = []
    for workers in (5, 20):
        total = torch.zeros(2)

        def look(world, view, order, on, total=total):
            item, worker, message, trust = order
            t = tables("cpu")
            module, slot = t.module[item], t.slot[item]
            on = on & (t.job[item] < COMPACT) & (message > 0)
            count = world._read(torch.arange(len(item)), module, slot, message, trust)[
                1
            ]
            total[0] += on.sum()
            total[1] += count[on].sum()

        watch("broadcast", 200, workers, look)
        posts.append((total[1] / total[0]).item())
    assert posts[1] > 1.3 * posts[0]


def test_an_accepted_module_gets_no_more_tests():
    """With 1 tester and 1 round, each version gets at most 1 verdict per tester."""
    changes = dict(testers=1, clean=1, recheck=0, drafts=1)
    world = watch("fixed", 200, 5, lambda *_: None, **changes)
    assert world.verdicts[..., 1:].sum(dim=(3, 4)).max() == 1


def test_the_strong_model_has_no_money_limit_and_the_same_deadline():
    project, _ = draw(seeded(), 300, 5)
    free, team = strong_team(seeded(1), project, copies=3)
    assert torch.equal(free.minutes, project.minutes)
    assert torch.allclose(free.money, project.money * NO_LIMIT)
    assert torch.equal(team.skill[:, 0], team.skill[:, 2])
    assert (team.family == team.family[:, :1]).all() and (team.steep == 1).all()
    result = play(free, team, Fixed(settings("fixed", 300, "cpu")), seeded(2))
    assert (result.money < free.money).all()
    assert (result.minutes <= project.minutes + 1e-3).all()


def test_the_adaptive_heuristic_is_better_than_broadcast():
    runs = 1000
    project, team = draw(seeded(), runs, 10)
    gap = 0
    for name, sign in (("adaptive", 1), ("broadcast", -1)):
        director = DIRECTORS[name](settings(name, runs, "cpu"))
        gap = gap + sign * play(project, team, director, seeded(1)).objective
    assert gap.mean() > 1.96 * gap.std() / math.sqrt(runs)


def test_the_informed_heuristic_knows_the_workers():
    project, team = draw(seeded(), 50, 5)
    director = Adaptive(settings("adaptive", 50, "cpu"), known=team)
    world = World(project, team, seeded(1))
    director(world.view())
    assert director.belief.find is team.find and director.belief.skill is team.skill
    assert INTEGRATE > COMPACT
