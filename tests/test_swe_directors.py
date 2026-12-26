"""Checks the directors of the SWE simulation that need no learning."""

import math

import pytest
import torch
from test_swe_dag import easy_world, order, seeded, set_team, wait

from cheap_teams.swe_dag import (
    COMPACT,
    DELIVER,
    DRAFT,
    FIX,
    FRESH,
    INTEGRATE,
    JOIN,
    NO_LIMIT,
    SIZE,
    Team,
    World,
    draw,
    play,
    strong_team,
    tables,
    what,
    who,
)
from cheap_teams.swe_directors import DIRECTORS, NEVER, Adaptive, Fixed, reach, settings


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
    "name, closed, open_", [("fixed", 1, 0), ("adaptive", 0, NEVER)]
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


def same_settings(name, runs, **changes):
    """One sensible setting for all runs."""
    values = dict(testers=1, clean=1, majority=0, message=0, read_tests=0, gate=0)
    values |= dict(drafts=1, rounds=1, recheck=0, compact_at=64_000, by_value=0, drop=0)
    values |= dict(writers=20, choose=1, margin=1)
    if name in ("greedy", "adaptive"):
        values = dict(tries=1, bonus=0.5, hold=0, gate=NEVER, path=0, time=0.3, stop=0)
        values |= dict(patience=0, jobs=2, retry=0.2, margin=1)
    values |= changes
    return {key: torch.full((runs,), float(v)) for key, v in values.items()}


@pytest.mark.parametrize("name", DIRECTORS)
def test_a_compact_comes_before_the_end_if_it_makes_a_draft_possible(name):
    world = easy_world(50)
    world.context[:] = 34_000
    # A draft costs 7 of these now, 0.9 after a compact, and the compact 0.1.
    world.money = 1.1 * world.team.price[:, 0]
    director = DIRECTORS[name](same_settings(name, 50))
    jobs = []
    for _ in range(2):
        order = director(world.view())
        jobs.append(tables("cpu").job[order[0]])
        world.step(*order)
        wait(world)
    assert (jobs[0] == COMPACT).all() and (jobs[1] == DRAFT).all()


@pytest.mark.parametrize("name", DIRECTORS)
def test_finished_work_is_integrated_before_the_deadline(name):
    world = easy_world(50, workers=3)
    set_team(world, skill=1.0)
    director = DIRECTORS[name](same_settings(name, 50))
    director(world.view())  # it sees the project from the start
    order(world, DRAFT, 0, 0)
    director(world.view())
    wait(world)
    world.now = world.project.minutes - 0.1
    while not world.done.all():
        world.step(*director(world.view()))
    assert (world.live[:, 0] == 0).all()


def test_a_fix_has_a_price_before_somebody_reports_a_bug():
    """The value of a test needs the price of the fix after it."""
    world = easy_world(50, workers=3)
    set_team(world, skill=1.0)
    order(world, DRAFT, 0, 0)
    wait(world)
    view = world.view()
    paid, first = reach(view)
    fresh = view.context[:, 1:] <= FRESH
    assert fresh.all() and not first[:, 1:, 0, FIX].any()
    price = view.cost[:, 1:, 0] * SIZE[FIX]
    assert torch.allclose(paid[:, 1:, 0, FIX], price)


def test_the_informed_heuristic_avoids_a_silent_worker():
    for quiet in (0, 1):
        project, team = draw(seeded(), 60, 2)
        same = {
            name: getattr(team, name)[:, :1].expand_as(getattr(team, name)).clone()
            for name in team._fields
        }
        silent = torch.full((60, 2), 0.02)
        silent[:, quiet] = 0.6
        team = Team(**(same | dict(silent=silent)))
        director = Adaptive(same_settings("adaptive", 60), known=team)
        item, worker, *_ = director(World(project, team, seeded(1)).view())
        assert (tables("cpu").job[item] == DRAFT).all()
        assert (worker == 1 - quiet).all()


def test_a_module_is_tested_again_after_each_change_of_a_parent():
    world = easy_world(40, workers=3)
    set_team(world, skill=1.0, find=0.9, false=0.0)
    changes = dict(recheck=1, testers=1)
    director = Fixed(same_settings("fixed", 40, **changes))
    rows, tests = torch.arange(40), torch.zeros(40)
    child = world.project.parents[:, :, 0].long().argmax(dim=1)
    linked = world.project.parents[rows, child, 0]
    world.state[:, :, 0] = torch.where(world.project.real, 0, -1)
    world.author[:, :, 0] = 0
    world.version[:, :, 0] = 1
    for m in range(16):
        world.live[:, m], world.live_state[:, m] = 0, 0
    world.same[:] = world.project.real
    world.verdicts[:, :, 0, 1, 1] = 1  # all are accepted
    director(world.view())
    for _ in range(2):
        # A new version of module 0 arrives, and it is integrated.
        world.same[:, 0], world.locked[:, 0] = False, False
        director(world.view())
        order(world, INTEGRATE, 0, 0)
        for _ in range(60):
            view = world.view()
            item, *rest = director(view)
            job = tables("cpu").job[item]
            hit = (job == JOIN) & (tables("cpu").module[item] == child)
            tests += hit
            # Projects with nothing to do wait for the others.
            busy = job < DELIVER
            world.done = ~busy
            world.step(item, *rest)
            world.done[:] = False
            if not busy.any():
                break
    assert (tests[linked] >= 2).float().mean() > 0.9


def test_the_informed_heuristic_knows_the_workers():
    project, team = draw(seeded(), 50, 5)
    director = Adaptive(settings("adaptive", 50, "cpu"), known=team)
    world = World(project, team, seeded(1))
    director(world.view())
    assert director.belief.find is team.find and director.belief.skill is team.skill
    assert INTEGRATE > COMPACT
