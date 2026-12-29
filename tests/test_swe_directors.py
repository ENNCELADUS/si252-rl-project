"""Checks the directors of the SWE simulation that need no learning."""

import math

import pytest
import torch
from test_swe_dag import cheap, easy_world, order, seeded, set_team, wait

from cheap_teams.swe_dag import (
    BUG,
    CLEAN,
    COMPACT,
    DELIVER,
    DRAFT,
    FIX,
    FRESH,
    INTEGRATE,
    ITEM,
    JOIN,
    PREPARE,
    SIMPLE,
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
from cheap_teams.swe_directors import (
    DIRECTORS,
    ENDS,
    GRID,
    NEVER,
    Adaptive,
    Fixed,
    at_edge,
    past_edge,
    reach,
    settings,
)


def watch(name, runs, workers, look, **changes):
    """Plays random settings. Calls `look` before each order."""
    project, team = draw(seeded(), runs, workers)
    project = cheap(project)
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


def test_the_strong_model_has_the_same_limits():
    project, _ = draw(seeded(), 300, 5)
    same, team = strong_team(seeded(1), project, copies=3)
    assert all(torch.equal(a, b) for a, b in zip(same, project, strict=True))
    assert torch.equal(team.skill[:, 0], team.skill[:, 2])
    assert (team.family == team.family[:, :1]).all()
    result = play(same, team, Fixed(settings("fixed", 300, "cpu")), seeded(2))
    assert (result.money <= project.money + 1e-4).all()


def test_the_adaptive_heuristic_is_better_than_broadcast():
    runs = 1000
    project, team = draw(seeded(), runs, 10)
    project = cheap(project)
    gap = 0
    for name, sign in (("adaptive", 1), ("broadcast", -1)):
        director = DIRECTORS[name](settings(name, runs, "cpu"))
        gap = gap + sign * play(project, team, director, seeded(1)).objective
    assert gap.mean() > 1.96 * gap.std() / math.sqrt(runs)


def same_settings(name, runs, **changes):
    """One sensible setting for all runs."""
    values = dict(testers=1, clean=1, majority=0, message=0, read_tests=0, gate=0)
    values |= dict(drafts=1, rounds=1, recheck=0, compact_at=64_000, by_value=0, drop=0)
    values |= dict(writers=20, choose=1, mocks=0)
    if name in ("greedy", "adaptive"):
        values = dict(
            tries=1, bonus=0.5, hold=0, gate=NEVER, path=0, scarce=0.3, stop=0
        )
        values |= dict(patience=0, jobs=2, retry=0.2, parallel=5)
    values |= dict(hours=24, spend=1, finish=1)
    values |= changes
    return {key: torch.full((runs,), float(v)) for key, v in values.items()}


@pytest.mark.parametrize("name", DIRECTORS)
def test_a_compact_comes_before_the_end_if_it_makes_a_draft_possible(name):
    world = easy_world(50)
    world.context[:] = 34_000
    # A draft costs 2.4 of these now, 0.9 after a compact, and the compact 0.21.
    world.money = 1.15 * world.team.price[:, 0]
    director = DIRECTORS[name](same_settings(name, 50))
    jobs = []
    for _ in range(2):
        order = director(world.view())
        jobs.append(tables("cpu").job[order[0]])
        world.step(*order)
        wait(world)
    assert (jobs[0] == COMPACT).all() and (jobs[1] == DRAFT).all()


@pytest.mark.parametrize("name", DIRECTORS)
@pytest.mark.parametrize("end", [dict(hours=0.5, spend=1), dict(hours=24, spend=0.5)])
def test_the_planned_end_stops_new_jobs(name, end):
    counts = torch.zeros(2)

    def look(world, view, order, on):
        late = view.now >= 60 * end["hours"]
        late |= view.full_money - view.money >= end["spend"] * view.full_money
        job = on & (tables("cpu").job[order[0]] <= COMPACT)
        counts[0] += (job & ~late).sum()
        counts[1] += (job & late).sum()

    watch(name, 100, 5, look, **end)  # it fails if a project does not end
    assert counts[0] > 100 and counts[1] == 0


@pytest.mark.parametrize("finish", [0, 1])
@pytest.mark.parametrize("name", DIRECTORS)
def test_the_planned_end_keeps_the_best_program(name, finish):
    world = easy_world(50, workers=3)
    set_team(world, skill=1.0)
    director = DIRECTORS[name](same_settings(name, 50, hours=0, finish=finish))
    # Module 0 has no parents. Its program exists, and another job runs.
    director(world.view())  # it sees each order
    order(world, DRAFT, 0, 0)
    director(world.view())
    wait(world)
    director(world.view())
    order(world, DRAFT, 1, 0, worker=1)
    begin = world.now.clone()
    jobs = []
    while not world.done.all():
        given = director(world.view())
        jobs.append(tables("cpu").job[given[0]])
        world.step(*given)
    assert (world.live[:, 0] == 0).all() and not (torch.stack(jobs) <= COMPACT).any()
    # The other job is lost, or it ends and counts too.
    assert ((world.now > begin) == bool(finish)).all()
    assert (world.live[:, 1] == finish - 1).all()


@pytest.mark.parametrize("testers", [1, 2])
def test_the_fixed_workflow_ends_with_the_better_candidate(testers):
    world = easy_world(50, workers=3)
    world.state[:, 0, :2] = SIMPLE
    world.version[:, 0, :2] = 1
    world.live[:, 0], world.same[:, 0], world.live_state[:, 0] = 0, True, SIMPLE
    world.verdicts[:, 0, 0, 1, BUG] = world.verdicts[:, 0, 1, 2, CLEAN] = 1
    how = dict(testers=testers, drafts=2, rounds=0, hours=0)
    director = Fixed(same_settings("fixed", 50, **how))
    for _ in range(2):
        world.step(*director(world.view()))
    assert (world.live[:, 0] == 1).all() and world.done.all()


def test_one_report_of_two_is_no_majority():
    world = easy_world(50, workers=5)
    world.state[:, 0, 0], world.author[:, 0, 0], world.version[:, 0, 0] = SIMPLE, 0, 1
    world.verdicts[:, 0, 0, 1, BUG] = world.verdicts[:, 0, 0, 2, CLEAN] = 1
    for majority, job in ((1, INTEGRATE), (0, FIX)):
        how = dict(testers=2, majority=majority, drop=0)
        item, *_ = Fixed(same_settings("fixed", 50, **how))(world.view())
        t = tables("cpu")
        assert (t.job[item][t.module[item] == 0] == job).all()


@pytest.mark.parametrize("name", ["greedy", "adaptive"])
def test_money_without_a_price_still_starts_jobs(name):
    """A job that nobody can do has an infinite price, and 0 times it is no number."""
    project, team = draw(seeded(), 50, 5)
    team.price[:, 3:] = torch.inf  # empty places, as in the training
    world = World(project, team, seeded(1))
    order, *_ = DIRECTORS[name](same_settings(name, 50, scarce=0))(world.view())
    assert (tables("cpu").job[order] == DRAFT).all()


def test_a_second_draft_goes_to_another_family():
    world = easy_world(50, workers=2)
    team = type(world.team)(*(values[:, :1].expand_as(values) for values in world.team))
    world.team = team._replace(family=torch.tensor([[0, 1]]).expand(50, 2))
    world.state[:, 0, 0], world.author[:, 0, 0] = SIMPLE, 0
    view = world.view()
    only = torch.zeros_like(view.open)
    only[:, ITEM[DRAFT, 0, 0]] = True
    director = Adaptive(same_settings("adaptive", 50, retry=1, bonus=0))
    item, worker, *_ = director(view._replace(open=view.open & only))
    assert (item == ITEM[DRAFT, 0, 0]).all() and (worker == 1).all()


@pytest.mark.parametrize("mocks", [0, 1, 2])
def test_the_fixed_workflow_prepares_mocks_once(mocks):
    world = easy_world(60, workers=5)
    world.team = world.team._replace(silent=torch.full((60, 5), 0.3))  # some fail
    director = Fixed(same_settings("fixed", 60, mocks=mocks, drop=0.2))
    count, rows = torch.zeros(60, 16), torch.arange(60)
    while not world.done.all():
        given = director(world.view())
        prepares = ~world.done & (tables("cpu").job[given[0]] == PREPARE)
        count[rows, tables("cpu").module[given[0]]] += prepares
        world.step(*given)
    expected = director.chosen & (mocks > 0)
    if mocks == 1:
        expected &= world.project.parents.any(dim=2)
    assert torch.equal(count, expected.float())
    assert world.failed_jobs[..., PREPARE].any() == (mocks > 0)


def test_the_price_of_time_is_shared_by_the_set_number_of_workers():
    """If time is expensive, only a director that shares its price starts a job."""
    project, team = draw(seeded(), 200, 10)
    project = project._replace(hour=torch.full((200,), 20.0))
    started = []
    for parallel in (1, 10):
        director = Adaptive(same_settings("adaptive", 200, parallel=parallel, stop=1))
        item, *_ = director(World(project, team, seeded(1)).view())
        started.append((tables("cpu").job[item] == DRAFT).sum())
    assert started[1] > started[0] + 20


def test_an_edge_that_can_move_is_found():
    middle = {key: values[len(values) // 2] for key, values in GRID["adaptive"].items()}
    assert at_edge("adaptive", middle) == []
    for change, found in (
        (dict(stop=30.0), ["stop"]),
        (dict(stop=0.0), []),  # 0 cannot go lower
        (dict(hours=24.0), []),  # the guard
        (dict(hours=0.25), ["hours"]),
        (dict(parallel=20.0, spend=1.0), []),
        (dict(patience=0.9700000286102295), ["patience"]),  # as a tensor gives it
    ):
        assert at_edge("adaptive", {**middle, **change}) == found
    assert past_edge("adaptive", {**middle, "jobs": 2.0, "hours": 0.25}) == {
        "jobs": 4.0,
        "hours": 0.1,
    }
    # The grids that grew after the first tuning, and their next steps.
    assert past_edge("fixed", {"hours": 0.1}) == {"hours": 0.05}
    assert (
        at_edge("fixed", {"hours": 0.25}) == at_edge("adaptive", {"bonus": 1.0}) == []
    )
    ends = {**middle, "tries": 5.0, "hold": 0.85, "gate": 1.0}
    assert past_edge("adaptive", ends) == {"tries": 8.0, "hold": 0.95, "gate": 0.3}
    assert past_edge("greedy", {"hold": 0.7}) == {"hold": 0.85}
    # `gate` is a switch here, and a module has places for 3 drafts.
    ends = {"clean": 2.0, "drafts": 3.0, "drop": 0.6, "gate": 1.0}
    assert past_edge("fixed", ends) == {"clean": 3, "drop": 0.8}
    # All other settings are switches, names, or can use all workers.
    named = {"message", "writers", "choose", "mocks"}
    for grid in GRID.values():
        assert {k for k, v in grid.items() if len(v) > 1 and v != (0, 1)} - named <= {
            *ENDS
        }
    for name, grid in GRID.items():  # each edge has a next value, outside the grid
        for side in (0, -1):
            setting = {key: values[side] for key, values in grid.items()}
            steps = past_edge(name, setting)
            assert list(steps) == at_edge(name, setting)
            for key, step in steps.items():
                assert step < min(grid[key]) if side == 0 else step > max(grid[key])
                assert ENDS[key][0] <= step <= ENDS[key][1]
    assert at_edge("greedy", {"patience": 0.0, "path": 0.0}) == []  # no choice
    assert at_edge("broadcast", {"testers": 99.0}) == []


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
