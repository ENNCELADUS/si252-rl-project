"""Checks the world of the SWE simulation (docs/swe/design.md)."""

import math

import pytest
import torch

from cheap_teams.lead import more_odds
from cheap_teams.swe_dag import (
    BIT,
    BUG,
    CLEAN,
    COMPACT,
    DELIVER,
    DRAFT,
    EMPTY,
    FIX,
    FRESH,
    FULL,
    GAPS,
    INTEGRATE,
    INTERFACE,
    ITEM,
    JOIN,
    LATE,
    LOGIC,
    MESSAGE,
    PREPARE,
    RIGHT,
    SIMPLE,
    SUMMARY,
    UNIT,
    WAIT,
    K,
    M,
    World,
    chosen_posts,
    compact_price,
    draw,
    keep,
    play,
    points,
    tables,
    what,
    who,
)
from cheap_teams.swe_rules import depth_chance
from cheap_teams.swe_scenes import projects

NO_POST = MESSAGE[None, None]


def seeded(seed=0):
    return torch.Generator().manual_seed(seed)


def cheap(project):
    """$3 for each project, so that a test does not play thousands of jobs."""
    return project._replace(money=torch.full_like(project.money, 3))


def pick(rng, allowed, weight=1.0):
    return torch.multinomial(allowed * weight, 1, generator=rng)[:, 0]


def random_policy(rng, stop=0.002, pause=1.0):
    """Any allowed order. It delivers seldom, so the limits matter."""

    def choose(view):
        weight = torch.ones(view.items.shape[1])
        weight[ITEM[DELIVER, 0, 0]], weight[ITEM[WAIT, 0, 0]] = stop, pause
        item = pick(rng, view.items, weight)
        worker = pick(rng, who(view, item) + 1e-9)
        message = pick(rng, what(view, item, worker) + 1e-9)
        return item, worker, message, torch.rand(view.job.shape, generator=rng)

    return choose


def order(world, *item, worker=0, message=NO_POST, trust=None):
    """The same order in all runs. It must be allowed."""
    view, runs = world.view(), world.runs
    item = torch.full((runs,), ITEM[item])
    worker, message = torch.full((runs,), worker), torch.full((runs,), message)
    assert view.items[torch.arange(runs), item].all()
    if item[0] < ITEM[INTEGRATE, 0, 0]:
        assert who(view, item)[torch.arange(runs), worker].all()
        assert what(view, item, worker)[torch.arange(runs), message].all()
    world.step(item, worker, message, trust)


def wait(world):
    order(world, WAIT, 0, 0)


def easy_world(runs, workers=1, seed=0, project=(), **team_changes):
    """Large limits, and nothing disturbs a job if `project` does not say so."""
    values, team = draw(seeded(seed), runs, workers)
    zero, one = torch.zeros(runs), torch.ones(runs)
    calm = dict(money=zero + 1e3)
    calm |= dict(decay=zero, family=zero, copy=zero, overload=zero)
    calm |= dict(merge=one, read=one, mock=one)
    values = values._replace(**(calm | dict(project)))
    team = team._replace(silent=team.silent * 0, **team_changes)
    return World(values, team, seeded(seed + 1))


def set_team(world, skill=None, find=None, false=None):
    """The same known values for all workers."""
    team = world.team
    if skill is not None:
        team = team._replace(skill=torch.full_like(team.skill, skill))
    if find is not None:
        table = torch.full_like(team.find, find)
        table[..., RIGHT] = table[..., -1] = false
        team = team._replace(find=table)
    world.team = team


def close(values, expected, by=4.0):
    """The mean is within some standard errors."""
    values = values.float()
    error = by * values.std() / math.sqrt(values.numel()) + 1e-6
    return abs(values.mean() - expected) < error


# Task 2: projects and teams.


def test_projects_have_the_shape_of_the_design():
    project, team = draw(seeded(), 3000, 20)
    real, parents = project.real, project.parents
    assert real.sum(1).min() == 10 and real.sum(1).max() == 16
    assert not (parents & ~(real[:, :, None] & real[:, None])).any()
    assert not parents.triu().any()  # a parent always comes before its child
    assert parents.sum(2).max() <= 3
    before = project.layer[:, None] == project.layer[:, :, None] - 1
    assert (parents & before).any(2)[real & (project.layer > 0)].all()
    layers = project.layer.amax(1) + 1
    assert layers.min() == 3 and layers.max() == 6
    assert (parents.sum(1).amax(1) >= 4).float().mean() > 0.95
    assert torch.allclose(project.value.sum(1), torch.ones(3000))
    closure = parents
    for _ in range(M):
        closure = closure | ((closure.float() @ parents.float()) > 0)
    assert (closure == project.ancestors).all()
    known = (project.guess == project.hard)[real].float().mean()
    assert known == pytest.approx(0.7, abs=0.02)
    assert (team.find >= team.find[..., [RIGHT]]).all()


def test_a_small_team_is_the_start_of_a_large_one():
    (small_project, small), (project, large) = (draw(seeded(), 500, n) for n in (5, 20))
    for a, b in zip(small, large, strict=True):
        assert torch.equal(a, b[:, :5])
    for a, b in zip(small_project, project, strict=True):
        assert torch.equal(a, b)


def test_teams_have_the_tiers_of_the_design():
    counts = {1: (1, 0, 0), 3: (2, 1, 0), 5: (2, 2, 1), 10: (3, 4, 3), 20: (5, 7, 8)}
    for size, expected in counts.items():
        tier = draw(seeded(), 4, size)[1].tier
        for row in tier:
            assert tuple((row == t).sum().item() for t in range(3)) == expected


def test_prices_are_in_dollars():
    project, team = draw(seeded(), 4000, 20)
    assert 2.5 <= project.strong_price.min() and project.strong_price.max() <= 3.5
    for tier, (low, high) in enumerate([(0.08, 0.2), (0.05, 0.075), (0.018, 0.027)]):
        price = team.price[team.tier == tier]
        assert low * 0.999 <= price.min() < low * 1.02
        assert high * 0.98 < price.max() <= high * 1.001


def test_the_gap_to_fable_grows_with_the_difficulty():
    project, team = draw(seeded(), 2000, 20)
    best = team.tier == 0
    odds = project.strong / (1 - project.strong)
    ratio = odds[:, None] / (team.skill / (1 - team.skill))
    for z, (low, high) in enumerate(GAPS):
        gap = ratio[..., z]
        assert low * 0.999 <= gap[best].min() and gap[best].max() <= high * 1.001
        # The other tiers are weaker than the best small model.
        assert gap[~best].log().mean() > gap[best].log().mean() + 0.4


def test_a_specialist_is_good_at_one_or_two_kinds():
    find = draw(seeded(), 2000, 20)[1]
    special = find.find[..., LOGIC : LOGIC + 3]
    strong = (special >= 0.5).sum(dim=2)
    assert set(strong[find.tier > 0].tolist()) == {1, 2}


def test_a_compact_pays_for_its_context():
    def price(tokens):
        return compact_price(torch.tensor(3.0), torch.tensor(tokens)).item()

    assert price(12_000.0) == pytest.approx(0.3)
    assert price(60_000.0) == pytest.approx(1.02)
    world = easy_world(50)
    world.context[:] = 60_000
    before = world.money.clone()
    world.money[:] = 0.33 * world.team.price[:, 0]  # it costs 0.34 of a draft
    assert not world.items()[:, ITEM[COMPACT, 0, 0]].any()
    world.money = before.clone()
    order(world, COMPACT, 0, 0)
    paid = compact_price(world.team.price[:, 0], torch.tensor(60_000.0))
    assert torch.allclose(before - world.money, paid, rtol=1e-2)


# Task 3: the clock, the coupling and the limits.


@pytest.mark.parametrize("workers", [1, 5, 20])
def test_random_orders_never_pass_the_limits(workers):
    project, team = draw(seeded(), 200, workers)
    project = cheap(project)
    world, policy = World(project, team, seeded(1)), random_policy(seeded(2))
    for _ in range(5000):
        if world.done.all():
            break
        view = world.view()
        assert (view.money >= -1e-6).all()
        assert view.items[:, ITEM[DELIVER, 0, 0]].all()
        idle = (view.job < 0).all(dim=1)
        assert not view.items[idle, ITEM[WAIT, 0, 0]].any()
        assert not (view.exists & ~project.real[..., None]).any()
        world.step(*policy(view))
    assert world.done.all()
    result = world.result()
    assert (result.score >= 0).all() and (result.score <= 1 + 1e-6).all()


def deliver(view):
    item = torch.full((len(view.money),), ITEM[DELIVER, 0, 0])
    return item, item * 0


def test_deliver_is_always_possible_and_an_empty_project_is_worth_0():
    result = play(*draw(seeded(), 64, 10), deliver, seeded(1))
    assert all((column == 0).all() for column in result)


@pytest.mark.parametrize("name", ["20", "strong 1"])
def test_nobody_passes_the_limit(name):
    project, team = projects(seeded(), 200, name, limit=8)
    result = play(project, team, random_policy(seeded(1)), seeded(2))
    assert (result.money <= 8 + 1e-4).all() and not result.cut.any()
    assert (result.money > 4).float().mean() > 0.5


def test_fable_without_money_can_still_integrate_and_deliver():
    project, team = projects(seeded(), 50, "strong 1", limit=8)
    world = World(project, team, seeded(1))
    set_team(world, skill=1.0)
    world.team = world.team._replace(silent=torch.zeros(50, 1))
    for module in [*range(10), *range(10)]:
        can = world.items()[:, ITEM[DRAFT, module, 0]]
        world.done = ~can  # the others wait
        item = torch.full((50,), ITEM[DRAFT, module, 0])
        world.step(item, item * 0)
        world.step(torch.full((50,), ITEM[WAIT, 0, 0]), item * 0)
        world.done[:] = False
    assert not world.items()[:, :10].any() and (world.money >= 0).all()
    order(world, INTEGRATE, 0, 0)
    order(world, DELIVER, 0, 0)
    assert (world.result().score > 0).all()


def test_the_objective_has_the_prices_of_the_design():
    project, team = projects(seeded(), 200, "5", limit=8, hour=5)
    result = play(project, team, random_policy(seeded(1)), seeded(2))
    spent = 0.1 * result.money + 5 * result.minutes / 60
    assert torch.allclose(result.objective, result.score - spent / 100, atol=1e-6)
    price = points(torch.tensor(20.0), torch.tensor(90.0), torch.tensor(5.0))
    assert price.item() == pytest.approx(0.095)


class Counted:
    """Random orders of a busy team, that delivers only if nothing else is possible."""

    def __init__(self, seed):
        self.choose, self.steps = random_policy(seeded(seed), 1e-9, 0.01), 0

    def __call__(self, view):
        self.steps += 1
        return self.choose(view)


def test_a_long_project_is_not_cut():
    policy = Counted(1)
    project, team = projects(seeded(), 12, "20", limit=50)
    result = play(project, team, policy, seeded(2))
    assert policy.steps > 1500 and not result.cut.any()


@pytest.mark.parametrize("name", ["20", "strong 1"])
def test_the_guard_is_in_hours_and_the_same_for_all(name):
    class Short(World):
        guard = 60

    assert World.guard == 24 * 60
    project, team = projects(seeded(), 40, name, limit=200)
    result = play(project, team, Counted(1), seeded(2), Short)
    assert result.cut.all() and (result.minutes == 60).all()


def test_a_short_project_does_not_change_a_long_one():
    """4 runs give the same result alone, and beside 4 that deliver at once."""
    project, team = projects(seeded(), 8, "20", limit=20)
    first = torch.arange(4)

    class Beside:
        def __init__(self):
            self.long = torch.arange(8) < 4

        def keep(self, rows):
            self.long = self.long[rows]

        def __call__(self, view):
            # The first possible order that is not to deliver, by the first worker.
            weight = torch.arange(len(ITEM), 0, -1.0)
            weight[ITEM[DELIVER, 0, 0]] = 0.5
            item = (view.items * weight).argmax(dim=1)
            item = torch.where(self.long, item, ITEM[DELIVER, 0, 0])
            return item, who(view, item).long().argmax(dim=1)

    together = play(project, team, Beside(), seeded(1))

    def half(*_):
        self = World(project, team, rng)
        return keep(self, first)

    policy, rng = Beside(), seeded(1)
    policy.keep(first)
    alone = play(keep(project, first), keep(team, first), policy, rng, half)
    assert (alone.minutes > 60).all() and (together.money[4:] == 0).all()
    assert all(torch.equal(a[:4], b) for a, b in zip(together, alone, strict=True))


def test_the_same_seed_gives_the_same_result():
    results = []
    for _ in range(2):
        project, team = draw(seeded(5), 100, 5)
        results.append(play(cheap(project), team, random_policy(seeded(6)), seeded(7)))
    assert all(torch.equal(a, b) for a, b in zip(*results, strict=True))


def test_runs_that_go_on_alone_do_not_mix():
    """Each run gets its own project back, with its own limit and value of an hour."""
    project, team = draw(seeded(5), 300, 5)
    project = cheap(project)
    result = play(project, team, random_policy(seeded(6)), seeded(7))
    spent = points(result.money, result.minutes, project.hour)
    assert torch.allclose(result.objective, result.score - spent, atol=1e-5)
    assert (result.money <= project.money + 1e-4).all()


def test_a_wrong_ancestor_gives_nothing_for_its_descendants():
    world = easy_world(400)
    project = world.project
    world.live_state[:] = torch.where(project.real, RIGHT, EMPTY)
    assert torch.allclose(world.result().score, torch.ones(400))
    world.live_state[:, 0] = SIMPLE
    kept = ~project.ancestors[:, :, 0]
    kept[:, 0] = False
    assert torch.allclose(world.result().score, (project.value * kept).sum(1))


def test_a_new_parent_breaks_the_right_share_of_children():
    world = easy_world(20_000)
    child, real = world.project.parents[:, :, 0], world.project.real
    world.state[:, :, 0] = torch.where(real, RIGHT, EMPTY)
    order(world, INTEGRATE, 0, 0)
    hurt = world.state[:, :, 0] == INTERFACE
    assert not hurt[~child].any()
    assert (world.stale[:, :, 0] == child).all()
    ripple = world.project.ripple[:, None].expand_as(child)[child]
    assert abs(hurt[child].float().mean() - ripple.mean()) < 0.01


def test_a_new_parent_breaks_all_candidates_of_a_child_or_none():
    world = easy_world(5_000)
    child, real = world.project.parents[:, :, 0], world.project.real[..., None]
    world.state[:, :, :2] = torch.where(real, RIGHT, EMPTY)
    world.live[:, 1:] = torch.where(child, 0, -1)[:, 1:]
    world.same[:] = world.live >= 0
    world.live_state[:, 1:] = torch.where(child, RIGHT, EMPTY)[:, 1:]
    order(world, INTEGRATE, 0, 0)
    hurt = (world.state[:, :, :2] == INTERFACE)[child]
    assert 0.1 < hurt.float().mean() < 0.6
    assert torch.equal(hurt[:, 0], hurt[:, 1])
    assert torch.equal(hurt[:, 0], (world.live_state == INTERFACE)[child])


def test_a_parent_that_changes_during_a_draft_can_break_it():
    world = easy_world(20_000, workers=2)
    set_team(world, skill=1.0)
    rows = torch.arange(world.runs)
    child = world.project.parents[:, :, 0].long().argmax(1)
    linked = world.project.parents[rows, child, 0]
    world.state[:, 0, 0] = RIGHT
    world.step(child, child * 0, child * 0)  # item m is the draft of module m
    order(world, INTEGRATE, 0, 0)
    wait(world)
    hurt = (world.state[rows, child, 0] == INTERFACE)[linked].float().mean()
    assert abs(hurt - world.project.ripple[linked].mean()) < 0.015
    assert world.stale[rows, child, 0][linked].all()


def test_an_integrated_version_waits_for_news_before_it_changes():
    world = easy_world(50, workers=2)
    world.state[:, 0, :2] = SIMPLE
    order(world, INTEGRATE, 0, 0)
    assert not world.items()[:, ITEM[INTEGRATE, 0, 0]].any()  # it is integrated
    assert not world.items()[:, ITEM[INTEGRATE, 0, 1]].any()  # no news yet
    order(world, UNIT, 0, 1)
    wait(world)
    assert world.items()[:, ITEM[INTEGRATE, 0, 1]].all()


def test_an_integration_test_blames_a_module_for_its_ancestors():
    world = easy_world(20_000)
    project, rows = world.project, torch.arange(world.runs)
    child = project.parents[:, :, 0].long().argmax(1)
    linked = project.parents[rows, child, 0]
    world.state[:, :, 0] = torch.where(project.real, RIGHT, EMPTY)
    world.live[:], world.same[:] = 0, True
    world.live_state[:] = world.state[:, :, 0]
    world.live_state[:, 0] = SIMPLE
    world.step(ITEM[JOIN, 0, 0] + child, child * 0, child * 0)
    wait(world)
    verdict = world.verdicts[rows, child, 0, 0]
    false = world.team.find[:, 0, RIGHT]
    expected = 1 - (1 - false) * (1 - project.mask)
    assert close((verdict[:, BUG] - expected)[linked], 0)
    assert (verdict[linked].sum(1) == 1).all() and verdict[linked, CLEAN].sum() > 0


def test_no_result_costs_the_full_time_and_changes_nothing():
    world = easy_world(200)
    world.team = world.team._replace(silent=torch.ones_like(world.team.silent))
    order(world, DRAFT, 0, 0)
    paid = world.project.money - world.money
    wait(world)
    assert (world.state == EMPTY).all() and not world.writing.any()
    # The ramp-up adds a quarter of a draft.
    assert torch.allclose(world.now, (LATE + 0.25) * world.team.speed[:, 0])
    assert (paid > 0).all() and (world.failed_jobs[:, 0, DRAFT] == 1).all()


def test_a_job_that_runs_at_the_guard_costs_money_but_gives_nothing():
    world = easy_world(100)
    world.guard = 0.01
    set_team(world, skill=1.0)
    order(world, DRAFT, 0, 0)
    wait(world)
    result = world.result()
    assert world.done.all() and (result.score == 0).all() and (result.money > 0).all()
    assert torch.allclose(result.minutes, torch.tensor(0.01)) and result.cut.all()


def test_without_money_the_team_waits_for_the_last_job():
    world = easy_world(100, workers=5)
    set_team(world, skill=1.0)
    order(world, DRAFT, 0, 0)
    world.money[:] = 0
    items = world.items()
    assert items[:, ITEM[WAIT, 0, 0]].all() and items.sum() == 200  # and deliver
    wait(world)
    order(world, INTEGRATE, 0, 0)
    assert (world.items().sum(1) == 1).all()
    order(world, DELIVER, 0, 0)
    assert torch.allclose(
        world.result().score,
        (world.project.value * (torch.arange(M) == 0)).sum(1),
    )


def test_an_integration_test_needs_all_ancestors():
    world = easy_world(100)
    world.state[:, :, 0] = torch.where(world.project.real, SIMPLE, EMPTY)
    last, rows = world.project.real.sum(1) - 1, torch.arange(100)
    world.step(ITEM[INTEGRATE, 0, 0] + last * K, last * 0, last * 0)
    assert not world.items()[rows, ITEM[JOIN, 0, 0] + last].any()
    assert world.items()[rows, ITEM[DRAFT, 0, 0] + last].all()


def test_a_last_test_without_money_for_a_fix_is_masked():
    world = easy_world(100)
    world.state[:, 0, 0] = SIMPLE
    order(world, INTEGRATE, 0, 0)
    test = ITEM[UNIT, 0, 0]
    assert world.items()[:, test].all()
    price = world.cost()[:, 0, 0]
    world.money = 0.6 * price  # enough for a test (0.4), but not for a fix too (0.5)
    assert not world.items()[:, test].any()
    world.state[:, 0, 1] = SIMPLE  # now the test can change the choice
    assert world.items()[:, test].all()


def test_one_module_and_one_worker_give_the_numbers_of_l1():
    """Draft, test, fix after a report. The last of 3 programs gets no test."""
    runs, skill, find, false = 60_000, 0.4, 0.7, 0.2
    world = easy_world(runs, project={"bit": torch.full((runs,), 2.0)})
    set_team(world, skill, find, false)
    world.team.find[..., -1] = find  # each bug can be found
    world.project.kinds[:] = torch.eye(5)[0]
    order(world, DRAFT, 0, 0)
    wait(world)
    zero = torch.zeros(runs, dtype=torch.long)
    for _ in range(2):
        # After a clean verdict, a run gives no more orders.
        clean = world.verdicts[:, 0, 0, 0, CLEAN] > 0
        for item, message in ((UNIT, NO_POST), (FIX, MESSAGE[BIT, "newest 1"])):
            world.done = clean.clone()
            world.step(zero + ITEM[item, 0, 0], zero, zero + message)
            world.step(zero + ITEM[WAIT, 0, 0], zero, zero)
            clean |= world.verdicts[:, 0, 0, 0, CLEAN] > 0
    right = world.state[:, 0, 0] == RIGHT
    assert close(right, depth_chance(skill, more_odds(skill, 2.0), find, false, 3))


# Task 4: contexts, messages, families and mocks.


def test_each_token_of_a_context_has_the_same_price():
    world = easy_world(50)
    world.known[:] = True
    for tokens in (12_000, 36_000, 120_000):
        world.context[:] = tokens
        expected = world.team.price[:, 0] * (0.4 + 0.6 * tokens / 12_000)
        assert torch.allclose(world.cost()[:, 0, 0], expected)


def test_a_worker_pays_the_ramp_up_once_and_neighbors_share_it():
    world = easy_world(300, workers=2)
    project = world.project
    first = world.cost()
    order(world, DRAFT, 0, 0)
    wait(world)
    near = project.parents[:, :, 0] | project.parents[:, 0]
    near[:, 0] = True
    assert (world.knows()[:, 0] == near).all() and not world.knows()[:, 1].any()
    assert (world.cost()[:, 1] == first[:, 1]).all()
    now = world.cost()[:, 0]
    # Without the ramp-up, the same context is cheaper. All prices grow with it.
    assert (now[near] < now.amax(1, keepdim=True).expand_as(now)[near]).all()


def test_compact_empties_the_context_and_the_memory():
    world = easy_world(50)
    fresh = world.cost()
    order(world, DRAFT, 0, 0)
    wait(world)
    assert (world.context[:, 0] > FRESH).all() and world.known.any()
    order(world, COMPACT, 0, 0)
    wait(world)
    assert (world.context[:, 0] == FRESH).all() and not world.known.any()
    assert torch.allclose(world.cost(), fresh)


def test_a_compact_takes_random_minutes_and_can_fail():
    world = easy_world(20_000)
    order(world, DRAFT, 0, 0)
    wait(world)
    begin, before = world.now.clone(), world.context.clone()
    fails = torch.rand(world.runs, generator=seeded(3)) < 0.5
    world.team = world.team._replace(silent=fails[:, None].float())
    order(world, COMPACT, 0, 0)
    assert torch.equal(world.view().context, before)  # nobody sees the result yet
    wait(world)
    drafts = (world.now - begin) / world.team.speed[:, 0]
    assert torch.allclose(drafts[fails], torch.tensor(0.2 * LATE), atol=1e-3)
    logs = (drafts[~fails] / 0.2).log() / world.team.spread[~fails, 0]
    assert logs.median().abs() < 0.03 and 0.8 < logs.std() < 1.05
    assert (world.context[~fails] == FRESH).all() and not world.known[~fails].any()
    assert torch.equal(world.context[fails], before[fails])
    assert world.known[fails, 0, 0].all()
    assert torch.equal(world.failed_jobs[:, 0, COMPACT] == 1, fails)


def test_a_full_context_only_permits_a_compact():
    world = easy_world(50, workers=3)
    world.state[:, 0, 0] = SIMPLE
    world.context[:] = 128_000
    items = world.items()
    allowed = {key for key, index in ITEM.items() if items[:, index].any()}
    assert allowed == {(COMPACT, 0, 0), (INTEGRATE, 0, 0), (DELIVER, 0, 0)}
    order(world, COMPACT, 0, 0, worker=1)
    wait(world)
    assert who(world.view(), torch.zeros(50, dtype=torch.long)).sum(0).tolist() == [
        0,
        50,
        0,
    ]


def with_posts(world, count, detail=True):
    """`count` workers reported a real bug in the first candidate of module 0."""
    world.state[:, 0, 0] = SIMPLE
    world.author[:, 0, 0] = world.workers - 1
    for worker in range(count):
        world.post_time[:, 0, 0, worker] = float(worker)
        world.post_bug[:, 0, 0, worker] = True
        world.post_true[:, 0, 0, worker] = detail
        world.verdicts[:, 0, 0, worker, BUG] = 1


@pytest.mark.parametrize("level", [BIT, SUMMARY, FULL])
@pytest.mark.parametrize("which, posts", [("newest 1", 1), ("newest 3", 3)])
def test_a_fix_gains_as_the_design_says(level, which, posts):
    runs, gain, overload, miss = 40_000, 5.0, 0.2, (0.5, 0.1)

    def full(value):
        return torch.full((runs,), value)

    values = dict(gain=full(gain), overload=full(overload), bit=full(1.4))
    values |= dict(loss=torch.tensor(miss).expand(runs, 2))
    world = easy_world(runs, workers=5, project=values)
    set_team(world, skill=0.3)
    with_posts(world, 3)
    order(world, FIX, 0, 0, worker=4, message=MESSAGE[level, which])
    wait(world)
    if level == BIT:
        factor = 1.4
    else:
        light = overload * (0.5 if level == SUMMARY else 1)
        missed = miss[level - SUMMARY] ** posts
        factor = 1 + (gain - 1) * (1 - missed) * math.exp(-light * posts)
    assert close(world.state[:, 0, 0] == RIGHT, more_odds(0.3, factor))


def test_a_false_report_does_not_help_a_fix():
    runs = 40_000
    world = easy_world(runs, workers=5, project={"gain": torch.full((runs,), 5.0)})
    set_team(world, skill=0.3)
    with_posts(world, 1, detail=False)
    order(world, FIX, 0, 0, worker=4, message=MESSAGE[FULL, "newest 1"])
    wait(world)
    assert close(world.state[:, 0, 0] == RIGHT, 0.3)


def test_the_most_trusted_worker_is_read_and_a_muted_one_is_not():
    runs = 20_000
    loss = torch.zeros(runs, 2)
    values = {"gain": torch.full((runs,), 5.0), "loss": loss}
    trust = torch.tensor([0.9, 0.1, 0.5, 0.0, 0.0]).expand(runs, 5)
    for useful, factor in ((0, 5.0), (2, 1.0)):
        world = easy_world(runs, workers=5, project=values)
        set_team(world, skill=0.3)
        with_posts(world, 3)
        world.post_true[:] = False
        world.post_true[:, 0, 0, useful] = True
        order(
            world, FIX, 0, 0, worker=4, message=MESSAGE[FULL, "trusted 1"], trust=trust
        )
        wait(world)
        assert close(world.state[:, 0, 0] == RIGHT, more_odds(0.3, factor))


def test_the_newest_post_decides_if_the_trust_is_equal():
    time = torch.tensor([[3.0, 700.0, 20.0, -1.0]])
    trust = torch.tensor([[0.4, 0.4, 0.4, 0.9]])
    for name, expected in (
        ("trusted 1", [1]),
        ("newest 1", [1]),
        ("trusted 3", [0, 1, 2]),
    ):
        which = tables("cpu").which[[MESSAGE[FULL, name]]]
        assert chosen_posts(time, trust, which)[0].nonzero()[:, 0].tolist() == expected
    trust[0, 2] = 0.41
    which = tables("cpu").which[[MESSAGE[FULL, "trusted 1"]]]
    assert chosen_posts(time, trust, which)[0].nonzero()[:, 0].tolist() == [2]


@pytest.mark.parametrize("level, share", [(BIT, 0), (SUMMARY, 0.25), (FULL, 1)])
def test_a_reader_copies_the_blind_spots(level, share):
    runs, copy, find, false = 40_000, 0.3, 0.8, 0.1
    world = easy_world(runs, workers=5, project={"copy": torch.full((runs,), copy)})
    set_team(world, find=find, false=false)
    with_posts(world, 3)
    world.state[:, 0, 0] = LOGIC
    order(world, UNIT, 0, 0, worker=3, message=MESSAGE[level, "newest 3"])
    wait(world)
    copied = 1 - (1 - share * copy) ** 3
    expected = copied * false + (1 - copied) * find
    assert close(world.verdicts[:, 0, 0, 3, BUG], expected)


@pytest.mark.parametrize("workers", [1, 5])
def test_a_family_shares_its_blind_spots(workers):
    runs, family = 40_000, 0.5
    world = easy_world(runs, workers, project={"family": torch.full((runs,), family)})
    set_team(world, find=0.8, false=0.0)
    world.state[:, 0, 0], world.author[:, 0, 0] = LOGIC, 0
    order(world, UNIT, 0, 0, worker=0)  # the author tests its own work
    wait(world)
    assert close(world.verdicts[:, 0, 0, 0, BUG], (1 - family) * 0.8)


def test_drafts_of_one_family_can_be_right_or_wrong_together():
    runs, family, skill = 40_000, 0.6, 0.4
    world = easy_world(runs, 2, project={"family": torch.full((runs,), family)})
    set_team(world, skill=skill)
    same = world.team.family[:, 0] == world.team.family[:, 1]
    for worker in (0, 1):
        order(world, DRAFT, 0, 0, worker=worker)
    for _ in range(2):
        wait(world)
    right = world.state[:, 0, :2] == RIGHT
    both = right.all(1)
    assert close(both[same], family * skill + (1 - family) * skill**2)
    assert close(both[~same], skill**2)


def test_full_posts_share_one_channel():
    world = easy_world(50, workers=5)
    with_posts(world, 3)
    message = MESSAGE[FULL, "newest 1"]
    order(world, UNIT, 0, 0, worker=3, message=message)
    first = world.channel.clone()
    assert torch.allclose(first, 1500 / world.project.rate)
    order(world, UNIT, 0, 0, worker=4, message=message)
    assert torch.allclose(world.channel, 2 * first)
    assert (world.end[:, 4] > world.channel).all()


def test_a_unit_test_finds_interface_bugs_only_with_mocks():
    runs = 20_000
    for mocks, expected in ((False, 0.1), (True, 0.8)):
        world = easy_world(runs)
        set_team(world, find=0.8, false=0.1, skill=0.5)
        world.state[:, 0, 0] = INTERFACE
        if mocks:
            order(world, PREPARE, 0, 0)
            wait(world)
            assert world.mocks[:, 0].all()
            assert not world.items()[:, ITEM[PREPARE, 0, 0]].any()
        order(world, UNIT, 0, 0)
        wait(world)
        assert close(world.verdicts[:, 0, 0, 0, BUG], expected)


def test_the_view_does_not_change_with_hidden_values():
    project, team = draw(seeded(), 50, 5)
    other = team._replace(
        skill=team.skill * 0.5, find=team.find * 0.5, silent=team.silent * 0.5
    )
    calm = project._replace(
        **{
            name: getattr(project, name) * 0.5
            for name in ("ripple", "mask", "bit", "gain", "copy", "family", "decay")
        },
        hard=(project.hard + 1) % 3,
    )
    first = World(project, team, seeded(1)).view()
    second = World(calm, other, seeded(1)).view()
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
