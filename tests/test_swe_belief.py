"""Checks the filter that all directors of the SWE simulation share."""

import math

import pytest
import torch
from test_swe_dag import (
    cheap,
    easy_world,
    order,
    random_policy,
    seeded,
    set_team,
    wait,
    with_posts,
)

from cheap_teams.lead import more_odds
from cheap_teams.swe_belief import MIDDLE, Belief
from cheap_teams.swe_dag import (
    BUG,
    CLEAN,
    DELIVER,
    DRAFT,
    FIX,
    FRESH,
    FULL,
    INTEGRATE,
    INTERFACE,
    ITEM,
    LOGIC,
    LONG,
    MESSAGE,
    RIGHT,
    SIMPLE,
    SUMMARY,
    UNIT,
    World,
    draw,
    strong_team,
)


def test_the_first_guess_of_the_skill_is_right_on_average():
    project, team = draw(seeded(), 4000, 20)
    _, strong = strong_team(seeded(1), project)
    for members in (team, strong):
        belief = Belief(World(project, members, seeded(2)).view())
        for tier in members.tier.unique():
            here = members.tier == tier
            gap = belief.skill[here].mean(0) - members.skill[here].mean(0)
            assert (gap.abs() < 0.03).all(), (tier, gap)


def test_the_first_guesses_of_the_strong_model_are_its_own():
    project, _ = draw(seeded(), 4000, 1)
    project, strong = strong_team(seeded(1), project)
    belief = Belief(World(project, strong, seeded(2)).view())
    for name in ("speed", "silent", "false"):
        true = strong.find[..., RIGHT] if name == "false" else getattr(strong, name)
        guess = getattr(belief, name)
        assert guess.mean().item() == pytest.approx(true.mean().item(), rel=0.03)


def follow(world, belief, *item, **how):
    order(world, *item, **how)
    belief.update(world.view())


def test_the_filter_is_bayes_if_the_workers_are_known():
    world = easy_world(300, workers=5)
    # The author has another family than the testers.
    world.team.family[:, 0], world.team.family[:, 1:] = 0, 1
    team, project = world.team, world.project
    view = world.view()
    belief = Belief(view, known=team)
    follow(world, belief, DRAFT, 0, 0, worker=0)
    wait(world)
    belief.update(world.view())
    hard = torch.full((300, 3), 0.15).scatter(1, project.guess[:, :1], 0.7)
    # P(difficulty, state). The first context has only the ramp-up in it.
    tired = math.exp(-MIDDLE["decay"] * 6_000 / LONG)
    skill = more_odds(team.skill[:, 0], tired)
    joint = torch.cat(
        [skill[..., None], ((1 - skill) / 5)[..., None].repeat(1, 1, 5)], 2
    )
    joint = joint * hard[..., None]
    for worker in (1, 2, 3, 4, 1):
        length = world.context[:, worker] - FRESH + 6_000 * ~world.knows()[:, worker, 0]
        follow(world, belief, UNIT, 0, 0, worker=worker)
        wait(world)
        belief.update(world.view())
        bug = world.post_bug[:, 0, 0, worker]
        find, false = team.find[:, worker], team.find[:, worker, :1]
        odds = (-MIDDLE["decay"] * length / LONG).exp()[:, None]
        chance = torch.maximum(more_odds(find, odds), false)
        for state in (RIGHT, INTERFACE, 5):  # no mocks, and nobody finds state 5
            chance[:, state] = false[:, 0]
        like = torch.where(bug[:, None], chance, 1 - chance)
        joint = joint * like[:, None]
    expected = joint.sum(1) / joint.sum((1, 2))[:, None]
    assert torch.allclose(belief.state[:, 0, 0], expected, atol=1e-5)


def play_with_belief(runs, workers, seed, steps=None):
    """Random orders, and the belief about the integrated versions at the end."""
    project, team = draw(seeded(seed), runs, workers)
    world, policy = (
        World(cheap(project), team, seeded(seed + 1)),
        random_policy(seeded(3)),
    )
    belief = Belief(world.view())
    count = 0
    while not world.done.all() and (steps is None or count < steps):
        world.step(*policy(world.view()))
        belief.update(world.view())
        count += 1
    return world, belief


def test_the_belief_is_as_right_as_it_says():
    world, belief = play_with_belief(2000, 10, seed=1)
    state = belief.state[world.state >= 0]
    assert torch.allclose(state.sum(1), torch.ones(len(state)), atol=1e-4)
    on = world.live >= 0
    said, true = belief.module_right()[on], (world.live_state == RIGHT)[on].float()
    group = said.argsort().argsort() * 10 // len(said)
    for g in range(10):
        gap = said[group == g].mean() - true[group == g].mean()
        assert abs(gap) < 0.07, f"group {g}: {gap:.3f}"


def test_only_a_report_can_have_a_detail_for_a_fix():
    belief = Belief(easy_world(1).view())
    one = torch.ones(1)
    for level in (SUMMARY, FULL):
        assert belief.detail(level, 3 * one, 0 * one, 0.5 * one) == 1
        single, triple = (belief.detail(level, 3 * one, n * one, one) for n in (1, 3))
        assert 1.5 < single < triple
    world = easy_world(50, workers=5)
    with_posts(world, 3)
    world.post_bug[:, 0, 0, 2] = False  # the newest post says that it is clean
    belief = Belief(world.view())
    for worker, name, reports in ((3, "newest 1", 0), (4, "newest 3", 2)):
        follow(world, belief, FIX, 0, 0, worker=worker, message=MESSAGE[FULL, name])
        assert (belief.reports[:, worker] == reports).all()
        world.writing[:], world.job[:] = False, -1
        belief.view = world.view()


def test_the_trust_finds_the_better_tester():
    runs = 400
    world = easy_world(runs, workers=5)
    # Workers 2 and 3 are specialists. All project values are known to be calm here.
    assert (world.team.tier[:, [2, 3]] == 1).all()
    set_team(world, skill=0.5)
    better = torch.rand(runs, generator=seeded(9)) < 0.5
    for worker, good in ((2, better), (3, ~better)):
        world.team.find[:, worker] = torch.where(good, 0.8, 0.3)[:, None]
        world.team.find[:, worker, [RIGHT, 5]] = 0.1
    world.project.kinds[:] = torch.eye(5)[0]
    belief = Belief(world.view())
    for turn in range(60):
        module, job = turn // 6 % 10, turn % 3
        if job == 0:
            follow(world, belief, DRAFT, module, 0, worker=0)
        else:
            slot = turn // 3 % 2
            follow(world, belief, UNIT, module, slot, worker=2 if job == 1 else 3)
        wait(world)
        belief.update(world.view())
        world.context[:] = FRESH
    trust = belief.trust()
    assert ((trust[:, 2] > trust[:, 3]) == better).float().mean() > 0.6


def test_a_worker_that_never_answers_looks_silent():
    world = easy_world(20, workers=3)
    world.team = world.team._replace(silent=torch.eye(3)[1].expand(20, 3))
    belief = Belief(world.view())
    for _ in range(8):
        for worker in (1, 2):
            world.state[:, 0, 0], world.author[:, 0, 0] = SIMPLE, 0
            world.context[:] = FRESH
            follow(world, belief, UNIT, 0, 0, worker=worker)
            wait(world)
            belief.update(world.view())
    assert (belief.silent[:, 1] > belief.silent[:, 2] + 0.3).all()


def test_the_belief_does_not_use_hidden_values():
    """Two worlds with other hidden values, but the same view, give the same belief."""
    project, team = draw(seeded(), 50, 5)
    other = team._replace(skill=team.skill * 0.5, find=team.find * 0.5)
    beliefs = [Belief(World(project, t, seeded(1)).view()) for t in (team, other)]
    for name in ("find", "skill", "silent", "speed", "state"):
        assert torch.equal(*(getattr(b, name) for b in beliefs))


def test_a_report_lowers_the_belief_and_a_clean_test_raises_it():
    world = easy_world(2000, workers=5)
    belief = Belief(world.view())
    follow(world, belief, DRAFT, 0, 0, worker=2)
    wait(world)
    belief.update(world.view())
    before = belief.right()[:, 0, 0]
    follow(world, belief, UNIT, 0, 0, worker=1)
    wait(world)
    belief.update(world.view())
    bug = world.verdicts[:, 0, 0, 1, BUG] > 0
    after = belief.right()[:, 0, 0]
    assert (after[bug] < before[bug]).all() and (after[~bug] > before[~bug]).all()
    assert ITEM[DELIVER, 0, 0]


def joint(world, belief, module):
    """Mean belief and real share of right first candidates."""
    said = belief.right()[:, module, 0].mean()
    return said.item(), (world.state[:, module, 0] == RIGHT).float().mean().item()


def middle_world(runs, workers, **project):
    """The values of the project that the filter expects, and known workers."""
    values = {
        "ripple": MIDDLE["ripple"],
        "copy": MIDDLE["copy"],
        "read": MIDDLE["read"],
    }
    values |= project
    world = easy_world(
        runs, workers, project={k: torch.full((runs,), v) for k, v in values.items()}
    )
    set_team(world, skill=0.6, find=0.8, false=0.1)
    # Module 1 is a child of module 0 in all projects, and no two workers are related.
    world.project.parents[:, 1] = world.project.parents[:, 1] & False
    world.project.parents[:, 1, 0] = True
    world.team.family[:] = torch.arange(workers) % 4
    return world, Belief(world.view(), known=world.team)


def test_each_change_of_a_parent_during_a_draft_counts():
    world, belief = middle_world(20_000, 2)
    world.state[:, 0, :2] = SIMPLE
    follow(world, belief, DRAFT, 1, 0, worker=0)
    follow(world, belief, INTEGRATE, 0, 0)
    world.locked[:] = False
    follow(world, belief, INTEGRATE, 0, 1)
    wait(world)
    belief.update(world.view())
    assert belief.moves[:, 0].eq(2).all()
    said, true = joint(world, belief, 1)
    assert abs(said - true) < 0.02


def test_a_verdict_is_about_the_version_before_the_parent_changed():
    world, belief = middle_world(40_000, 2)
    follow(world, belief, DRAFT, 1, 0, worker=0)
    wait(world)
    belief.update(world.view())
    world.state[:, 0, 0] = SIMPLE
    follow(world, belief, UNIT, 1, 0, worker=1)
    follow(world, belief, INTEGRATE, 0, 0)
    wait(world)
    belief.update(world.view())
    clean = world.verdicts[:, 1, 0, 1, CLEAN] > 0
    said, right = belief.right()[:, 1, 0], world.state[:, 1, 0] == RIGHT
    for group in (clean, ~clean):
        assert abs(said[group].mean() - right[group].float().mean()) < 0.03


def test_a_unit_test_without_mocks_says_nothing_about_interface_bugs():
    for mocks in (False, True):
        world, belief = middle_world(20, 2)
        belief.known = None
        world.team.find[..., RIGHT] = world.team.find[..., 5] = 0.0
        world.state[:, 0, 0], world.author[:, 0, 0] = RIGHT, 0
        world.mocks[:, 0] = mocks
        world.version[:, 0, 0] = 1
        belief.update(world.view())
        belief.given[:, 0, 0] = 1 / 6
        first = belief.find[:, 1].clone()
        for _ in range(50):
            follow(world, belief, UNIT, 0, 0, worker=1)
            world.outcome[:, 1] = CLEAN
            wait(world)
            belief.update(world.view())
            world.context[:] = FRESH
            belief.given[:, 0, 0] = 1 / 6  # each program is a new one
        now = belief.find[:, 1]
        assert (now[:, LOGIC] < 0.85 * first[:, LOGIC]).all()
        if mocks:
            assert (now[:, INTERFACE] < 0.85 * first[:, INTERFACE]).all()
        else:
            assert torch.allclose(now[:, INTERFACE], first[:, INTERFACE])


def test_a_fix_does_not_change_the_skill_of_a_writer():
    world = easy_world(50, workers=3)
    set_team(world, skill=0.5)
    belief = Belief(world.view())
    skills = [belief.skill[:, 0]]
    for job in (DRAFT, FIX):
        if job == FIX:  # somebody reported a bug
            world.verdicts[:, 0, 0, 2, BUG] = 1
            belief.update(world.view())
        for what_next, worker in ((job, 0), (UNIT, 1)):
            follow(world, belief, what_next, 0, 0, worker=worker)
            wait(world)
            belief.update(world.view())
        skills.append(belief.skill[:, 0])
    first, draft, fix = skills
    assert (first != draft).any(dim=1).all()
    assert torch.equal(draft, fix)


def test_the_filter_knows_how_many_posts_were_read():
    world, belief = middle_world(50, 5)
    with_posts(world, 3)
    belief.update(world.view())
    for worker, (which, count) in enumerate((("newest 1", 1), ("all", 3))):
        follow(world, belief, UNIT, 0, 0, worker=worker, message=MESSAGE[FULL, which])
        assert (belief.reads[:, worker] == count).all()
