"""Checks the other versions of the world of the SWE simulation."""

import pytest
import torch
from test_swe_dag import random_policy, seeded

from cheap_teams.swe_belief import Belief
from cheap_teams.swe_dag import FRESH, ITEM, RAMP_TOKENS, M, play
from cheap_teams.swe_directors import DIRECTORS, settings
from cheap_teams.swe_ppo import random_teams
from cheap_teams.swe_scenes import CHANGES, RULES, projects, scene


@pytest.mark.parametrize("name", [*CHANGES, *RULES])
def test_each_scene_ends_with_random_orders_and_with_a_heuristic(name):
    team = f"5/{name}"
    project, workers = projects(seeded(), 60, team, limit=3)
    adaptive = DIRECTORS["adaptive"](settings("adaptive", 60, "cpu"))
    for policy in (random_policy(seeded(1)), adaptive):
        result = play(project, workers, policy, seeded(2), scene(team)[0])
        assert (result.money <= 3 + 1e-4).all()


def seen(name):
    """What an observer sees of random orders in a scene."""
    team, found = f"5/{name}", []

    def look(world, view, order, runs):
        found.append((world.team.silent.clone(), view, order))

    project, workers = projects(seeded(), 40, team, limit=3)
    play(project, workers, random_policy(seeded(1)), seeded(2), scene(team)[0], look)
    return found


def test_the_rules_of_the_scenes_hold():
    for _, view, order in seen("one draft"):
        begun = (view.exists | view.writing).any(dim=2)
        assert not (view.items[:, :M] & begun).any()
    assert all((order[2] == 0).all() for _, _, order in seen("no messages"))
    assert all((view.context == FRESH).all() for _, view, _ in seen("free memory"))


def test_the_belief_never_takes_a_worker_for_better_than_fresh():
    team = "5/free memory"
    project, workers = projects(seeded(), 40, team, limit=3)
    policy = DIRECTORS["adaptive"](settings("adaptive", 40, "cpu"))
    factors, tired = [], Belief._tired

    def watch(self, *args):
        factors.append(tired(self, *args).max())
        return tired(self, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Belief, "_tired", watch)
        play(project, workers, policy, seeded(2), scene(team)[0])
    assert max(factors) <= 1


def test_workers_fail_only_after_30_minutes():
    healthy = failed = 0
    for silent, view, _ in seen("failures"):
        # The team is the one of the order before.
        early = view.now <= 30
        healthy += (silent[early] == 1).sum()
        failed += (silent[~early] == 1).sum()
    assert healthy == 0 and failed > 0


def test_three_of_ten_workers_fail_and_three_are_slow():
    project, workers = projects(seeded(), 200, "10/failures")
    world = RULES["failures"](project, workers, seeded(1))
    world.now[:] = 31
    deliver = torch.full((200,), len(ITEM) - 1)
    world.step(deliver, deliver * 0)
    silent, slow = world.team.silent == 1, world.team.speed > 3.9 * workers.speed
    assert (silent.sum(1) == 3).all() and (slow.sum(1) == 3).all()
    assert not (silent & slow).any() and len(silent.unique(dim=0)) > 50


def test_free_memory_keeps_the_ramp_up_of_a_new_module():
    project, workers = projects(seeded(), 50, "5/free memory")
    world = RULES["free memory"](project, workers, seeded(1))
    assert (world.length() == FRESH + RAMP_TOKENS).all()
    first = torch.zeros(50, dtype=torch.long)
    world.step(first, first)
    assert (world.length()[:, 0, 0] == FRESH).all()


def test_training_can_use_the_rules_of_a_scene():
    world = random_teams(seeded(), 8, world=RULES["free memory"])
    assert isinstance(world, RULES["free memory"])


def test_projects_take_a_case():
    drawn, team = projects(seeded(), 500, "5")
    assert 6 <= drawn.money.min() and drawn.money.max() <= 200
    assert 0.7 <= drawn.hour.min() and drawn.hour.max() <= 20
    project, same = projects(seeded(), 500, "5", limit=20, hour=5)
    assert (project.money == 20).all() and (project.hour == 5).all()
    assert torch.equal(project.value, drawn.value)
    assert all(torch.equal(a, b) for a, b in zip(team, same, strict=True))


def test_an_unknown_scene_is_an_error():
    with pytest.raises(ValueError):
        projects(torch.Generator(), 4, "5/no such scene")
