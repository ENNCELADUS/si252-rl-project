"""Checks the other versions of the world of the SWE simulation."""

import pytest
import torch
from test_swe_dag import random_policy, seeded

from cheap_teams.swe_belief import Belief
from cheap_teams.swe_dag import FRESH, RIGHT, M, play
from cheap_teams.swe_directors import DIRECTORS, settings
from cheap_teams.swe_ppo import random_teams
from cheap_teams.swe_scenes import CHANGES, RULES, projects, scene


@pytest.mark.parametrize("name", [*CHANGES, *RULES])
def test_each_scene_ends_with_random_orders_and_with_a_heuristic(name):
    team = f"5/{name}"
    project, workers = projects(seeded(), 60, team)
    adaptive = DIRECTORS["adaptive"](settings("adaptive", 60, "cpu"))
    for policy in (random_policy(seeded(1)), adaptive):
        result = play(project, workers, policy, seeded(2), scene(team)[0])
        assert (result.minutes <= project.minutes + 1e-3).all()


def seen(name):
    """What an observer sees of random orders in a scene."""
    team, found = f"5/{name}", []

    def look(world, view, order, runs):
        found.append((world.team.silent.clone(), view, order))

    project, workers = projects(seeded(), 40, team)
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
    project, workers = projects(seeded(), 40, team)
    policy = DIRECTORS["adaptive"](settings("adaptive", 40, "cpu"))
    factors, tired = [], Belief._tired

    def watch(self, *args):
        factors.append(tired(self, *args).max())
        return tired(self, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Belief, "_tired", watch)
        play(project, workers, policy, seeded(2), scene(team)[0])
    assert max(factors) <= 1


def test_workers_fail_only_after_one_third_of_the_time():
    healthy = failed = 0
    for silent, view, _ in seen("failures"):
        # The team is the one of the order before.
        early = view.minutes > 0.7 * view.full_minutes
        healthy += (silent[early] == 1).sum()
        failed += (silent[~early] == 1).sum()
    assert healthy == 0 and failed > 0


def test_training_can_use_the_rules_of_a_scene():
    world = random_teams(seeded(), 8, world=RULES["free memory"])
    assert world.known.all()


def test_a_team_can_have_more_money_and_other_false_alarms():
    before, _ = projects(seeded(), 20, "5")
    project, workers = projects(seeded(), 20, "5/money 4 false 0.3")
    assert torch.allclose(project.money, 4 * before.money)
    assert torch.allclose(workers.find[..., RIGHT], torch.tensor(0.3))
    assert (workers.find >= 0.3 - 1e-6).all()


def test_an_unknown_scene_is_an_error():
    with pytest.raises(ValueError):
        projects(torch.Generator(), 4, "5/no such scene")
