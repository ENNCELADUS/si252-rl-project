"""The simulator with the values of the pilot. It changes the tables of its process, so
each test has its own one."""

import subprocess
import sys

BEGIN = """
import torch
from cheap_teams import swe_pilot
from cheap_teams.swe_belief import Belief
from cheap_teams.swe_dag import RIGHT
swe_pilot.fit()
rng = torch.Generator().manual_seed(0)
world = swe_pilot.teams(rng, 2000)
"""


def run(text):
    command = [sys.executable, "-c", BEGIN + text]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_belief_knows_the_values_of_the_pilot():
    run("""
team, belief = world.team, Belief(world.view())
assert team.price.shape[1] == 3 and not team.tier.any() and not team.family.any()
assert (belief.skill.mean((0, 1)) - team.skill.mean((0, 1))).abs().max() < 0.02
assert abs(belief.speed.mean() / team.speed.mean() - 1) < 0.05
assert abs(belief.false.mean() - team.find[..., RIGHT].mean()) < 0.01
""")


def test_a_job_costs_the_hidden_price_of_its_project():
    run("""
from cheap_teams.swe_dag import ITEM, DRAFT
before, listed = world.money.clone(), world.cost()[:, 0, 0]
item = torch.full((2000,), ITEM[DRAFT, 0, 0])
world.step(item, torch.zeros(2000, dtype=torch.long))
ratio = (before - world.money) / listed
assert torch.allclose(ratio, world.paid, rtol=1e-3)
assert ratio.min() < 0.5 and ratio.max() > 2.5 and world.money.min() >= 0
""")


def test_half_of_the_score_needs_the_whole_project():
    run("""
real = world.project.real
world.live_state = torch.where(real, RIGHT, world.live_state)
assert torch.allclose(world.result().score, torch.ones(2000))
world.live_state[:, 0] = -1  # the first module has no parents, but children
score = world.result().score
assert score.max() < 0.5 and score.min() >= 0
result = world.result()
assert torch.allclose(result.score, result.objective)  # nothing was spent
""")
