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


def test_a_job_costs_the_hidden_price_of_its_project_when_it_ends():
    run("""
from cheap_teams.swe_dag import COMPACT, DRAFT, ITEM, WAIT
world.team.silent[:] = 0
world.keep(torch.arange(1999, -1, -2))  # some runs end earlier than others
worker = torch.zeros(1000, dtype=torch.long)
for job in DRAFT, COMPACT:
    before = world.money.clone()
    world.step(torch.full((1000,), ITEM[job, 0, 0]), worker)
    listed = before - world.money
    world.step(torch.full((1000,), ITEM[WAIT, 0, 0]), worker)
    ratio = (before - world.money) / listed
    assert torch.allclose(ratio, world.paid, rtol=1e-2)
assert ratio.min() < 0.4 and ratio.max() > 2.5
""")


def test_a_job_without_enough_money_gives_nothing():
    run("""
from cheap_teams.swe_dag import DRAFT, EMPTY, ITEM, WAIT
world.team.silent[:], world.money[:] = 0, 0.2
worker = torch.zeros(2000, dtype=torch.long)
real = world.cost()[:, 0, 0] * world.paid
world.step(torch.full((2000,), ITEM[DRAFT, 0, 0]), worker)
world.step(torch.full((2000,), ITEM[WAIT, 0, 0]), worker)
empty = world.state[:, 0, 0] == EMPTY
assert empty[real > 0.2].all() and not empty[real < 0.2].any()
assert world.money.min() == 0
""")


def test_only_a_complete_right_project_pays():
    run("""
real = world.project.real
world.live_state = torch.where(real, RIGHT, world.live_state)
result = world.result()
assert torch.allclose(result.score, torch.ones(2000))
assert torch.allclose(result.score, result.objective)  # nothing was spent
world.live_state[:, 0] = -1
assert not world.result().score.any()
""")
