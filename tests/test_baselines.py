import numpy as np
import pytest

from cheap_teams.baselines import no_sharing
from cheap_teams.one_stage import Model
from cheap_teams.policies import ExactPlanner
from cheap_teams.stages import Level, Problem, SampledLevel


def test_one_model_alone_is_the_same_as_the_planner():
    level = SampledLevel(np.array([[0.1], [0.6], [0.0]]))
    planner = ExactPlanner(Problem((level, level), 3, 9, 9))
    alone = no_sharing(level, 3, 9)
    assert alone == pytest.approx([planner.value(b, 9) for b in range(10)], abs=1e-7)


def test_sharing_free_results_is_never_worse():
    level = SampledLevel(np.array([[0.7, 0.0], [0.0, 0.5], [0.2, 0.3]]))
    planner = ExactPlanner(Problem((level, level), 2, 8, 8))
    alone = no_sharing(level, 2, 8)
    shared = np.array([planner.value(b, 8) for b in range(9)])
    assert np.all(shared >= alone - 1e-7)
    assert shared[4] > alone[4] + 0.05


def test_dear_models_get_fewer_attempts():
    # Money for one attempt of the second model, or for three of the first.
    level = Level((Model(1, 1, 1), Model(1, 1, 3)), 0)
    assert no_sharing(level, 1, 3) == pytest.approx([0, 1 / 2, 2 / 3, 3 / 4])


def test_three_models_alone_match_simulated_tasks():
    level = Level((Model(0.3, 0.8, 2), Model(0.5, 1.5, 2), Model(0.4, 0.4, 3)), 0.6)
    rng = np.random.default_rng(0)
    p = np.array([[level.draw(rng) for _ in range(3)] for _ in range(4000)])
    waits = rng.geometric(np.maximum(p, 1e-12)).cumsum(axis=1)
    found = np.zeros(15)
    for a, b, c in np.ndindex(8, 8, 5):
        if (money := 2 * a + 2 * b + 3 * c) <= 14:
            share = (waits <= [a, b, c]).sum(axis=1).max(axis=1).mean() / 3
            found[money] = max(found[money], share)
    found = np.maximum.accumulate(found)
    assert no_sharing(level, 3, 14) == pytest.approx(found, abs=0.02)


def test_whole_number_chances_and_bad_sizes():
    level = SampledLevel(np.array([[1, 0]], dtype=np.uint8))
    assert no_sharing(level, 1, 1) == pytest.approx([0, 1])
    for stages, budget in ((0, 1), (1, -1)):
        with pytest.raises(ValueError):
            no_sharing(level, stages, budget)
