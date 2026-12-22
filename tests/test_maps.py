import numpy as np
import pytest

from cheap_teams.maps import attempts_needed, least_fail, split_grid
from cheap_teams.one_stage import Model, best_split, fail_alone
from cheap_teams.stages import Level, Problem, SampledLevel, evaluate, simulate

TEAM = (Model(0.5, 1.55), Model(0.55, 1.55), Model(0.6, 1.8))


def curve(level, models, most):
    budgets, splits, starts = split_grid(models, most)
    return budgets, least_fail(level.fail(splits), starts)


def test_best_splits_match_the_full_search():
    budgets, fails = curve(Level(TEAM, 0.8), 3, 60)
    exact = np.array([1 - best_split(TEAM, int(b), 0.8)[1] for b in budgets])
    small = budgets <= 20
    assert fails[small] == pytest.approx(exact[small], rel=1e-9)
    # Large budgets use steps of 1/20, so they are a little worse and never better.
    assert np.all(fails >= exact - 1e-12)
    assert fails == pytest.approx(exact, rel=0.002)


def test_break_even_is_the_smallest_budget_that_is_as_good():
    budgets, fails = curve(Level(TEAM, 0.8), 3, 60)
    goal = fail_alone(Model(1.2, 0.8), 2)
    needed = int(attempts_needed(budgets, fails, goal))
    assert 1 - best_split(TEAM, needed, 0.8)[1] <= goal
    assert 1 - best_split(TEAM, needed - 1, 0.8)[1] > goal
    assert attempts_needed(budgets, fails, 0.0) == np.inf


def test_the_same_model_breaks_even_at_the_same_number_of_attempts():
    model = Model(0.3, 0.9)
    budgets, fails = curve(Level((model,), 0), 1, 20)
    assert attempts_needed(budgets, fails, fail_alone(model, 7)) == 7


def test_sampled_stages_follow_the_given_chances():
    level = SampledLevel(np.array([[0.5, 0.0], [0.0, 1.0], [0.0, 0.0]]))
    splits = [(0, 0), (2, 0), (0, 1), (2, 1)]
    assert level.fail(splits) == pytest.approx([1, 0.75, 2 / 3, 5 / 12])

    class Fixed:
        def act(self, state):
            return (1, 1) if state.money > 1 else None

        def share(self, *_):
            return 1

    problem = Problem((level, level), 2, 8, 4)
    rng = np.random.default_rng(0)
    results = np.array([simulate(problem, Fixed(), rng) for _ in range(8000)])
    error = results.std(axis=0) / np.sqrt(len(results))
    exact = evaluate(problem, Fixed())
    assert np.all(np.abs(results.mean(axis=0) - exact) < 4 * error)


@pytest.mark.parametrize("chances", [[[1.2]], [[np.nan]], [0.5], [[]]])
def test_invalid_chances_are_rejected(chances):
    with pytest.raises(ValueError):
        SampledLevel(np.array(chances))
