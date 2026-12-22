import itertools
import math

import numpy as np
import pytest
from scipy.stats import beta

from cheap_teams.one_stage import (
    Model,
    best_split,
    fail_alone,
    fail_team,
    overlap_limit,
)

# The team and the opponents of the P2 example in docs/method.md.
TEAM = [Model(0.5, 1.55), Model(0.55, 1.55), Model(0.6, 1.8)]
RARELY_STUCK = Model(1.2, 0.8, cost=4)
OFTEN_STUCK = Model(0.6, 0.4, cost=4)


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.36, 1.2])
@pytest.mark.parametrize("b", [0.35, 1.0, 3.3])
def test_copies_with_full_overlap_act_as_one_model(alpha, b):
    model = Model(alpha, b)
    for n in (2, 10, 640):
        shared = fail_team([model, model], [n // 2, n - n // 2], rho=1)
        assert shared == pytest.approx(fail_alone(model, n), rel=1e-9)


def test_fitted_model_with_unsafe_quantiles_matches_exact_moments():
    # A fit from the literature notes. SciPy has no quantile for it at tiny u.
    model = Model(0.28, 1.02)
    independent = (1.02 / 1.30) ** 2
    shared = (1.02 * 2.02) / (1.30 * 2.30)
    assert fail_team([model, model], [1, 1], rho=0) == pytest.approx(independent)
    assert fail_team([model, model], [1, 1], rho=1) == pytest.approx(shared)
    limit = overlap_limit([model, model], Model(0.35, 0.65, cost=2), 1)
    assert limit == pytest.approx((0.65 - independent) / (shared - independent))


def test_full_overlap_matches_closed_form_for_different_models():
    # Beta(1, b) has 1 - p(u) = (1 - u)^(1/b), so C(f) = 1 / (1 + sum f_i / b_i).
    models = [Model(1, 0.5), Model(1, 2), Model(1, 5)]
    assert fail_team(models, [1, 4, 10], rho=1) == pytest.approx(1 / 7, rel=1e-9)


@pytest.mark.parametrize("rho", [0, 0.7, 1])
def test_failure_chance_matches_simulated_attempts(rho):
    rng = np.random.default_rng(0)
    stages = 200_000
    attempts = [3, 1, 2]
    same = rng.random(stages) < rho
    shared_u = rng.random(stages)
    failed = np.ones(stages, dtype=bool)
    for model, n in zip(TEAM, attempts, strict=True):
        u = np.where(same, shared_u, rng.random(stages))
        failed &= rng.binomial(n, beta.ppf(u, model.alpha, model.beta)) == 0
    # Four standard errors are at most 0.0045.
    assert fail_team(TEAM, attempts, rho) == pytest.approx(failed.mean(), abs=0.0045)


@pytest.mark.parametrize(
    ("expensive", "limits"),
    [
        (RARELY_STUCK, [0.42, 0.36, 0.29, 0.23]),
        (OFTEN_STUCK, [0.42, 0.59, 0.66, 0.69]),
    ],
)
def test_overlap_limits_match_the_method_table(expensive, limits):
    found = [overlap_limit(TEAM, expensive, x) for x in (1, 2, 4, 8)]
    assert np.round(found, 2).tolist() == limits


@pytest.mark.parametrize("expensive", [RARELY_STUCK, OFTEN_STUCK])
@pytest.mark.parametrize("x", [1, 4])
def test_best_team_wins_only_below_the_limit(expensive, x):
    limit = overlap_limit(TEAM, expensive, x)
    target = 1 - fail_alone(expensive, x)
    budget = x * expensive.cost
    assert best_split(TEAM, budget, limit - 0.001)[1] > target
    assert best_split(TEAM, budget, limit + 0.001)[1] < target


def test_overlap_limit_edges():
    model = Model(0.5, 1.5)
    # One attempt of the same model for the same money is a tie, not a win.
    assert overlap_limit([model], model, 1) == 0
    # Two copies tie at full overlap and win below it.
    assert overlap_limit([model, model], model, 2) == 1
    # Twice the attempts of the same model win at any overlap.
    assert overlap_limit([model], Model(0.5, 1.5, cost=2), 1) == math.inf
    # The budget cannot pay for a cheap attempt.
    assert overlap_limit([Model(0.5, 1.5, cost=3)], model, 1) == 0


def test_budget_is_exact_up_to_rounding():
    assert best_split([Model(1, 1)], 0.9999999995, rho=0)[0] == (0,)
    assert best_split([Model(1, 1, cost=0.1)], 0.3, rho=0)[0] == (3,)


@pytest.mark.parametrize("rho", [0, 0.7, 1])
def test_best_split_matches_full_search_with_unequal_costs(rho):
    models = [Model(0.3, 0.9, 0.1), Model(0.6, 1.2, 0.25), Model(1.0, 1.1, 0.4)]
    budget = 1.0
    affordable = [
        n
        for n in itertools.product(range(11), range(5), range(3))
        if 10 * n[0] + 25 * n[1] + 40 * n[2] <= 100
    ]
    split, passed = best_split(models, budget, rho)
    assert split in affordable
    best = max(1 - fail_team(models, n, rho) for n in affordable)
    assert passed == pytest.approx(best, rel=1e-12)


@pytest.mark.parametrize(
    "call",
    [
        lambda: Model(0, 1),
        lambda: Model(1, math.nan),
        lambda: Model(1, 1, cost=-1),
        lambda: fail_alone(TEAM[0], -1),
        lambda: fail_alone(TEAM[0], math.nan),
        lambda: fail_team(TEAM, [1, 2], 0.5),
        lambda: fail_team(TEAM, [1, 2, 3], 1.1),
        lambda: best_split(TEAM, -1, 0.5),
        lambda: best_split([], 1, 0.5),
        lambda: overlap_limit(TEAM, RARELY_STUCK, -1),
        lambda: overlap_limit(TEAM, RARELY_STUCK, 1.5),
    ],
)
def test_invalid_input_is_rejected(call):
    with pytest.raises(ValueError):
        call()
