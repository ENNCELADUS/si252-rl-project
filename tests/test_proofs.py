"""Numerical checks of the limits in docs/proofs.md that other tests do not cover."""

import numpy as np
import pytest
from scipy.special import gammaln, psi

from cheap_teams.one_stage import Model, fail_alone, fail_parts, quantile

SHARES = np.r_[0, np.geomspace(1e-5, 0.5, 80)]
SHARES = np.unique(np.r_[SHARES, 1 - SHARES])


def best_fail(models, rho, budget):
    """Failure chance of the best split of two models, over a fine grid of splits."""
    money = np.column_stack([SHARES, 1 - SHARES]) * budget
    independent, shared = fail_parts(models, money / [m.cost for m in models])
    return (rho * shared + (1 - rho) * independent).min()


def constant(models, rho):
    """`rho * s` of P5 and P6."""
    top = max(m.alpha for m in models)
    return rho * min(
        m.cost**top * np.exp(gammaln(top + m.beta) - gammaln(m.beta))
        for m in models
        if m.alpha == top
    )


@pytest.mark.parametrize("rho", [0.3, 0.6, 0.9])
def test_p5_diversity_multiplies_the_failure_chance_by_the_overlap(rho):
    models = [Model(0.8, 1, 2), Model(0.7, 2, 1)]
    gaps = []
    for budget in (1e3, 1e4, 1e5):
        found = best_fail(models, rho, budget)
        alone = min(fail_alone(m, budget / m.cost) for m in models)
        gaps.append(found / alone / rho - 1)
    assert found * budget**0.8 == pytest.approx(constant(models, rho), rel=0.05)
    assert 0.05 > gaps[2] > 0 and gaps[2] < gaps[1] / 1.5 < gaps[0] / 2


def test_p5_another_law_with_the_same_outcome_overlap_has_the_fast_rate():
    """Models share one of four blocks of ranks, and are independent in a block."""
    u = np.union1d(np.geomspace(1e-14, 1, 4001), [0.25, 0.5, 0.75])
    mid, width = np.sqrt(u[1:] * u[:-1]), np.diff(u)
    skills = (0.5, 1.0), (0.4, 0.8)
    chances = [quantile(a, b, mid) for a, b in skills]
    block = np.minimum((mid * 4).astype(int), 3)

    def joint(values):
        """Mean of the product of a function of each model under the block law."""
        inside = [
            [(v * width)[..., block == k].sum(axis=-1) for k in range(4)]
            for v in values
        ]
        return 4 * sum(x * y for x, y in zip(*inside, strict=True))

    # Our law with this rho has the same means and the same chance that both pass.
    apart = np.prod([a / (a + b) for a, b in skills])
    together = (chances[0] * chances[1] * width).sum()
    rho = (joint(chances) - apart) / (together - apart)
    assert rho == pytest.approx(0.9256, abs=1e-3)  # from adaptive integration

    n = np.array([1e3, 1e4])
    fails = [np.exp(n[:, None] * np.log1p(-p)) for p in chances]
    models = [Model(*skill) for skill in skills]
    ours = [best_fail(models, rho, 2 * x) for x in n]
    other = joint(fails)
    assert np.log10(other[0] / other[1]) == pytest.approx(0.9, abs=0.01)
    assert np.log10(ours[0] / ours[1]) == pytest.approx(0.5, abs=0.02)


def test_p6_small_budgets_follow_the_mean_log_failure_per_unit_of_money():
    models = [Model(0.3, 2, 1.0), Model(0.5, 1.2, 2.5)]
    rate = max((psi(m.alpha + m.beta) - psi(m.beta)) / m.cost for m in models)
    for rho in (0.0, 0.7):
        assert (1 - best_fail(models, rho, 1e-4)) / 1e-4 == pytest.approx(
            rate, rel=1e-3
        )


@pytest.mark.parametrize("reading", [0.2, 0.6])
def test_p6_constants_decide_large_budgets_with_equal_exponents(reading):
    """F lowers beta and raises the overlap and the cost."""
    result = [Model(0.9, 2.0), Model(0.7, 1.0)], 0.6
    notes = [Model(0.9, 1.2, 1 + reading), Model(0.7, 0.6, 1 + reading)], 0.8
    leads = constant(*notes) < constant(*result)
    assert leads == (reading == 0.2)
    assert (best_fail(*notes, 1e5) < best_fail(*result, 1e5)) == leads
