import numpy as np
import pytest
from scipy.special import betaincinv, ndtr

from cheap_teams.fit import (
    Skill,
    able_fail_parts,
    fail_share,
    fit_gaussian_overlap,
    fit_overlap,
    fit_skill,
    gaussian_fail_team,
    measured_overlap,
)
from cheap_teams.one_stage import Model, fail_team

A, B = (0.4, 0.8), (0.3, 1.5)
SKILLS = [Skill("beta", dict(alpha=a, beta=b)) for a, b in (A, B)]
PROBLEMS = 20_000


def mixture_chances(rho, rng):
    """Pass chances of two models under the overlap law of the method."""
    u, own = rng.random((2, PROBLEMS))
    v = np.where(rng.random(PROBLEMS) < rho, u, own)
    return betaincinv(*A, u), betaincinv(*B, v)


def test_fit_recovers_the_law_that_made_the_data():
    rng = np.random.default_rng(1)
    p = rng.beta(*A, PROBLEMS)
    beta = fit_skill("beta", rng.binomial(10, p), np.full(PROBLEMS, 10))
    assert list(beta.params.values()) == pytest.approx(A, rel=0.05)

    able = rng.random(PROBLEMS) < 0.6
    passes = rng.binomial(10, 0.3 * able)
    fitted = fit_skill("able or never", passes, np.full(PROBLEMS, 10))
    assert fitted.params == pytest.approx(dict(p=0.3, able=0.6), rel=0.05)

    passes = rng.binomial(10, p * able)
    fitted = fit_skill("beta and never", passes, np.full(PROBLEMS, 10))
    assert fitted.pass_chance(100) == pytest.approx(
        0.6 * SKILLS[0].pass_chance(100), rel=0.05
    )


def test_beta_fit_is_never_worse_than_its_constant_limit():
    # One pass in 1,400 attempts. A single start stops at a worse local optimum.
    passes = np.array([1] + [0] * 139)
    beta, constant = (
        fit_skill(law, passes, 10).log_chance(passes, 10).sum()
        for law in ("beta", "constant")
    )
    assert beta >= constant - 1e-3


def test_one_number_of_attempts_applies_to_all_problems():
    assert fit_skill("beta", [3, 7], 10) == fit_skill("beta", [3, 7], [10, 10])
    with pytest.raises(ValueError):
        fit_skill("beta", [10, 10], 10)


def test_fail_share_is_the_chance_to_draw_only_failures():
    # 3 failures in 5 attempts: 3/5 * 2/4 for two draws, impossible for four.
    assert fail_share([2], [5], 2) == pytest.approx([0.3])
    assert fail_share([2], [5], 4) == pytest.approx([0])
    assert fail_share([0, 5], [5, 5], 5) == pytest.approx([1, 0])


@pytest.mark.parametrize("rho", [0, 0.6, 1])
def test_overlap_estimates_recover_rho(rho):
    rng = np.random.default_rng(2)
    chances = mixture_chances(rho, rng)
    many = [rng.binomial(10_000, p) for p in chances]
    for n in (1, 10, 100):
        found = measured_overlap(many, np.full(PROBLEMS, 10_000), n)
        assert found == pytest.approx(rho, abs=0.03)
    few = [rng.binomial(10, p) for p in chances]
    assert fit_overlap(SKILLS, few, 10)[0] == pytest.approx(rho, abs=0.03)


def test_gaussian_overlap_is_recovered_and_predicts_joint_failure():
    rng = np.random.default_rng(3)
    z, noise = rng.standard_normal((2, PROBLEMS))
    chances = betaincinv(*A, ndtr(z)), betaincinv(*B, ndtr(0.7 * z + 0.51**0.5 * noise))
    few = [rng.binomial(10, p) for p in chances]
    r, gaussian = fit_gaussian_overlap(SKILLS, few, 10)
    assert r == pytest.approx(0.7, abs=0.03)
    assert gaussian > fit_overlap(SKILLS, few, 10)[1]
    truth = np.prod([(1 - p) ** 20 for p in chances], axis=0).mean()
    assert gaussian_fail_team(SKILLS, 20, 0.7) == pytest.approx(truth, abs=0.015)


def test_gaussian_law_without_correlation_is_independent():
    models = [Model(*A), Model(*B)]
    expected = fail_team(models, [20, 20], rho=0)
    assert gaussian_fail_team(SKILLS, 20, 0) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("passes", [[0, 0], [5, 5], [6, 1], [-1, 1]])
def test_data_without_information_or_out_of_range_is_rejected(passes):
    with pytest.raises(ValueError):
        fit_skill("beta", passes, [5, 5])


def test_able_or_never_teams_match_simulated_stages():
    able = [{"p": 0.3, "able": 0.4}, {"p": 0.1, "able": 0.9}, {"p": 0.5, "able": 0.6}]
    splits = np.array([[2, 3, 1], [0, 40, 0], [0, 0, 0]])
    independent, together = able_fail_parts(able, splits)
    rng = np.random.default_rng(0)
    for u, exact in (
        (rng.random((400_000, 3)), independent),
        (np.repeat(rng.random((400_000, 1)), 3, axis=1), together),
    ):
        p = np.where(u < [a["able"] for a in able], [a["p"] for a in able], 0)
        found = [((1 - p) ** n).prod(axis=1).mean() for n in splits]
        assert exact == pytest.approx(found, abs=0.003)
    assert together[1] == pytest.approx(0.1 + 0.9 * 0.9**40, rel=1e-12)
