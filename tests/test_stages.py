import math
from functools import lru_cache
from itertools import product

import numpy as np
import pytest
from scipy.special import digamma

from cheap_teams.one_stage import (
    Model,
    best_split,
    fail_alone,
    fail_team,
    overlap_limit,
)
from cheap_teams.policies import (
    BestFew,
    EqualTurns,
    ExactPlanner,
    SimpleRule,
    StageShares,
)
from cheap_teams.stages import Level, Problem, State, evaluate, simulate

FIRST = Level((Model(0.5, 1.0, 1), Model(0.4, 0.5, 2)), rho=0.7)
RESULT = Level((Model(0.5, 1.0, 1), Model(0.4, 0.5, 3)), rho=0.7)
NOTES = Level((Model(0.9, 1.0, 2), Model(0.7, 0.5, 4)), rho=0.9)
LEVELS = (FIRST, RESULT, NOTES)


def one_stage(models, rho, budget, rounds, **more):
    return Problem((Level(tuple(models), rho),), 1, budget, rounds, **more)


def random_teams(count, size, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        alpha, b = rng.uniform(0.05, 1.5, size), rng.uniform(0.3, 4, size)
        yield [Model(*x) for x in zip(alpha, b, strict=True)]


@pytest.mark.parametrize("sizes", [None, (0, 1, 2)])
@pytest.mark.parametrize("price", [0, 0.02])
def test_planner_matches_a_direct_search(price, sizes):
    stages, budget, rounds, cap = 3, 9, 4, 3

    @lru_cache(maxsize=None)
    def best(stage, level, failures, money, rounds):
        if stage == stages or rounds == 0:
            return 0.0
        team, values = LEVELS[level], [0.0]
        for n in product(sizes or range(cap + 1), repeat=2):
            cost = n[0] * team.models[0].cost + n[1] * team.models[1].cost
            after = (failures[0] + n[0], failures[1] + n[1])
            if n == (0, 0) or cost > money or max(after) > cap:
                continue
            fails = fail_team(team.models, after, team.rho) / fail_team(
                team.models, failures, team.rho
            )
            rest = money - cost, rounds - 1
            won = 1 / stages + max(best(stage + 1, i, (0, 0), *rest) for i in (1, 2))
            lost = best(stage, level, after, *rest)
            values.append((1 - fails) * won + fails * lost - price * cost)
        return max(values)

    problem = Problem(LEVELS, stages, budget, rounds, cap, sizes, price)
    planner = ExactPlanner(problem)
    for b, t in product(range(budget + 1), range(rounds + 1)):
        expected = best(0, 0, (0, 0), b, t)
        assert planner.value(b, t) == pytest.approx(expected, abs=1e-7)
    result = evaluate(problem, planner)
    value = result.passed - price * result.money
    assert value == pytest.approx(best(0, 0, (0, 0), budget, rounds), abs=1e-7)


@pytest.mark.parametrize("policy", [ExactPlanner, SimpleRule])
def test_exact_scores_match_simulated_tasks(policy):
    problem = Problem(LEVELS, 3, 14, 5, price=0.01)
    policy = policy(problem)
    rng = np.random.default_rng(0)
    results = np.array([simulate(problem, policy, rng) for _ in range(8000)])
    error = results.std(axis=0) / math.sqrt(len(results))
    assert np.all(np.abs(results.mean(axis=0) - evaluate(problem, policy)) < 4 * error)


@pytest.mark.parametrize("rounds", [1, 4])
def test_extra_rounds_do_not_help_one_stage(rounds):
    for rho, team in zip((0, 0.5, 1), random_teams(3, 2), strict=True):
        planner = ExactPlanner(one_stage(team, rho, 10, rounds))
        assert planner.value(10, rounds) == pytest.approx(
            best_split(team, 10, rho)[1], abs=1e-7
        )


def test_p1_sharing_passes_at_least_as_many_stages_as_no_sharing():
    team = [Model(0.3, 0.3), Model(0.25, 0.3)]
    for rho in (0, 0.5, 1):
        # history[stage][model] is (failures, passed) when nobody shares.
        def chance(stage, rho=rho):
            """Chance of the failures and passes of both models at one stage."""
            total = 0
            for extra in product(*(range(done + 1) for _, done in stage)):
                failures = [f + e for (f, _), e in zip(stage, extra, strict=True)]
                total += (-1) ** sum(extra) * fail_team(team, failures, rho)
            return total

        @lru_cache(maxsize=None)
        def alone(history, budget, chance=chance):
            passed = [sum(stage[i][1] for stage in history) for i in (0, 1)]
            values = [max(passed) / 2]
            for i in (0, 1):
                if budget == 0 or passed[i] == 2:
                    continue
                now = history[passed[i]]
                after = []
                for f, done in ((1, 0), (0, 1)):
                    stage = list(now)
                    stage[i] = (now[i][0] + f, done)
                    after.append(tuple(stage))
                fails = chance(after[0]) / chance(now)
                values.append(
                    sum(
                        p
                        * alone(
                            (*history[: passed[i]], s, *history[passed[i] + 1 :]),
                            budget - 1,
                        )
                        for p, s in zip((fails, 1 - fails), after, strict=True)
                    )
                )
            return max(values)

        level = Level(tuple(team), rho)
        planner = ExactPlanner(Problem((level, level), 2, 7, 7))
        start = (((0, 0), (0, 0)),) * 2
        gains = [planner.value(b, b) - alone(start, b) for b in range(8)]
        assert min(gains) > -1e-7
        assert (max(gains) > 0.001) == (rho < 1)


@pytest.mark.parametrize("x", [1, 3])
def test_p2_the_team_wins_only_below_the_overlap_limit(x):
    team = [Model(0.5, 1.55), Model(0.55, 1.55), Model(0.6, 1.8)]
    expensive = Model(1.2, 0.8, 4)
    target = ExactPlanner(one_stage([expensive], 0, 4 * x, x)).value(4 * x, x)
    limit = overlap_limit(team, expensive, x)
    assert 0.01 < limit < 0.99
    for rho, wins in ((limit - 0.01, True), (limit + 0.01, False)):
        value = ExactPlanner(one_stage(team, rho, 4 * x, x)).value(4 * x, x)
        assert (value > target) == wins


@pytest.mark.parametrize(
    ("cheap", "expensive"),
    [
        (Model(0.8, 4), Model(0.3, 0.3, 4)),  # leads on large budgets only
        (Model(0.3, 0.6), Model(1.2, 0.8, 4)),  # leads on small budgets only
    ],
)
def test_p3_the_lead_changes_when_the_two_rules_disagree(cheap, expensive):
    def rate(model):
        a, b = model.alpha, model.beta
        return (digamma(a + b) - digamma(b)) / model.cost

    small, large = rate(cheap) > rate(expensive), cheap.alpha > expensive.alpha
    assert small != large
    for budget, leads in ((0.001, small), (1e5, large)):
        fails = [fail_alone(m, budget / m.cost) for m in (cheap, expensive)]
        assert (fails[0] < fails[1]) == leads


def test_p4_the_highest_pass_chance_first_is_best_without_overlap():
    for team in random_teams(10, 3):
        for rho in (0, 0.5, 1):
            problem = one_stage(team, rho, 8, 8)
            best = ExactPlanner(problem).value(8, 8)
            greedy = evaluate(problem, SimpleRule(problem)).passed
            assert greedy >= (1 - 1 / math.e) * best
            if rho == 0:
                assert greedy == pytest.approx(best, abs=1e-7)


def test_p5_diversity_gives_a_faster_rate_only_without_overlap():
    team = [Model(0.2, 1.0), Model(0.6, 1.0)]

    def exponent(rho, n=2**15):
        large, small = (
            fail_team(team, [n, n], rho),
            fail_team(team, [n / 2, n / 2], rho),
        )
        return -math.log2(large / small)

    assert exponent(0) == pytest.approx(0.8, abs=0.001)
    assert exponent(1) == pytest.approx(0.6, abs=0.03)
    # With small overlap the rate comes near 0.6 slowly.
    assert 0.6 < exponent(0.3) < exponent(0.3, 2**8) < 0.8


def test_simple_rule_spreads_the_money_over_the_rounds():
    problem = one_stage([Model(0.5, 1), Model(0.5, 1, 3)], 0.5, 12, 3)
    rule = SimpleRule(problem)
    assert rule.act(State(0, 0, (0, 0), 12, 3)) == (4, 0)
    assert rule.act(State(0, 0, (0, 0), 2, 3)) == (1, 0)
    assert rule.act(State(0, 0, (0, 0), 0, 3)) is None


def test_equal_turns_ignores_skill():
    problem = one_stage([Model(1, 1), Model(0.1, 3), Model(0.1, 3)], 0.5, 12, 3)
    turns = EqualTurns(problem)
    assert turns.act(State(0, 0, (0, 0, 0), 12, 3)) == (2, 1, 1)
    assert turns.act(State(0, 0, (2, 1, 1), 8, 2)) == (1, 2, 1)


def test_stage_shares_sees_that_a_model_gets_stuck():
    """One attempt is better at level 1, but ten attempts are better at level 2."""
    first = Level((Model(0.1, 0.1),), 0)
    problem = Problem((first, first, Level((Model(2, 3),), 0)), 2, 20, 10)
    assert SimpleRule(problem).share(1, 10, 9) == 1
    assert StageShares(problem).share(1, 10, 9) == 2
    assert StageShares(problem).share(1, 1, 9) == 1


def test_stage_shares_compares_one_attempt_if_money_is_short():
    result, notes = Level((Model(1, 3, 2),), 0), Level((Model(1, 1, 3),), 0)
    problem = Problem((result, result, notes), 5, 20, 10)
    assert StageShares(problem).share(1, 6, 9) == 2


def test_simple_rule_can_buy_the_best_model_above_its_share():
    problem = one_stage([Model(0.1, 1), Model(1, 0.1, 3)], 0.5, 6, 3)
    assert SimpleRule(problem).act(State(0, 0, (0, 0), 6, 3)) == (0, 1)


def test_simple_rule_runs_for_a_large_team():
    level = Level(tuple(next(random_teams(1, 8))), 0.8)
    problem = Problem((level, level), 5, 100, 10, sizes=(0, 1, 2, 4, 8))
    assert 0 < evaluate(problem, SimpleRule(problem)).passed < 1


def test_planner_breaks_ties_by_money_and_rounds():
    team = [Model(1, 1), Model(1, 1.5)]
    for models in (team, team[::-1]):
        problem = one_stage(models, 0, 2, 2)
        result = evaluate(problem, ExactPlanner(problem))
        assert result[:1] + result[2:] == pytest.approx((0.7, 1.5, 1.5))


def test_one_stage_ignores_the_share_levels():
    assert ExactPlanner(Problem(LEVELS, 1, 4, 2)).value(4, 2) > 0


@pytest.mark.parametrize(
    "call",
    [
        lambda: Level((Model(1, 1, 0.5),), 0),
        lambda: Level((), 0),
        lambda: Level((Model(1, 1),), 1.5),
        lambda: Problem((FIRST,), 2, 5, 5),
        lambda: Problem((FIRST, Level((Model(1, 1),), 0)), 2, 5, 5),
        lambda: Problem(LEVELS, 2, -1, 5),
        lambda: Problem(LEVELS, 2, 5, 5, sizes=(1, 2)),
        lambda: Problem(LEVELS, 2, 5, 5, price=math.nan),
    ],
)
def test_invalid_problem_is_rejected(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize("attempts", [(0, 0), (-1, 1), (9, 0), (3, 0)])
def test_forbidden_round_is_rejected(attempts):
    class Fixed:
        def act(self, state):
            return attempts

    with pytest.raises(ValueError):
        evaluate(Problem(LEVELS, 2, 8, 5, sizes=(0, 1, 2)), Fixed())


def test_best_few_plans_for_the_best_models():
    models = [
        Model(0.1, 3),
        Model(1, 1),
        Model(0.1, 4),
        Model(0.8, 1),
        Model(0.5, 1, 2),
    ]
    level = Level(tuple(models), 0.7)
    problem = Problem((level, level), 3, 9, 4, None, (0, 1, 2, 4))
    policy = BestFew(problem)
    assert policy.models == [1, 3, 4]
    few = Level((models[1], models[3], models[4]), 0.7)
    best = ExactPlanner(problem.with_levels((few, few))).value(9, 4)
    assert evaluate(problem, policy).passed == pytest.approx(best, abs=1e-7)
    assert best > evaluate(problem, SimpleRule(problem)).passed - 1e-9
