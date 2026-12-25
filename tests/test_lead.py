"""Numerical checks of L1-L5 in docs/proofs.md, the planner, the simulator and PPO."""

from itertools import product

import numpy as np
import pytest

from cheap_teams.arena import (
    ALONE_ROUTINES,
    OWN,
    SUBMIT,
    WORKER_ROUTINES,
    View,
    allowed,
    alone,
    draw_sides,
    pick,
    play,
    routine,
)
from cheap_teams.lead import (
    EXPLAIN,
    GEMMA,
    LEAD,
    NO_BUG,
    QWEN,
    REPORT,
    TEAM_ACTIONS,
    alarm_chances,
    best_plan,
    ceiling,
    loop_chance,
    more_odds,
    price,
)
from cheap_teams.lead import test_pays as pays
from cheap_teams.ppo import (
    INPUTS,
    Net,
    advise,
    features,
    load_rule,
    log_chances,
    save_rule,
)

BOTH = (GEMMA, QWEN)


@pytest.fixture(scope="module")
def sides():
    return draw_sides(np.random.default_rng(1), 12, rounds=(5, 5))


def copies(side, count):
    return type(side)(*(np.repeat(np.asarray(f)[None], count, axis=0) for f in side))


def average(side, policy, runs=200_000, seed=0, **switches):
    """Mean score, and four standard errors."""
    rng = np.random.default_rng(seed)
    score, *_ = play(copies(side, runs), policy, rng, **switches)
    return score.mean(), 4 * score.std() / np.sqrt(runs)


@pytest.mark.parametrize(
    "tester, name", [((LEAD,), "own test"), (BOTH, "workers test, F")]
)
def test_l1_loop_formula_matches_the_simulator(sides, tester, name):
    form = EXPLAIN if tester == BOTH else REPORT
    for k in range(3):
        side = pick(sides[0], k)  # 5 rounds are 3 programs
        again = more_odds(side.skill[LEAD], side.repair[form])
        right = np.array(
            [
                loop_chance(a, b, side.kinds, side.find, side.false, tester, 3)
                for a, b in zip(side.skill[LEAD], again, strict=True)
            ]
        )
        expected = side.weights @ (right + (1 - right) * side.partial)
        mean, error = average(side, (ALONE_ROUTINES | WORKER_ROUTINES)[name])
        assert abs(mean - expected) < error


def test_l1_closed_form():
    kinds, find, false = np.array([0.5, 0.3, 0.2]), [0.4, 0.6, 0.3], [0.1, 0.2, 0.05]
    alarm = alarm_chances(find, false)
    first, a, programs = 0.3, 0.45, 6
    u = np.prod(1 - alarm[list(BOTH), 0])
    v = kinds @ np.prod(1 - alarm[list(BOTH), 1:], axis=0)

    def d(chance):
        return 1 - chance * u - (1 - chance) * v

    total = (1 - d(a) ** (programs - 2)) / (1 - d(a))
    formula = first * u + d(first) * (a * u * total + d(a) ** (programs - 2) * a)
    assert formula == pytest.approx(
        loop_chance(first, a, kinds, find, false, BOTH, programs)
    )


def one_level(side, z=1):
    """The side with one difficulty, and 0 points for a wrong program."""
    return side._replace(weights=np.eye(3)[z], partial=np.zeros(3))


def test_l2_no_plan_is_above_the_ceiling(sides):
    for k in range(4):
        for side in (one_level(pick(sides[0], k)), one_level(pick(sides[1], k))):
            models = side if side.kinds[1] > 0 else alone(side)  # GPT has no kind B
            # One model alone cannot ask for an explanation.
            factors = models.repair[: EXPLAIN if len(models.find) == 1 else None]
            best = more_odds(models.skill[:, 1].max(), factors.max())
            assert best_plan(models) <= ceiling(best, side.kinds[2]) + 1e-9


def test_l2_long_tests_come_near_the_ceiling(sides):
    side = one_level(pick(sides[0], 0))._replace(
        kinds=np.array([0.3, 0.4, 0.3]),
        find=np.array([0.7, 0.8, 0.8]),
        false=np.array([0.1, 0.0, 0.0]),
        repair=np.array([1.0, 1.5, 2.0]),
        rounds=400,
        money=1e9,
    )
    limit = ceiling(more_odds(side.skill[LEAD, 1], 2.0), 0.3)

    def policy(view):
        # Submit after 5 quiet tests, but only a program that followed a repair.
        quiet = view.no_bug[:, GEMMA] >= 5
        new = ~view.has_program | (view.last != NO_BUG) | (quiet & (view.past_bugs < 1))
        test = TEAM_ACTIONS.index(("test", BOTH, EXPLAIN))
        choice = np.where(new, 0, np.where(quiet, SUBMIT, test))
        return np.where(allowed(view)[np.arange(len(new)), choice], choice, SUBMIT)

    # Programs before the first repair can be more than one, but all later programs
    # follow a reported bug, because a quiet one is submitted.
    mean, error = average(side, policy, runs=50_000)
    assert abs(mean - limit) < error + 1e-3


def test_l2_comparison_needs_a_visible_bug(sides):
    # GPT finds none of its bugs and has no false alarms, so it never gets a repair.
    gpt = one_level(alone(pick(sides[1], 0)))._replace(
        skill=np.full((1, 3), 0.3),
        false=np.zeros(1),
        kinds=np.array([0, 0, 1.0]),
        repair=np.array([1, 3.0, 3.0]),
        money=1e9,
    )
    team = gpt._replace(skill=np.full((1, 3), 0.4), kinds=np.array([0.1, 0, 0.9]))
    team = team._replace(repair=np.ones(3))
    assert ceiling(more_odds(0.3, 3), 1.0) > ceiling(0.4, 0.9)
    assert best_plan(gpt) == pytest.approx(0.3)
    assert best_plan(team) >= 0.4


def test_l3_condition_matches_the_two_choices():
    rng = np.random.default_rng(3)
    seen = set()
    for _ in range(200):
        weights = rng.dirichlet(np.ones(3))
        right, again, partial = rng.random((3, 3)) * [[1], [1], [0.7]]
        kinds = rng.dirichlet(np.ones(3))
        false = rng.uniform(0, 0.3, 3)
        alarm = alarm_chances(rng.uniform(false, 1), false)
        # Enumerate z, the program and the two verdicts of the workers.
        submit = test = 0.0
        for z, x, g, q in product(range(3), range(4), (0, 1), (0, 1)):
            p = weights[z] * (right[z] if x == 0 else (1 - right[z]) * kinds[x - 1])
            for i, bug in ((GEMMA, g), (QWEN, q)):
                p *= alarm[i, x] if bug else 1 - alarm[i, x]
            old = 1.0 if x == 0 else partial[z]
            new = again[z] + (1 - again[z]) * partial[z]
            submit += p * old
            test += p * (new if g or q else old)
        any_bug = 1 - np.prod(1 - alarm[list(BOTH)], axis=0)
        wrong = kinds @ any_bug[1:]
        answer = pays(weights, right, any_bug[0], wrong, again, partial)
        assert answer == (test > submit)
        seen.add(answer)
    assert seen == {True, False}


def test_l4_more_testers():
    def loop(testers, false, blind=0.2):
        find, false = [0.4] * (testers + 1), [false] * (testers + 1)
        kinds = [0, 1 - blind, blind]  # only workers find these bugs
        return loop_chance(0.5, 0.5, kinds, find, false, range(1, testers + 1), 3)

    with_alarms = [loop(n, 0.2) for n in (1, 2, 3, 6)]
    assert np.round(with_alarms, 3).tolist() == [0.551, 0.582, 0.595, 0.579]
    assert np.all(np.diff([loop(n, 0.0) for n in range(1, 9)]) > 0)


def test_l5_format_condition(sides):
    # The planner has one repair left and pays nothing else, so F wins exactly when
    # its repair is better, and money decides if the repair is equal.
    base = pick(sides[0], 0)._replace(rounds=3, find=np.array([0.2, 0.7, 0.1]))
    for factor in (0.8, 1.25):
        side = base._replace(repair=np.array([1, 2, 2 * factor]))
        only = side._replace(repair=np.array([1, 2, 1e-9]))
        assert (best_plan(side) > best_plan(only) + 1e-6) == (factor > 1)
    # A little less money than the explanation needs: F is not possible.
    side = base._replace(repair=np.array([1, 2, 4.0]), read=np.array([0, 0, 0.1]))
    test = ("test", (GEMMA,), EXPLAIN)
    need = side.cost[LEAD] * 2 + sum(price(side, test))
    enough = best_plan(side._replace(money=need))
    short = best_plan(side._replace(money=need - 0.01))
    assert enough > short + 1e-6


def test_l5_price_limit(sides):
    # Write, test once with one worker, and write again after a reported bug. With the
    # price `limit` of money, L5 says that R and F are equal.
    side = pick(sides[0], 0)._replace(
        rounds=3, repair=np.array([1, 1, 4.0]), read=np.array([0, 0.001, 0.05])
    )
    alarm = alarm_chances(side.find, side.false)[GEMMA]
    a = side.skill[LEAD]
    bug = side.weights * (a * alarm[0] + (1 - a) * (side.kinds @ alarm[1:]))
    gain = (bug * (more_odds(a, 4) - a) * (1 - side.partial)).sum() / bug.sum()
    limit = gain / (side.read[EXPLAIN] - side.read[REPORT])

    def value(form, money_price):
        many, rng = copies(side, 200_000), np.random.default_rng(form)
        score, spent, _ = play(many, routine(("test", (GEMMA,), form)), rng)
        result = score - money_price * spent
        return result.mean(), result.var() / len(result)

    for share in (0.5, 1, 2):
        (f, noise_f), (r, noise_r) = (
            value(form, share * limit) for form in (EXPLAIN, REPORT)
        )
        expected = bug.sum() * gain * (1 - share)
        error = 4 * np.sqrt(noise_f + noise_r)
        assert abs(f - r - expected) < error
        assert share == 1 or abs(expected) > error


def search(side, state, last, money, rounds):
    """The best value, from all hidden paths, without beliefs or rounding.

    `state` maps (z, x) to the chance of this state and of what happened before. `x` is
    None if there is no program.
    """
    written = all(x is not None for _, x in state)
    best = 0.0
    if written:
        points = [1.0 if x == 0 else side.partial[z] for z, x in state]
        best = sum(p * s for p, s in zip(state.values(), points, strict=True))
    if rounds == 0:
        return best
    alarm = alarm_chances(side.find, side.false)
    for action in side.actions[:-1]:
        always, extra = price(side, action)
        if always + extra > money:
            continue
        if action[0] == "write":
            new = {}
            for (z, _), p in state.items():
                a = more_odds(side.skill[action[1], z], side.repair[last])
                for x, share in enumerate([a, *((1 - a) * side.kinds)]):
                    new[z, x] = new.get((z, x), 0.0) + p * share
            left = money - always
            best = max(best, search(side, new, NO_BUG, left, rounds - 1))
        elif written:
            total = 0.0
            for bugs in product((0, 1), repeat=len(action[1])):
                new = {
                    (z, x): p
                    * np.prod(
                        [
                            alarm[i, x] if bug else 1 - alarm[i, x]
                            for i, bug in zip(action[1], bugs, strict=True)
                        ]
                    )
                    for (z, x), p in state.items()
                }
                form = action[2] if any(bugs) else last
                left = money - always - extra * any(bugs)
                total += search(side, new, form, left, rounds - 1)
            best = max(best, total)
    return best


def test_planner_agrees_with_direct_search(sides):
    for k, money in ((0, 0.5), (1, 0.5), (2, 0.008)):
        side = pick(sides[0], k)._replace(rounds=3, money=money)
        for models in (side, alone(side)):
            start = {(z, None): p for z, p in enumerate(models.weights)}
            direct = search(models, start, NO_BUG, money, 3)
            assert best_plan(models) == pytest.approx(direct, abs=1e-9)


def test_planner_is_never_below_simple_policies(sides):
    for k in range(4):
        team, own = pick(sides[0], k), alone(pick(sides[1], k))
        best, lead = best_plan(team), best_plan(alone(team))
        assert best >= lead - 1e-9
        for policy in (ALONE_ROUTINES | WORKER_ROUTINES).values():
            mean, error = average(team, policy, runs=50_000)
            assert best >= mean - error
        for policy in ALONE_ROUTINES.values():
            mean, error = average(pick(sides[1], k), policy, runs=50_000)
            assert best_plan(own) >= mean - error


def test_planner_is_not_below_a_routine_for_team_333():
    # With beliefs rounded to 2 decimals, this plan was 0.43 points too low.
    teams, _ = draw_sides(np.random.default_rng(254), 400, rounds=(3, 6))
    lead = alone(pick(teams, 333))
    a, again = lead.skill[LEAD], more_odds(lead.skill[LEAD], lead.repair[REPORT])
    # 3 rounds: write, test, and write again after a reported bug.
    right = np.array(
        [
            loop_chance(p, q, lead.kinds, lead.find, lead.false, (LEAD,), 2)
            for p, q in zip(a, again, strict=True)
        ]
    )
    exact = lead.weights @ (right + (1 - right) * lead.partial)
    assert exact == pytest.approx(0.405623, abs=1e-6)
    assert best_plan(lead) == pytest.approx(exact)


def test_planner_can_leave_out_actions(sides):
    side = pick(sides[0], 0)
    own = [a for a in TEAM_ACTIONS if a[0] == "submit" or a[1] in (LEAD, (LEAD,))]
    assert best_plan(side, own) == pytest.approx(best_plan(alone(side)))


def test_routine_uses_an_exact_budget(sides):
    # 0.3 - 0.1 - 0.1 is a little less than 0.1 for a computer.
    side = pick(sides[0], 0)._replace(cost=np.full(3, 0.1), money=0.3, rounds=3)
    many = copies(side, 1000)
    *_, rounds = play(many, ALONE_ROUTINES["own test"], np.random.default_rng(0))
    assert set(rounds) == {2, 3}


def test_money_limits(sides):
    side = pick(sides[0], 0)
    cheapest = side.cost.min()
    assert best_plan(side._replace(money=cheapest * 0.99)) == 0.0
    # Money for one program of the cheapest model only.
    one = side._replace(money=cheapest * 1.01)
    a = side.skill[side.cost.argmin()]
    expected = side.weights @ (a + (1 - a) * side.partial)
    assert best_plan(one) == pytest.approx(expected)
    _, spent, _ = play(
        copies(side._replace(money=0.012, rounds=20), 5000),
        WORKER_ROUTINES["workers test to the end, F"],
        np.random.default_rng(0),
    )
    assert spent.max() <= 0.012 + 1e-9


def test_repeated_verdicts_and_kept_programs(sides):
    # A repeated verdict makes the second test useless.
    side = pick(sides[0], 0)._replace(rounds=20)
    test = ("test", (GEMMA,), REPORT)
    once, _ = average(side, routine(test), repeat=True)
    twice, error = average(side, routine(test, clean=2), repeat=True, seed=1)
    assert abs(once - twice) < 2 * error
    # Only false alarms, and a right program always survives a rewrite.
    sure = one_level(side)._replace(
        skill=np.full((3, 3), 0.5), find=np.ones(3), false=np.full(3, 0.5)
    )
    sure = sure._replace(kinds=np.array([1.0, 0, 0]), repair=np.ones(3), rounds=3)
    lost, _ = average(sure, routine(test), keep=0.0)
    kept, error = average(sure, routine(test), keep=1.0)
    # Right at first (1/2) and quiet or kept, or wrong, found, and right after it.
    assert abs(kept - 0.75) < error
    assert abs(lost - 0.625) < error


def test_tests_to_the_end_keep_money_and_a_round_for_the_repair(sides):
    many, _ = draw_sides(np.random.default_rng(5), 2000, least_money=0.01)
    steps = []
    policy = ALONE_ROUTINES["own test to the end"]
    play(many, policy, np.random.default_rng(0), steps=steps)
    ends = [(view, choice == len(TEAM_ACTIONS) - 1) for _, view, choice in steps]
    for view, end in ends:
        # Nobody has to submit a program with a reported bug.
        assert not (end & (view.last != NO_BUG)).any()
        early = end & (view.rounds_left > 1) & view.has_program
        assert (view.money_left < 2 * view.cost[:, LEAD])[early].all()


def test_worlds_change_only_what_they_say(sides):
    side = one_level(pick(sides[0], 0))._replace(
        skill=np.full((3, 3), 0.5),
        find=np.ones(3),
        false=np.zeros(3),
        kinds=np.array([0.5, 0, 0.5]),
        repair=np.array([1.0, 3, 3]),
        partial=np.full(3, 0.4),
        rounds=3,
    )
    worker = routine(("test", (GEMMA,), REPORT))
    # The mean score of a wrong program stays 0.4, but the kind that nobody finds gets
    # 0.4 + 0.4 / 2. The first program is right (1/2) or blind (1/4), or else the second
    # one is right with chance 3/4.
    once, error = average(side, routine(), subtle=1)
    assert abs(once - 0.7) < error
    for sign in (1, -1):
        mean, error = average(side, worker, subtle=sign)
        blind = 0.4 + sign * 0.2
        assert abs(mean - (0.5 + blind / 4 + (0.75 + 0.25 * 0.4) / 4)) < error
    # Workers never find a bug that only the lead can find, and the lead always does.
    mean, error = average(side, worker, lead_only=1.0)
    assert abs(mean - 0.7) < error
    mean, error = average(side, routine(OWN), lead_only=1.0)
    assert abs(mean - (0.5 + 0.4 / 4 + (0.75 + 0.25 * 0.4) / 4)) < error
    # All programs are blind or right, so all reports are false and give no repair.
    noisy = side._replace(kinds=np.array([0, 0, 1.0]), false=np.full(3, 0.5))
    mean, error = average(noisy, worker, only_true=True)
    assert abs(mean - 0.7) < error
    mean, _ = average(noisy, worker)
    assert mean > 0.7 + 2 * error
    # A true report still gives the repair.
    mean, error = average(side, worker, only_true=True)
    assert abs(mean - (0.5 + 0.4 / 4 + (0.75 + 0.25 * 0.4) / 4)) < error


def test_a_verdict_repeats_with_its_chance(sides):
    many = copies(pick(sides[0], 0)._replace(rounds=4), 100_000)
    many = many._replace(find=many.find * 0 + 0.5, false=many.false * 0 + 0.5)
    test = TEAM_ACTIONS.index(("test", (GEMMA,), REPORT))
    submit = len(TEAM_ACTIONS) - 1

    def policy(view):
        tests = view.no_bug[:, GEMMA] + view.bug[:, GEMMA]
        return np.where(view.has_program, np.where(tests < 2, test, submit), 0)

    for repeat in (0.0, 0.4, 1.0):
        steps = []
        play(many, policy, np.random.default_rng(0), steps=steps, repeat=repeat)
        same = (steps[-1][1].bug[:, GEMMA] != 1).mean()  # none or two reported bugs
        assert abs(same - (repeat + (1 - repeat) / 2)) < 0.01


def test_network_gradient():
    rng = np.random.default_rng(0)
    net = Net(2, rng, width=5)
    net.params = [p.astype(float) for p in net.params]
    x, push = rng.normal(size=(7, INPUTS)), rng.normal(size=(7, 2))
    net.forward(x)
    grads = net.backward(push)
    for param, grad in zip(net.params, grads, strict=True):
        step = np.zeros_like(param)
        step.flat[1] = 1e-6
        param += step
        high = (net.forward(x) * push).sum()
        param -= 2 * step
        low = (net.forward(x) * push).sum()
        param += step
        assert (high - low) / 2e-6 == pytest.approx(grad.flat[1], abs=1e-6)


def test_advise_is_the_trained_rule_and_allowed(sides, tmp_path):
    net = Net(len(TEAM_ACTIONS), np.random.default_rng(4))
    net.params[-2] *= 100  # strong and different preferences
    save_rule(net, tmp_path / "rule.npz")
    loaded = load_rule(tmp_path / "rule.npz")
    steps = []
    many, _ = draw_sides(np.random.default_rng(2), 300, least_money=0.02)
    rng = np.random.default_rng(3)

    def explore(view):
        return np.where(allowed(view), rng.random((len(view.money), 11)), -1).argmax(1)

    play(many, explore, rng, steps=steps)
    for _, view, _ in steps[:6]:
        mask = allowed(view)
        best = log_chances(net, features(view), mask).argmax(axis=1)
        for run in range(5):
            action = advise(loaded, **View(*(f[run] for f in view))._asdict())
            assert action == TEAM_ACTIONS[best[run]]
            assert mask[run, TEAM_ACTIONS.index(action)]


def test_planner_with_impossible_verdicts_and_exact_money(sides):
    side = one_level(pick(sides[0], 0))._replace(
        skill=np.full((3, 3), 0.5),
        kinds=np.array([1.0, 0, 0]),
        find=np.ones(3),
        false=np.zeros(3),
        repair=np.array([1, 1, 3]),
        cost=np.full(3, 0.1),
        read=np.array([0, 0, 0.05]),
        money=0.5,
        rounds=3,
    )
    actions = [("write", LEAD), ("test", BOTH, EXPLAIN), ("submit",)]
    # Both workers always agree. A repair succeeds with probability 3/4.
    assert best_plan(side, actions) == pytest.approx(0.875, abs=1e-9)
    assert best_plan(side._replace(money=0.49), actions) == 0.5
