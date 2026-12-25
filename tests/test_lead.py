"""Numerical checks of L1-L6 in docs/proofs.md, the planner, the simulator and PPO."""

from itertools import product

import numpy as np
import pytest

from cheap_teams.arena import (
    ALONE_ROUTINES,
    BOTH,
    OWN,
    WORKER_ROUTINES,
    alone,
    copies,
    draw_sides,
    objective,
    pick,
    play,
    routine,
)
from cheap_teams.lead import (
    ACTIONS,
    CAPS,
    FULL,
    GEMMA,
    KIND,
    LEAD,
    MODELS,
    PREPARE,
    PRICE,
    QWEN,
    READ,
    REST,
    SHORT,
    STOP,
    TEST,
    WRITE,
    View,
    alarm_chances,
    alarms,
    allowed,
    best_plan,
    ceiling,
    first_view,
    has,
    loop_chance,
    more_odds,
    reading_gain,
    use,
)
from cheap_teams.lead import test_pays as pays
from cheap_teams.ppo import INPUTS, Net, features, load_rule, rule, save_rule, train

WORKERS = (GEMMA, QWEN)


@pytest.fixture(scope="module")
def sides():
    return draw_sides(np.random.default_rng(1), 12, steps=3)


def free(side, **changes):
    """No prices, and every job gives a result. So the objective is the score."""
    zero = {f: getattr(side, f) * 0 for f in ("cost", "read", "minutes", "calls")}
    zero |= {f: getattr(side, f) * 0 for f in ("missing", "silent", "fail")}
    return side._replace(**(zero | {"limit": 1e9} | changes))


def one_level(side, z=1):
    """The side with one difficulty, and 0 points for a wrong program."""
    return side._replace(weights=np.eye(3)[z], partial=np.zeros(3), slow=np.zeros(3))


def average(side, policy, runs=60_000, seed=0, what="objective", **switches):
    """Mean of the objective or the score, and four standard errors."""
    result = play(copies(side, runs), policy, np.random.default_rng(seed), **switches)
    values = getattr(result, what)
    return values.mean(), 4 * values.std() / np.sqrt(runs)


@pytest.mark.parametrize("testers, level", [(OWN, SHORT), (BOTH, FULL)])
def test_l1_loop_formula_matches_the_simulator(sides, testers, level):
    for k in range(3):
        side = free(pick(sides[0], k), steps=5)  # 5 steps are 3 programs
        again = more_odds(side.skill, side.repair[1 if level == SHORT else 2])
        right = np.array(
            [
                loop_chance(a, b, side.kinds, side.find, side.false, testers, 3)
                for a, b in zip(side.skill, again, strict=True)
            ]
        )
        expected = side.weights @ (right + (1 - right) * side.partial)
        mean, error = average(side, routine(testers, level))
        assert abs(mean - expected) < error


def test_l1_closed_form():
    kinds, find, false = np.array([0.5, 0.3, 0.2]), [0.4, 0.6, 0.3], [0.1, 0.2, 0.05]
    alarm = alarm_chances(find, false)
    first, a, programs = 0.3, 0.45, 6
    u = np.prod(1 - alarm[list(WORKERS), 0])
    v = kinds @ np.prod(1 - alarm[list(WORKERS), 1:], axis=0)

    def d(chance):
        return 1 - chance * u - (1 - chance) * v

    total = (1 - d(a) ** (programs - 2)) / (1 - d(a))
    formula = first * u + d(first) * (a * u * total + d(a) ** (programs - 2) * a)
    assert formula == pytest.approx(
        loop_chance(first, a, kinds, find, false, WORKERS, programs)
    )


def test_l2_no_plan_is_above_the_ceiling(sides):
    for k in range(3):
        team = one_level(free(pick(sides[0], k)))
        for side in (team, alone(team)):
            best = more_odds(side.skill[1], side.repair.max())
            assert best_plan(side) <= ceiling(best, side.kinds[2]) + 1e-9


def test_l2_ceiling_at_the_ends_of_the_ranges():
    ends = {pair: ceiling(*pair) for pair in product((0, 1), repeat=2)}
    assert ends == {(0, 0): 0, (0, 1): 0, (1, 0): 1, (1, 1): 1}


def test_l2_long_tests_come_near_the_ceiling(sides):
    side = one_level(free(pick(sides[0], 0)))._replace(
        kinds=np.array([0.3, 0.4, 0.3]),
        find=np.array([0.7, 0.8, 0.8]),
        false=np.array([0.1, 0.0, 0.0]),
        repair=np.array([1.0, 1.5, 2.0]),
        steps=400,
    )
    limit = ceiling(more_odds(side.skill[1], 2.0), 0.3)
    write, test = ACTIONS.index((WRITE, REST, REST)), ACTIONS.index((REST, TEST, TEST))
    fix = ACTIONS.index((FULL, REST, REST))

    def policy(view):
        # Submit after 5 quiet tests, but only a program that followed a repair.
        quiet = view.no_bug[:, GEMMA] >= 5
        again = ~view.has_program | (quiet & (view.past_bugs < 1))
        choice = np.where(quiet, STOP, test)
        choice = np.where(view.bug.any(axis=1), fix, np.where(again, write, choice))
        return np.where(allowed(view)[np.arange(len(choice)), choice], choice, STOP)

    mean, error = average(side, policy, runs=50_000)
    assert abs(mean - limit) < error + 1e-3


def test_l2_comparison_needs_a_visible_bug(sides):
    # GPT finds none of its bugs and has no false alarms, so it never gets a repair.
    gpt = one_level(alone(free(pick(sides[1], 0))))._replace(
        skill=np.full(3, 0.3),
        false=np.zeros(3),
        kinds=np.array([0, 0, 1.0]),
        repair=np.array([1, 3.0, 3.0]),
    )
    team = gpt._replace(skill=np.full(3, 0.4), kinds=np.array([0.1, 0, 0.9]))
    team = team._replace(repair=np.ones(3))
    assert ceiling(more_odds(0.3, 3), 1.0) > ceiling(0.4, 0.9)
    assert best_plan(gpt) == pytest.approx(0.3)
    assert best_plan(team) >= 0.4 - 1e-9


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
        any_bug = 1 - np.prod(1 - alarm[list(WORKERS)], axis=0)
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


def test_l4_a_slow_program_of_a_worker_opens_kind_b_for_the_lead(sides):
    side = pick(sides[0], 0)
    for slow in (False, True):
        table = alarms(side, slow, False)[LEAD, 0]
        assert (table[2] > side.false[LEAD]) == slow
        assert table[3] == side.false[LEAD]


def test_l5_price_of_full_posts(sides):
    # Write, one test by one worker, and one fix after a reported bug. If full posts
    # cost `gain` more, L5 says that short and full posts are equal.
    side = free(pick(sides[0], 0), steps=3, repair=np.array([1, 1, 4.0]))
    a, alarm = side.skill, alarms(side, False, False)[GEMMA, 0]
    bug = side.weights * (a * alarm[0] + (1 - a) * (side.kinds @ alarm[1:]))
    gain = (bug * (more_odds(a, 4) - a) * (1 - side.partial)).sum() / bug.sum()
    for share in (0.5, 1, 2):
        read = np.zeros((3, 3))
        read[LEAD, 2] = share * gain * 0.5 / PRICE  # this money costs `share * gain`
        dear = side._replace(read=read, money=1e9)
        full, noise_f = average(dear, routine({GEMMA: TEST}, FULL), seed=1)
        short, noise_s = average(dear, routine({GEMMA: TEST}, SHORT), seed=2)
        expected = bug.sum() * gain * (1 - share)
        error = np.hypot(noise_f, noise_s)
        assert abs(full - short - expected) < error
        assert share == 1 or abs(expected) > error


def test_l5_the_planner_selects_the_better_posts_that_it_can_pay(sides):
    side = free(pick(sides[0], 0), steps=3, repair=np.array([1, 1.5, 4.0]))
    jobs = [(WRITE, REST, REST), (REST, TEST, REST), ACTIONS[STOP]]
    short, full = (SHORT, REST, REST), (FULL, REST, REST)

    def plan(side, *fixes):
        return best_plan(side, (*jobs, *fixes))

    assert plan(side, short, full) == plan(side, full) > plan(side, short) + 1e-3
    read = np.zeros((3, 3))
    read[LEAD, 2] = 1.0  # more than the budget
    dear = side._replace(read=read)
    assert plan(dear, short, full) == plan(side, short) > plan(dear, full) + 1e-3


def test_l6_when_a_tester_should_read():
    rng = np.random.default_rng(6)
    seen = set()
    for case in range(300):
        side = pick(draw_sides(rng, 1)[0], 0)
        plain, reads = alarms(side, False, False)[QWEN]
        belief = side.weights[:, None] * np.column_stack(
            [side.skill, (1 - side.skill)[:, None] * side.kinds]
        )
        if case % 2:  # earlier tests of the same program by the lead and by Gemma
            before = alarms(side, False, False)[[LEAD, GEMMA], 0]
            gemma = before[1] if case % 4 == 1 else 1 - before[1]
            belief = belief * (1 - before[0]) * gemma
            belief /= belief.sum()
        again, fix_price, read_price = rng.random(3), 0.02, rng.uniform(0, 0.01)
        score = np.column_stack([np.ones(3), *[side.partial] * 3])
        new = (again + (1 - again) * side.partial - fix_price)[:, None]

        def value(chance):
            return (belief * (chance * new + (1 - chance) * score)).sum()

        wrong = belief[:, 1:].sum(axis=1)
        shares = belief[:, 1:].sum(axis=0) / wrong.sum()
        # The shares are the same for each difficulty.
        assert np.allclose(belief[:, 1:], wrong[:, None] * shares)
        gain = reading_gain(shares[:2], plain[1], reads[1], side.copy, plain[0])
        gain *= wrong @ (again * (1 - side.partial) - fix_price)
        assert value(reads) - value(plain) == pytest.approx(gain, abs=1e-12)
        seen.add(gain > read_price)
        if gain < 0:
            seen.add("worse even if it is free")
    assert seen == {True, False, "worse even if it is free"}


def search(side, state, seen, budget, actions):
    """The best value, from all hidden paths, without the shortcuts of the planner.

    `state` maps (z, x) to the chance of this state and of what happened before. `x` is
    None if there is no program. `seen` has the files and the verdicts.
    """
    slow, inputs, posts = seen  # posts: (model, bug or None)
    program = all(x is not None for _, x in state)
    best = 0.0
    for (z, x), p in state.items():
        wrong = side.partial[z] if program else side.slow[z] * slow
        best += p * (1.0 if x == 0 else wrong)
    money, minutes, calls, steps = budget
    if not steps:
        return best
    kind_of = {WRITE: 0, SHORT: 1, FULL: 1, PREPARE: 2, TEST: 3, READ: 3}
    for jobs in actions:
        if jobs == ACTIONS[STOP]:
            continue
        work = [(m, kind_of[job]) for m, job in enumerate(jobs) if job != REST]
        caps = sum(CAPS[k] for _, k in work)
        from_workers = [bug for m, bug in posts if m != LEAD]
        paid = sum(side.cost[m, k] for m, k in work)
        paid += sum(
            side.read[m, 2] * (1 + len(posts)) for m in WORKERS if jobs[m] == READ
        )
        if jobs[LEAD] in (SHORT, FULL):
            level = 1 if jobs[LEAD] == SHORT else 2
            paid += side.read[LEAD, level] * len(from_workers)
        time = max(side.minutes[m, k] for m, k in work)
        used = sum(side.calls[m, k] for m, k in work)
        testers = [m for m in MODELS if jobs[m] in (TEST, READ)]
        if (
            paid > money
            or time > minutes
            or (caps if side.team else used) > calls
            or (testers or jobs[LEAD] in (SHORT, FULL))
            and not program
            or jobs[LEAD] == SHORT
            and True not in [bug for _, bug in posts]
            or jobs[LEAD] == FULL
            and True not in from_workers
            or jobs[QWEN] == PREPARE
            and slow
            or jobs[GEMMA] == PREPARE
            and inputs
            or not side.team
            and any(job != REST for job in jobs[1:])
        ):
            continue
        rest = (money - paid, minutes - time, calls - used, steps - 1)
        total = -PRICE * (paid / 0.5 + time / 60) * sum(state.values())
        alarm = alarms(side, slow, inputs)
        makes = [(1, side.fail[0])] if jobs[QWEN] == PREPARE else []
        makes += [(2, side.fail[1])] if jobs[GEMMA] == PREPARE else []
        for done in product((0, 1), repeat=len(makes)):
            kit, made = 1.0, [slow, inputs]
            for (which, fail), ok in zip(makes, done, strict=True):
                kit *= 1 - fail if ok else fail
                made[which - 1] = made[which - 1] or bool(ok)
            if jobs[LEAD] in (WRITE, SHORT, FULL):
                factor = side.repair[(WRITE, SHORT, FULL).index(jobs[LEAD])]
                nothing, new = {}, {}
                for (z, x), p in state.items():
                    nothing[z, x] = p * kit * side.missing[z]
                    a = more_odds(side.skill[z], factor)
                    for y, share in enumerate([a, *((1 - a) * side.kinds)]):
                        chance = p * kit * (1 - side.missing[z]) * share
                        new[z, y] = new.get((z, y), 0.0) + chance
                total += search(side, nothing, (*made, posts), rest, actions)
                total += search(side, new, (*made, ()), rest, actions)
                continue
            for verdicts in product((True, False, None), repeat=len(testers)):
                new = {}
                for (z, x), p in state.items():
                    p *= kit
                    for m, bug in zip(testers, verdicts, strict=True):
                        q = alarm[m, int(jobs[m] == READ), x]
                        speak = 1 - side.silent[m]
                        p *= (
                            side.silent[m]
                            if bug is None
                            else speak * (q if bug else 1 - q)
                        )
                    new[z, x] = p
                now = posts + tuple(zip(testers, verdicts, strict=True))
                total += search(side, new, (*made, now), rest, actions)
        best = max(best, total)
    return best


def test_planner_agrees_with_direct_search(sides):
    rng = np.random.default_rng(0)
    base = [(WRITE, REST, REST), (WRITE, PREPARE, PREPARE), (FULL, REST, REST)]
    for k in range(6):
        side = pick(sides[k == 4], k)
        if k == 3:
            side = side._replace(money=side.cost[LEAD, 0] * 2, time=20.0)
        if k == 5:
            side = alone(side)
        extra = [ACTIONS[i] for i in rng.choice(STOP, 6, replace=False)]
        some = {*base, (SHORT, REST, REST), (TEST, REST, REST), *extra, ACTIONS[STOP]}
        for steps, actions in ((2, ACTIONS), (3, tuple(some))):
            start = {(z, None): p for z, p in enumerate(side.weights)}
            budget = (side.money, side.time, side.limit, steps)
            direct = search(side, start, (False, False, ()), budget, actions)
            plan = best_plan(side._replace(steps=steps), actions)
            assert plan == pytest.approx(direct, abs=1e-9)


def test_planner_keeps_a_test_that_comes_only_with_a_preparation(sides):
    # Write, test and fix gives 0.5 + 0.5 * 0.5. The only test also prepares a file.
    side = one_level(free(pick(sides[0], 0)))._replace(
        skill=np.full(3, 0.5),
        kinds=np.array([1.0, 0, 0]),
        find=np.ones(3),
        false=np.zeros(3),
        repair=np.ones(3),
    )
    jobs = [(WRITE, REST, REST), (TEST, PREPARE, REST), (SHORT, REST, REST)]
    assert best_plan(side, (*jobs, ACTIONS[STOP])) == pytest.approx(0.75)


def test_a_lead_that_finds_b_changes_nothing_for_the_workers(sides):
    side = pick(sides[0], 0)
    lead = [a for a in ACTIONS if a[1:] == (REST, REST)] + [ACTIONS[STOP]]
    a, b, c = side.kinds
    converted = side._replace(kinds=np.array([a + b, 0, c]))
    both = best_plan(side, lead, lead_finds_b=True)
    assert both == pytest.approx(best_plan(converted, lead))
    assert both > best_plan(side, lead)
    workers = [a for a in ACTIONS if a[0] != TEST]
    assert best_plan(side, workers, lead_finds_b=True) == best_plan(side, workers)


def test_planner_is_never_below_simple_policies(sides):
    for k in range(3):
        team, gpt = pick(sides[0], k), pick(sides[1], k)
        best = best_plan(team)
        no_workers = [a for a in ACTIONS if a[1:] == (REST, REST)] + [ACTIONS[STOP]]
        assert best >= best_plan(team, no_workers) - 1e-9
        for policy in (ALONE_ROUTINES | WORKER_ROUTINES).values():
            mean, error = average(team, policy, runs=20_000)
            assert best >= mean - error
        for policy in ALONE_ROUTINES.values():
            mean, error = average(gpt, policy, runs=20_000)
            assert best_plan(gpt) >= mean - error


def play_random(sides, seed=0):
    """Random allowed actions. Returns the result, and (runs, view, choice) of steps."""
    rng, steps = np.random.default_rng(seed), []

    def policy(view):
        mask = allowed(view)
        return np.where(mask, rng.random(mask.shape), -1).argmax(axis=1)

    return play(sides, policy, rng, steps=steps), steps


def test_the_rules_of_the_runner():
    assert len(ACTIONS) == 44
    many, foes = draw_sides(np.random.default_rng(5), 3000)
    result, steps = play_random(many)
    assert (result.money <= 0.5 + 1e-9).all() and (result.minutes <= 60 + 1e-9).all()
    tests = has(TEST) | has(READ)
    writes = has(WRITE) | has(SHORT) | has(FULL)
    assert not (tests & writes).any()
    for _, view, choice in steps:
        mask, (*_, calls) = allowed(view), use(view)
        assert mask[np.arange(len(choice)), choice].all()
        assert not mask[~view.has_program][:, tests].any()
        assert not mask[~view.bug.any(axis=1)][:, has(SHORT) | has(FULL)].any()
        assert not mask[~view.bug[:, 1:].any(axis=1)][:, has(FULL)].any()
        assert not mask[view.slow][:, has(PREPARE, QWEN)].any()
        assert not mask[view.inputs][:, has(PREPARE, GEMMA)].any()
        # The call limits of the jobs must fit, not only the calls that they use.
        both = ACTIONS.index((REST, TEST, TEST))
        assert not mask[view.calls_left < 16, both].any()
        assert (calls[mask] <= 80).all()
    # One model alone never gets a worker.
    _, steps = play_random(foes)
    workers = ~(has(REST, GEMMA) & has(REST, QWEN))
    workers[STOP] = False
    assert not any(workers[choice].any() for *_, choice in steps)


def test_one_full_loop_fits_in_the_calls():
    view = first_view(copies(pick(draw_sides(np.random.default_rng(0), 1)[0], 0), 1))
    jobs = [(WRITE, PREPARE, PREPARE), (REST, TEST, TEST), (FULL, REST, REST)]
    calls = [sum(CAPS[KIND[job]] for job in a if job != REST) for a in jobs]
    assert sum(calls) + calls[1] == view.calls_left[0] == 80
    view.has_program[:], view.bug[0, GEMMA], view.calls_left[:] = True, 1, calls[1]
    both = ACTIONS.index(jobs[1])
    assert allowed(view)[0, both]
    view.calls_left[:] -= 1
    assert not allowed(view)[0, both]


def test_submit_is_always_allowed(sides):
    # No program, and only preparations that always fail: it is best to submit nothing.
    side = pick(sides[0], 0)._replace(limit=10.0, steps=1.0, fail=np.ones(2))
    view = first_view(copies(side, 1))
    assert allowed(view)[0, STOP] and allowed(view)[0].sum() == 3
    assert best_plan(side) == 0
    assert routine(BOTH, prepare=True)(view)[0] == STOP


def test_a_routine_keeps_the_money_to_read_the_new_posts(sides):
    side = pick(sides[0], 0)
    cost, read = np.full((3, 4), 0.005), np.zeros((3, 3))
    cost[LEAD, 1], read[LEAD, 1] = 0.010, 0.001
    view = first_view(copies(side._replace(cost=cost, read=read), 1))
    view.has_program[:] = True
    test = ACTIONS.index((REST, TEST, REST))
    for money, choice in ((0.0155, STOP), (0.0165, test)):
        view.money_left[:] = money
        assert routine({GEMMA: TEST}, SHORT)(view)[0] == choice


def test_prices_and_posts(sides):
    # The lead pays for posts of workers only. A worker also reads the first post.
    side = pick(sides[0], 0)
    view = first_view(copies(side, 1))
    view.has_program[:] = True
    view.bug[0] = [1, 1, 0]
    view.none[0] = [0, 0, 1]
    money, minutes, _ = use(view)
    fix = ACTIONS.index((FULL, PREPARE, REST))
    expected = side.cost[LEAD, 1] + 2 * side.read[LEAD, 2] + side.cost[GEMMA, 2]
    assert money[0, fix] == pytest.approx(expected)
    assert minutes[0, fix] == max(side.minutes[LEAD, 1], side.minutes[GEMMA, 2])
    read = ACTIONS.index((REST, REST, READ))
    expected = side.cost[QWEN, 3] + 4 * side.read[QWEN, 2]
    assert money[0, read] == pytest.approx(expected)
    assert objective(1, 0.5, 60) == pytest.approx(0.9)


def test_repeated_verdicts_and_kept_programs(sides):
    # A repeated verdict makes the second test useless.
    side = free(pick(sides[0], 0), steps=20)
    once, _ = average(side, routine({GEMMA: TEST}), repeat=1.0)
    twice, error = average(side, routine({GEMMA: TEST}, clean=2), repeat=1.0, seed=1)
    assert abs(once - twice) < 2 * error
    # Only false alarms, and a right program always survives a fix.
    sure = one_level(side)._replace(
        skill=np.full(3, 0.5), find=np.ones(3), false=np.full(3, 0.5), steps=3
    )
    sure = sure._replace(kinds=np.array([1.0, 0, 0]), repair=np.ones(3))
    lost, _ = average(sure, routine({GEMMA: TEST}), keep=0.0)
    kept, error = average(sure, routine({GEMMA: TEST}), keep=1.0)
    # Right at first (1/2) and quiet or kept, or wrong, found, and right after it.
    assert abs(kept - 0.75) < error
    assert abs(lost - 0.625) < error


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


def test_training_makes_the_rule_better():
    rng = np.random.default_rng(0)
    net = Net(len(ACTIONS), rng)
    gains = list(train(net, rng, 25, runs=2048))
    assert np.mean(gains[-5:]) > gains[0] + 0.05
    assert all(isinstance(p, np.ndarray) for p in net.params)


def test_the_rule_is_saved_and_takes_allowed_actions(tmp_path):
    net = Net(len(ACTIONS), np.random.default_rng(4))
    net.params[-2] *= 100  # strong and different preferences
    save_rule(net, tmp_path / "rule.npz")
    loaded = rule(load_rule(tmp_path / "rule.npz"))
    many, _ = draw_sides(np.random.default_rng(2), 300)
    _, steps = play_random(many)
    for _, view, _ in steps[:6]:
        choice = loaded(view)
        assert allowed(view)[np.arange(len(choice)), choice].all()
        assert (choice == rule(net)(view)).all()
        # One run alone gives the same choice as in a batch.
        assert loaded(View(*(f[:1] for f in view)))[0] == choice[0]
        x = features(view)
        assert x.shape[1] == INPUTS and np.isfinite(x).all() and abs(x).max() < 8


def test_a_limited_rule_leaves_choices_out():
    net = Net(len(ACTIONS), np.random.default_rng(0))
    many, _ = draw_sides(np.random.default_rng(3), 3000)
    steps = []
    gone = has(READ) | has(PREPARE)
    policy = rule(net, lambda view, mask: mask & ~gone)
    result = play(many, policy, np.random.default_rng(0), steps=steps)
    for _, view, choice in steps:
        assert allowed(view)[np.arange(len(choice)), choice].all()
        assert not gone[choice].any()
    assert (result.money <= 0.5 + 1e-9).all()
