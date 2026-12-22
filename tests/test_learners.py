"""Tests for the learners: random teams, PSRL, the vectorized simulator and PPO."""

import numpy as np
import pytest

from cheap_teams.arena import NEW_TASK, NEW_TEAM, SAME_TASK, Arena, Rules, allowed
from cheap_teams.policies import EqualTurns, ExactPlanner
from cheap_teams.ppo import Net, PpoPolicy, adapt, advantages, play, train
from cheap_teams.psrl import Posterior, log_likelihood, psrl
from cheap_teams.random_teams import Team, draw_teams, team_at
from cheap_teams.stages import Problem, evaluate, simulate

RULES = Rules(stages=3, budget=16, rounds=4, sizes=(0, 1, 2, 4))


def problem_of(team, rules=RULES):
    return Problem(
        team.levels(), rules.stages, rules.budget, rules.rounds, None, rules.sizes
    )


def copies(team, count):
    return Team(*(np.repeat(np.asarray(part)[None], count, axis=0) for part in team))


def test_notes_raise_the_mean_and_the_overlap():
    team = draw_teams(np.random.default_rng(0), 3, (500,))
    a, b = team.skills(False)
    c, d = team.skills(True)
    mean, better = a / (a + b), c / (c + d)
    assert better == pytest.approx(np.minimum(mean * team.gain[:, None], 0.98))
    assert np.all((c == a) != team.unstuck[:, None])
    assert np.all((d == b) == team.unstuck[:, None])
    assert np.all((team.overlap(True) >= team.rho) & (team.overlap(True) < 1))


def test_likelihood_agrees_with_simulated_stages():
    rng = np.random.default_rng(1)
    team = draw_teams(rng, 2)
    many = copies(team, 1)
    tried = np.array([2, 3])
    for notes in (False, True):
        level = team.levels()[2 if notes else 1]
        p = np.array([level.draw(rng) for _ in range(20_000)])
        for passes in ([0, 0], [1, 0], [0, 2], [2, 3]):
            won = np.array(passes)
            chance = (p**won * (1 - p) ** (tried - won)).prod(axis=1)
            found = log_likelihood(
                many, np.array([notes]), won[None], (tried - won)[None]
            )
            error = 4 * chance.std() / np.sqrt(len(p)) + 1e-6
            assert np.exp(found[0]) == pytest.approx(chance.mean(), abs=error)


def test_likelihood_of_failures_agrees_with_the_planner():
    """Also for a stage that is very unlikely for the team."""
    team = draw_teams(np.random.default_rng(9), 3, (300,))
    fails = np.array([[3, 0, 1], [0, 16, 2], [12, 3, 0], [1, 1, 1]])
    notes = np.array([True, True, False, False])
    found = log_likelihood(team, notes, np.zeros_like(fails), fails)
    for i in range(0, 300, 10):
        levels = Team(*(part[i] for part in team)).levels()
        exact = [levels[1 + n].fail([f])[0] for n, f in zip(notes, fails, strict=True)]
        assert found[i] == pytest.approx(np.log(exact).sum(), abs=0.02)


def test_posterior_agrees_with_a_weighted_sample_of_the_prior():
    rng = np.random.default_rng(2)
    price, reading = np.array([2, 3]), 1
    problem = problem_of(team_at(np.full(9, 0.7), price, reading))
    posterior = Posterior(price, reading, rng, chains=50)
    for _ in range(8):
        record = []
        simulate(problem, EqualTurns(problem), rng, record)
        posterior.add(record)
    found = []
    for _ in range(12):
        posterior.update(25)
        found.append(posterior.points.mean(axis=0))

    points = rng.random((20_000, 9))
    team = team_at(points, np.tile(price, (len(points), 1)), np.full(len(points), 1))
    counts = posterior.notes, posterior.passes, posterior.fails
    log = np.concatenate(
        [
            log_likelihood(Team(*(part[k : k + 2000] for part in team)), *counts)
            for k in range(0, len(points), 2000)
        ]
    )
    weights = np.exp(log - log.max())
    exact = weights @ points / weights.sum()
    assert np.abs(exact - 0.5).max() > 0.1  # the data say something
    assert np.mean(found[2:], axis=0) == pytest.approx(exact, abs=0.05)


def test_psrl_gives_one_allowed_policy_for_each_task():
    problem = problem_of(draw_teams(np.random.default_rng(3), 3))
    best = ExactPlanner(problem).value(RULES.budget, RULES.rounds)
    policies = psrl(problem, 1, ExactPlanner, 4, np.random.default_rng(0), steps=3)
    scores = [evaluate(problem, policy).passed for policy in policies]
    assert len(scores) == 4
    assert all(0 < score <= best + 1e-6 for score in scores)


def test_network_gradients():
    rng = np.random.default_rng(4)
    net = Net(2, rng, width=5)
    net.params = [p.astype(float) + rng.normal(size=p.shape) / 9 for p in net.params]
    inputs = rng.normal(size=(6, 3, 14)), rng.normal(size=(6, 8))
    up, down = rng.normal(size=(6, 3)), rng.normal(size=(6, 2))

    def loss():
        models, team = net.forward(*inputs)
        return (models * up).sum() + (team * down).sum()

    loss()
    for values, slope in zip(net.params, net.backward(up, down), strict=True):
        place = tuple(rng.integers(n) for n in values.shape)
        old, change = values[place], 1e-5
        values[place] = old + change
        high = loss()
        values[place] = old - change
        low = loss()
        values[place] = old
        assert slope[place] == pytest.approx((high - low) / (2 * change), abs=1e-6)


def test_advantages_stop_at_the_end_of_a_task():
    rewards = np.array([[0.0], [1.0], [0.0], [1.0], [0.0]])
    after = np.array([[SAME_TASK], [NEW_TASK], [SAME_TASK], [NEW_TEAM], [SAME_TASK]])
    values = np.full((6, 1), 0.5)
    found = advantages(rewards, values, after, trace=1.0) + values[:-1]
    assert found[:, 0] == pytest.approx([1.0, 1.0, 1.0, 1.0, 0.5])


def test_arena_and_exact_score_agree_for_a_network():
    """The simulator, its counts of the state and the policy wrapper are the same."""
    rng = np.random.default_rng(5)
    team = draw_teams(rng, 3)
    actor = Net(3, rng)
    actor.params = [p * 30 for p in actor.params]  # choices that are far from uniform
    arena = Arena(RULES, lambda n: copies(team, n), 40_000, 1, rng)
    found = play(actor, arena)[:, 0]
    history = np.zeros((3, 2, 4), int)
    policy = PpoPolicy(actor, RULES, team.price, team.reading, history, 0)
    exact = evaluate(problem_of(team), policy).passed
    assert found.mean() == pytest.approx(exact, abs=4 * found.std() / 200)


def test_adapt_and_the_arena_give_the_same_scores_after_some_tasks():
    rng = np.random.default_rng(8)
    team = draw_teams(rng, 2)
    actor = Net(3, rng)
    actor.params = [p * 30 for p in actor.params]
    arena = Arena(RULES, lambda n: copies(team, n), 20_000, 3, rng)
    third = play(actor, arena)[:, 2].mean()
    problem = problem_of(team)
    scores = [
        evaluate(problem, list(adapt(actor, problem, team.reading, 3, rng))[2]).passed
        for _ in range(150)
    ]
    error = 4 * np.std(scores) / np.sqrt(len(scores)) + 0.01
    assert third == pytest.approx(np.mean(scores), abs=error)


def test_arena_history_counts_every_attempt():
    rng = np.random.default_rng(6)
    arena = Arena(RULES, lambda n: draw_teams(rng, 3, (n,)), 200, 10**9, rng)
    spent = np.zeros((200, 3), int)
    for _ in range(300):
        mask = allowed(arena.view, RULES)
        assert mask.any(axis=1).all()
        choice = np.where(mask, rng.random(mask.shape), -1).argmax(axis=1)
        run = choice == 3
        spent[run] += arena.view.pending[run]
        arena.step(choice)
        assert np.all(arena.view.money >= 0)
    view = arena.view
    counted = view.history + arena.fresh
    assert np.array_equal(counted[..., :2].sum(axis=(2, 3)) + arena.tried, spent)
    assert np.all(counted[..., 3] <= counted[..., 2])


def test_ppo_learns_to_use_the_only_good_model():
    rng = np.random.default_rng(7)
    good = Team(
        np.array([3.0, 0.03]),
        np.array([1.0, 5.0]),
        *map(np.array, (0.7, 1.0, False, 0.0)),
        np.array([2, 2]),
        np.array(0),
    )

    def scores(count):
        """Mean share of stages passed at each of eight tasks in a row."""
        arena = Arena(RULES, lambda n: copies(good, n), count, 8, rng)
        return play(actor, arena).mean(axis=0)

    # Both models look the same at the first task. Only the counts show the good one.
    arena = Arena(RULES, lambda n: copies(good, n), 128, 8, rng)
    actor = Net(3, rng, width=32)
    for _ in train(actor, arena, rng, 25, length=64, batch=1024, rate=3e-3):
        pass
    best = ExactPlanner(problem_of(good)).value(RULES.budget, RULES.rounds)
    found = scores(1000)
    assert found[-1] > best - 0.05
    assert found[0] < found[-1] - 0.03
