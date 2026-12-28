"""Checks T1 to T4 of docs/swe/theory.md against small simulations."""

import heapq
from itertools import product

import numpy as np
import pytest

from cheap_teams.swe_rules import (
    best_posts,
    breadth_gain,
    compact_gain,
    compact_threshold,
    depth_chance,
    gate_threshold,
    longest_time,
    message_gain,
    veto_bound,
    workers_needed,
)

RUNS = 400_000


def bugs_found(rng, right, find, false):
    return rng.random(right.shape) < np.where(right, false, find)


@pytest.mark.parametrize("children", [2, 4])
def test_t1_the_gate_pays_exactly_above_the_threshold(children):
    broken, repair, wait, after, find, false = 0.5, 1.0, 0.3, 0.2, 0.7, 0.1
    limit = gate_threshold(children, broken, repair, wait, after, find, false)
    assert 0.1 < limit < 0.9
    for wrong in (limit - 0.1, limit + 0.1):
        rng = np.random.default_rng(1)
        report = bugs_found(rng, rng.random(RUNS) >= wrong, find, false)
        blind = report * rng.binomial(children, broken, RUNS) * repair
        gain = blind - wait - after * report
        assert abs(gain.mean()) > 4 * gain.std() / np.sqrt(RUNS)
        assert (gain.mean() > 0) == (wrong > limit)


def test_t1_direction_and_ends():
    def limit(**changes):
        values = dict(children=4, broken=0.5, repair=1, wait=0.5, wait_after=0)
        return gate_threshold(**(values | changes), find=0.7, false=0.1)

    for name, more in (("children", 8), ("broken", 0.9), ("repair", 2)):
        assert limit(**{name: more}) < limit()
    assert limit(wait=0) < 0  # with enough slack, always wait
    assert limit(children=1, wait_after=0.5) == np.inf  # never wait


def test_t2_best_number_of_posts():
    for detail, overload in product((0.2, 0.5, 0.9), (0.02, 0.1, 0.5)):
        posts = np.arange(200)
        best = message_gain(posts, detail, overload).argmax()
        assert best_posts(detail, overload) == best


def test_t2_more_posts_than_the_limit_are_worse_than_none():
    most, price = 3.0, 0.25  # T2 only needs that no gain is above `most`
    posts = np.arange(1, 40)
    for detail in (0.1, 0.5, 0.99):
        net = most * message_gain(posts, detail, 0.0) - price * posts
        assert (net[posts > most / price] < 0).all()
    assert 3 * message_gain(1, 0.5, 0.0) - price > 0


@pytest.mark.parametrize("jobs", [1, 2, 5])
def test_t2_compact_pays_exactly_above_the_threshold(jobs):
    base, reset, price, read, growth = 4.0, 12.0, 0.5, 0.1, 2.0
    limit = compact_threshold(base, reset, jobs, price, read)

    def paid(length):
        return sum(price * (length + j * growth) for j in range(jobs))

    def saved(length):
        return paid(length) - (reset + read * length + paid(base))

    assert saved(limit) == pytest.approx(0)
    assert saved(limit - 1) < 0 < saved(limit + 1)
    for length in (limit - 1, limit, limit + 1):
        gain = compact_gain(length, base, reset, jobs, price, read)
        assert gain == pytest.approx(saved(length))


def test_t2_compact_never_pays_if_reading_costs_more_than_it_saves():
    assert compact_threshold(4000, 0.4, 1, 1e-6, 2e-6) == np.inf
    assert compact_threshold(4000, 0.4, 2, 1e-6, 2e-6) == np.inf  # equal prices
    assert compact_gain(128_000, 4000, 0.4, 1, 1e-6, 2e-6) < 0


def play_breadth(rng, skill, find, false, drafts, family):
    """Right or not, for parallel drafts. Any draft counts if all have a report."""
    right = rng.random((RUNS, drafts)) < skill
    together = rng.random(RUNS) < family
    right[together] = right[together, :1]
    clean = ~bugs_found(rng, right, find, false)
    return right[np.arange(RUNS), clean.argmax(axis=1)]


def play_depth(rng, skill, again, find, false, programs):
    """Right or not, and the number of programs."""
    right, count = rng.random(RUNS) < skill, np.ones(RUNS, int)
    going = np.ones(RUNS, bool)
    for _ in range(programs - 1):
        going &= bugs_found(rng, right, find, false)
        right = np.where(going, rng.random(RUNS) < again, right)
        count += going
    return right, count


@pytest.mark.parametrize("again, family", [(0.4, 0.0), (0.55, 0.3), (0.2, 1.0)])
def test_t3_gain_matches_the_simulation(again, family):
    skill, find, false, drafts, value = 0.4, 0.6, 0.2, 4, 5.0
    slack, minute, draft, test = 6.0, 0.1, (3.0, 0.05), (2.0, 0.02)
    fix = 0.7 * draft[0], 0.5 * draft[1]
    rng = np.random.default_rng(2)
    wide = play_breadth(rng, skill, find, false, drafts, family)
    deep, n = play_depth(rng, skill, again, find, false, drafts)
    tests = np.minimum(n, drafts - 1)
    minutes = draft[0] + (n - 1) * fix[0] + tests * test[0]
    late = np.maximum(minutes - slack, 0)
    paid = minute * late + draft[1] + (n - 1) * fix[1] + tests * test[1]
    paid_wide = minute * max(5.0 - slack, 0) + drafts * (draft[1] + test[1])
    gain = value * (wide * 1.0 - deep) + paid - paid_wide
    chances = skill, again, find, false, drafts, family
    formula = breadth_gain(*chances, value, slack, minute, draft, fix, test)
    assert abs(gain.mean() - formula) < 4 * gain.std() / np.sqrt(RUNS)


def test_t3_a_fix_that_costs_less_than_a_draft_changes_the_choice():
    draft, fix, test = (
        (7.7 * m, 0.012 * p) for m, p in ((1, 1), (0.7, 0.5), (0.6, 0.4))
    )

    def gain(again):
        chances = 0.5, 0.51, 0.35, 0.2, 2, 0.35
        return breadth_gain(*chances, 100 / 13, 0, 5 / 60, draft, again, test)

    assert gain(fix) < 0 < gain(draft)


def test_t3_depth_is_never_worse_in_quality():
    grid = product((0.1, 0.4, 0.8), (0.3, 0.6, 0.95), (0.0, 0.1, 0.3), (2, 3, 5))
    for skill, find, false, k in grid:
        chances = [
            depth_chance(skill, b, find, false, k) for b in np.linspace(0, 1, 21)
        ]
        assert (np.diff(chances) >= -1e-12).all()
        assert depth_chance(skill, skill, find, false, k) >= skill - 1e-12


def test_t3_the_ratio_of_find_and_false_is_not_enough():
    chances = [depth_chance(0.4, 0.4, t, t / 3, 4) for t in (0.3, 0.6, 0.9)]
    assert np.round(chances, 2).tolist() == [0.46, 0.56, 0.70]


def busy_dispatch(minutes, parents, workers):
    """Starts each possible job as soon as a worker is free. Returns the end."""
    done, started, running, now = set(), set(), [], 0.0
    while len(done) < len(minutes):
        for job in range(len(minutes)):
            ready = job not in started and done.issuperset(parents[job])
            if ready and len(running) < workers:
                heapq.heappush(running, (now + minutes[job], job))
                started.add(job)
        now, job = heapq.heappop(running)
        done.add(job)
    return now


def test_t4_time_limit_of_a_busy_dispatcher():
    rng = np.random.default_rng(3)
    for _ in range(500):
        jobs, workers = rng.integers(5, 17), rng.integers(1, 21)
        minutes = rng.lognormal(0, 0.7, jobs)
        parents = [np.flatnonzero(rng.random(v) < 0.25) for v in range(jobs)]
        ends = np.zeros(jobs)
        for v in range(jobs):
            ends[v] = minutes[v] + max(ends[parents[v]], default=0)
        limit = longest_time(minutes.sum(), ends.max(), workers)
        assert busy_dispatch(minutes, parents, workers) <= limit + 1e-9


def test_t4_smallest_team_that_is_in_time():
    for modules, layers, slower in ((16, 4, 0.5), (12, 3, 0.4), (10, 5, 2.0)):
        needed = workers_needed(modules, layers, slower)
        for workers in range(1, 41):
            in_time = longest_time(modules, layers, workers) <= slower * modules + 1e-12
            assert in_time == (workers >= needed - 1e-12)
    assert workers_needed(16, 4, 0.25) == np.inf


def test_t4_a_veto_by_everybody_collapses():
    rng, false, silent, rounds = np.random.default_rng(4), 0.2, 0.4, 8
    passed = []
    for workers in (3, 10, 20):
        alarms = rng.random((40_000, rounds, workers)) < (1 - silent) * false
        passed.append((~alarms.any(axis=2)).any(axis=1).mean())
        assert passed[-1] <= veto_bound(false, silent, workers, rounds) + 0.01
    assert passed[0] > 0.99 and passed[2] < 0.5
    assert veto_bound(0.2, 0.4, 100, 8) < 1e-4


def test_a_chain_needs_one_worker_if_the_strong_model_is_not_faster():
    assert workers_needed(10, 10, 1) == 1
    assert workers_needed(10, 10, 2) == 1
    assert workers_needed(10, 10, 0.5) == np.inf
