"""Plays many runs at once, each with its own side. The model is in docs/method.md.

A batch of sides is one `Side` whose fields have one more axis in front, for the runs.
"""

from typing import NamedTuple

import numpy as np

from cheap_teams.lead import (
    EXPLAIN,
    GEMMA,
    LEAD,
    NO_BUG,
    QWEN,
    REPORT,
    RIGHT,
    TEAM_ACTIONS,
    Side,
    alarm_chances,
    more_odds,
    price,
)

SUBMIT = TEAM_ACTIONS.index(("submit",))
IS_WRITE = np.array([a[0] == "write" for a in TEAM_ACTIONS])
IS_TEST = np.array([a[0] == "test" for a in TEAM_ACTIONS])
# Dollars for 1M input and output tokens (docs/roadmap.md#models).
TEAM_PRICES = np.array([[0.098, 0.294], [0.075, 0.225], [0.03, 0.13]])
GPT_PRICES = np.array([2.0, 10.0])
# `price` is linear in the costs, so its values for unit costs give all prices.
_UNIT = np.array(
    [
        [price(Side(*[None] * 7, e[:3], e[3:], 0, 0), a) for a in TEAM_ACTIONS]
        for e in np.eye(6)
    ]
)


class View(NamedTuple):
    """What the lead can see. Counts are for the current program."""

    money_left: np.ndarray
    money: np.ndarray
    rounds_left: np.ndarray
    has_program: np.ndarray
    programs: np.ndarray
    no_bug: np.ndarray  # [run, model]
    bug: np.ndarray  # [run, model]
    last: np.ndarray  # NO_BUG, REPORT or EXPLAIN
    past_bugs: np.ndarray  # reported bugs on earlier programs
    cost: np.ndarray  # [run, model]
    read: np.ndarray  # [run, format]


def costs(prices, tokens):
    """Money for one action with 5K input tokens and `tokens` output tokens."""
    return (prices[..., 0] * 5e3 + prices[..., 1] * tokens) / 1e6


def draw_sides(rng, count, rounds=(3, 20), least_money=0.5) -> tuple[Side, Side]:
    """Random teams and their GPT opponents, from the ranges in the design.

    Factors are uniform on a log scale, and `find` starts at `false` if that is above
    0.1. The first model of GPT is GPT. Its two "workers" are copies that nobody uses.
    """

    def uniform(low, high, *shape):
        return rng.uniform(low, high, (count, *shape))

    def factor(low, high, *shape):
        return np.exp(uniform(np.log(low), np.log(high), *shape))

    def repair():
        report = factor(1, 3)
        return np.stack([np.ones(count), report, report * factor(0.7, 2.5)], axis=1)

    lead = uniform([0.5, 0.1, 0.0], [0.95, 0.6, 0.2], 3)
    workers = more_odds(lead[:, None], factor(0.05, 0.7, 2, 1))
    read = np.stack([np.zeros(count), np.full(count, 1e3), uniform(1e3, 6e3)], axis=1)
    false, own_false = uniform(0, 0.3, 3), uniform(0, 0.3, 1)
    team = Side(
        weights=rng.dirichlet(np.ones(3), count),
        skill=np.concatenate([lead[:, None], workers], axis=1),
        find=uniform(np.maximum(0.1, false), 0.8, 3),
        false=false,
        kinds=rng.dirichlet(np.ones(3), count),
        repair=repair(),
        partial=uniform([0.2, 0.1, 0.0], [0.7, 0.5, 0.3], 3),
        cost=costs(TEAM_PRICES, uniform(3e3, 20e3, 3)),
        read=read * TEAM_PRICES[LEAD, 0] / 1e6,
        money=factor(least_money, 0.5),
        rounds=rng.integers(rounds[0], rounds[1], count, endpoint=True),
    )
    blind = uniform(0, 1)
    find = uniform(np.maximum(0.1, own_false), 0.8, 1)
    gpt = team._replace(
        skill=np.repeat(more_odds(lead, factor(0.7, 5, 1))[:, None], 3, axis=1),
        find=np.repeat(find, 3, axis=1),
        false=np.repeat(own_false, 3, axis=1),
        kinds=np.stack([1 - blind, np.zeros(count), blind], axis=1),
        repair=repair(),
        cost=np.repeat(costs(GPT_PRICES, uniform(3e3, 20e3, 1)), 3, axis=1),
    )
    return team, gpt


def pick(sides, rows):
    """Some rows of a batch, or one plain `Side` if `rows` is one number."""
    return type(sides)(*(field[rows] for field in sides))


def alone(side: Side) -> Side:
    """One plain `Side` without its workers."""
    return side._replace(
        skill=side.skill[:1],
        find=side.find[:1],
        false=side.false[:1],
        cost=side.cost[:1],
    )


def prices(cost, read):
    """`price` of every action: two tables [run, action]."""
    each = np.concatenate([cost, read], axis=1)
    return each @ _UNIT[..., 0], each @ _UNIT[..., 1]


def allowed(view: View):
    """[run, action]: what money and rounds can pay. A test needs a round after it,
    because a test without a new program has no value (L3)."""
    always, extra = prices(view.cost, view.read)
    paid = always + extra <= view.money_left[:, None] + 1e-9
    rounds, ready = view.rounds_left[:, None], view.has_program[:, None]
    mask = paid & np.where(IS_TEST, ready & (rounds > 1), rounds > 0)
    mask[:, SUBMIT] = view.has_program | ~mask[:, IS_WRITE].any(axis=1)
    return mask


def routine(test=None, clean=1):
    """The lead writes, `test` checks each program `clean` times, and the lead writes
    again after a reported bug. Without a test, the first program is submitted."""

    def choose(view):
        new = ~view.has_program | (view.last != NO_BUG)
        if test is None:
            other = SUBMIT
        else:
            enough = view.no_bug.sum(axis=1) >= clean * len(test[1])
            other = np.where(enough, SUBMIT, TEAM_ACTIONS.index(test))
        choice = np.where(new, TEAM_ACTIONS.index(("write", LEAD)), other)
        return np.where(allowed(view)[np.arange(len(new)), choice], choice, SUBMIT)

    return choose


OWN_TEST = ("test", (LEAD,), REPORT)
ROUTINES = {
    "write and submit": routine(),
    "lead tests": routine(OWN_TEST),
    "workers test, R": routine(("test", (GEMMA, QWEN), REPORT)),
    "workers test, F": routine(("test", (GEMMA, QWEN), EXPLAIN)),
    "workers test twice, F": routine(("test", (GEMMA, QWEN), EXPLAIN), clean=2),
    "workers test 3 times, F": routine(("test", (GEMMA, QWEN), EXPLAIN), clean=3),
}
GPT_ROUTINES = {
    "write and submit": routine(),
    "own test": routine(OWN_TEST),
    "own test twice": routine(OWN_TEST, clean=2),
}


def play(sides: Side, policy, rng, repeat=False, keep=0.0, steps=None):
    """Plays one run for each side. Returns the scores and the money spent.

    `policy` maps a `View` of the active runs to indices of TEAM_ACTIONS.
    Two switches break the model. With `repeat`, a tester repeats its first verdict on
    the same program. `keep` is the chance that a rewrite after a false alarm keeps a
    right program right. `steps` collects (runs, view, choice) for training.
    """
    count = len(sides.money)
    every = np.arange(count)
    z = (rng.random((count, 1)) > sides.weights.cumsum(axis=1)[:, :2]).sum(axis=1)
    x = np.zeros(count, int)
    first = np.full((count, 3), -1)
    alarm = alarm_chances(sides.find, sides.false)
    chance = more_odds(sides.skill[every, :, z][..., None], sides.repair[:, None])
    always, extra = prices(sides.cost, sides.read)
    score = np.zeros(count)
    view = View(
        money_left=sides.money.copy(),
        money=sides.money,
        rounds_left=sides.rounds.copy(),
        has_program=np.zeros(count, bool),
        programs=np.zeros(count, int),
        no_bug=np.zeros((count, 3), int),
        bug=np.zeros((count, 3), int),
        last=np.full(count, NO_BUG),
        past_bugs=np.zeros(count, int),
        cost=sides.cost,
        read=sides.read,
    )
    runs = every
    while len(runs):
        seen = pick(view, runs)
        choice = policy(seen)
        if steps is not None:
            steps.append((runs, seen, choice))
        end = runs[choice == SUBMIT]
        points = np.where(x[end] == RIGHT, 1.0, sides.partial[end, z[end]])
        score[end] = points * view.has_program[end]
        for index, action in enumerate(TEAM_ACTIONS[:SUBMIT]):
            r = runs[choice == index]
            spent = always[r, index]
            if action[0] == "write":
                right = rng.random(len(r)) < chance[r, action[1], view.last[r]]
                false_alarm = (x[r] == RIGHT) & (view.last[r] != NO_BUG)
                right |= false_alarm & (rng.random(len(r)) < keep)
                shares = sides.kinds[r].cumsum(axis=1)[:, :2]
                kind = 1 + (rng.random((len(r), 1)) > shares).sum(axis=1)
                x[r] = np.where(right, RIGHT, kind)
                view.past_bugs[r] += view.bug[r].sum(axis=1)
                view.bug[r] = view.no_bug[r] = 0
                view.last[r] = NO_BUG
                view.has_program[r] = True
                view.programs[r] += 1
                first[r] = -1
            else:
                found = np.zeros(len(r), bool)
                for i in action[1]:
                    bug = rng.random(len(r)) < alarm[r, i, x[r]]
                    if repeat:
                        bug = np.where(first[r, i] < 0, bug, first[r, i] == 1)
                        first[r, i] = bug
                    view.bug[r, i] += bug
                    view.no_bug[r, i] += ~bug
                    found |= bug
                view.last[r] = np.where(found, action[2], view.last[r])
                spent = spent + extra[r, index] * found
            view.money_left[r] -= spent
            view.rounds_left[r] -= 1
        runs = runs[choice != SUBMIT]
    return score, sides.money - view.money_left
