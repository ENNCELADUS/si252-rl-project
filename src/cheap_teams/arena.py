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
    A,
    B,
    C,
    Side,
    alarm_chances,
    more_odds,
    price,
)

D = 4  # a bug kind outside the model, see `play`
HEIGHT = np.array([0, 0, 0.5, 1, 0])  # partial score of each kind, before scaling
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
    again after a reported bug. It tests only if a new program can still be paid.
    Without a test, the first program is submitted."""

    def choose(view):
        new = ~view.has_program | (view.last != NO_BUG)
        if test is None:
            other = SUBMIT
        else:
            index = TEAM_ACTIONS.index(test)
            always, extra = prices(view.cost, view.read)
            after = view.money_left - always[:, index] - extra[:, index]
            enough = view.no_bug.sum(axis=1) >= clean * len(test[1])
            enough |= after < view.cost[:, LEAD] - 1e-9
            other = np.where(enough, SUBMIT, index)
        choice = np.where(new, TEAM_ACTIONS.index(("write", LEAD)), other)
        return np.where(allowed(view)[np.arange(len(new)), choice], choice, SUBMIT)

    return choose


OWN = ("test", (LEAD,), REPORT)
BOTH = ("test", (GEMMA, QWEN), EXPLAIN)
# One model alone: the lead without its workers, or GPT.
ALONE_ROUTINES = {
    "write and submit": routine(),
    "own test": routine(OWN),
    "own test twice": routine(OWN, clean=2),
    "own test to the end": routine(OWN, clean=np.inf),
}
WORKER_ROUTINES = {
    "workers test, R": routine(("test", (GEMMA, QWEN), REPORT)),
    "workers test, F": routine(BOTH),
    "workers test twice, F": routine(BOTH, clean=2),
    "workers test 3 times, F": routine(BOTH, clean=3),
    "workers test to the end, F": routine(BOTH, clean=np.inf),
}


def play(
    sides: Side,
    policy,
    rng,
    steps=None,
    repeat=0.0,
    keep=0.0,
    only_true=False,
    subtle=0,
    lead_only=0.0,
):
    """Plays one run for each side. Returns the scores, the money and the rounds used.

    `policy` maps a `View` of the active runs to indices of TEAM_ACTIONS.
    `steps` collects (runs, view, choice) for training. The other switches change the
    world, and the policy does not know it:
    - `repeat`: chance that a tester repeats its first verdict on the same program.
    - `keep`: chance that a rewrite after a false alarm keeps a right program right.
    - `only_true`: a report helps the repair only if its tester can find the bug.
    - `subtle`: with 1, the partial score rises from bug kind A to B to C, and with -1
      it falls. The mean over the kinds stays the same.
    - `lead_only`: share of the A bugs that only the lead can find.
    """
    count = len(sides.money)
    every = np.arange(count)
    z = (rng.random((count, 1)) > sides.weights.cumsum(axis=1)[:, :2]).sum(axis=1)
    x = np.zeros(count, int)
    first = np.full((count, 3), -1)
    alarm = alarm_chances(sides.find, sides.false)
    # One more kind D, that only the lead can find.
    only_lead = sides.false.copy()
    only_lead[:, LEAD] = sides.find[:, LEAD]
    alarm = np.concatenate([alarm, only_lead[..., None]], axis=2)
    true_report = np.zeros(count, bool)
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
        partial = sides.partial[end, z[end]]
        if subtle:
            mean = sides.kinds[end] @ HEIGHT[A : C + 1]
            room = np.minimum(partial, 1 - partial)
            partial = partial + subtle * room * (HEIGHT[x[end]] - mean)
        points = np.where(x[end] == RIGHT, 1.0, partial)
        score[end] = points * view.has_program[end]
        for index, action in enumerate(TEAM_ACTIONS[:SUBMIT]):
            r = runs[choice == index]
            if not len(r):
                continue
            spent = always[r, index]
            if action[0] == "write":
                last = view.last[r]
                if only_true:
                    last = np.where(true_report[r], last, NO_BUG)
                right = rng.random(len(r)) < chance[r, action[1], last]
                false_alarm = (x[r] == RIGHT) & (view.last[r] != NO_BUG)
                right |= false_alarm & (rng.random(len(r)) < keep)
                shares = sides.kinds[r].cumsum(axis=1)[:, :2]
                kind = 1 + (rng.random((len(r), 1)) > shares).sum(axis=1)
                if lead_only:
                    hidden = (kind == A) & (rng.random(len(r)) < lead_only)
                    kind = np.where(hidden, D, kind)
                x[r] = np.where(right, RIGHT, kind)
                view.past_bugs[r] += view.bug[r].sum(axis=1)
                view.bug[r] = view.no_bug[r] = 0
                view.last[r] = NO_BUG
                view.has_program[r] = True
                view.programs[r] += 1
                first[r] = -1
            else:
                found, true = np.zeros(len(r), bool), np.zeros(len(r), bool)
                for i in action[1]:
                    bug = rng.random(len(r)) < alarm[r, i, x[r]]
                    if repeat:
                        old = first[r, i]
                        same = (old >= 0) & (rng.random(len(r)) < repeat)
                        bug = np.where(same, old == 1, bug)
                        first[r, i] = np.where(old < 0, bug, old)
                    view.bug[r, i] += bug
                    view.no_bug[r, i] += ~bug
                    found |= bug
                    if only_true:
                        true |= bug & np.isin(x[r], (A, D) if i == LEAD else (A, B))
                view.last[r] = np.where(found, action[2], view.last[r])
                true_report[r] = np.where(found, true, true_report[r])
                spent = spent + extra[r, index] * found
            view.money_left[r] -= spent
            view.rounds_left[r] -= 1
        runs = runs[choice != SUBMIT]
    return score, sides.money - view.money_left, sides.rounds - view.rounds_left
