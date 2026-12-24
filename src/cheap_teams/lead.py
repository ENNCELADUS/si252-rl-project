"""A lead that writes, asks for tests and submits, when nobody sees the score.

Symbols and L1-L5 are defined in docs/method.md.
"""

from functools import cache
from itertools import product
from typing import NamedTuple

import numpy as np

LEAD, GEMMA, QWEN = range(3)
RIGHT, A, B, C = range(4)
NO_BUG, REPORT, EXPLAIN = range(3)  # what the lead knows when it writes again
# One action per round: ("write", model), ("test", testers, format) or ("submit",).
WORKER_SETS = ((GEMMA,), (QWEN,), (GEMMA, QWEN))
TEAM_ACTIONS = (
    *(("write", i) for i in range(3)),
    ("test", (LEAD,), REPORT),
    *(("test", s, f) for s in WORKER_SETS for f in (REPORT, EXPLAIN)),
    ("submit",),
)
ALONE_ACTIONS = (("write", LEAD), ("test", (LEAD,), REPORT), ("submit",))


class Side(NamedTuple):
    """The values of one side. `z` is the difficulty: easy, medium, hard."""

    weights: np.ndarray  # chance of each z
    skill: np.ndarray  # [model, z]: chance that a new program is right
    find: np.ndarray  # [model]: t, chance to report a bug that the model can find
    false: np.ndarray  # [model]: phi, chance of a false alarm
    kinds: np.ndarray  # shares of the bug kinds A, B, C
    repair: np.ndarray  # odds factor for the next program: 1, g_R, g_F
    partial: np.ndarray  # [z]: score of a wrong program
    cost: np.ndarray  # [model]: money for one action
    read: np.ndarray  # money to read one report: 0, h_R, h_F
    money: float
    rounds: int

    @property
    def actions(self):
        return TEAM_ACTIONS if len(self.find) > 1 else ALONE_ACTIONS


def more_odds(chance, factor):
    return chance * factor / (1 - chance + chance * factor)


def alarm_chances(find, false):
    """[..., model, x]: chance that a model reports a bug, for each program state."""
    find, false = np.asarray(find), np.asarray(false)
    table = np.stack([false, find, find, false], axis=-1)
    table[..., LEAD, B] = false[..., LEAD]
    return table


def price(side: Side, action) -> tuple[float, float]:
    """Money that is always paid, and money that is paid only after a reported bug."""
    if action[0] == "write":
        return side.cost[action[1]], 0.0
    if action[0] == "submit":
        return 0.0, 0.0
    _, testers, form = action
    if testers == (LEAD,):  # the lead does not pay to read its own test
        return side.cost[LEAD], 0.0
    always = side.cost[list(testers)].sum() + len(testers) * side.read[REPORT]
    extra = len(testers) * (side.read[form] - side.read[REPORT])
    return float(always), float(extra)


def best_plan(side: Side, digits: int = 2) -> float:
    """The highest expected score of any policy that knows the values of `side`.

    shortcut: at each new program, the belief about z is rounded to `digits`. Time
    grows fast with the rounds, so use at most 8. Check with one more digit.
    """
    alarm = alarm_chances(side.find, side.false)
    # [writer, last report, z]
    chance = more_odds(side.skill[:, None], side.repair[None, :, None])
    tests, writes = [], []
    for action in side.actions:
        always, extra = price(side, action)
        if action[0] == "write":
            writes.append((action[1], always))
        elif action[0] == "test":
            results = []
            for bugs in product((0, 1), repeat=len(action[1])):
                rows = [
                    alarm[i] if bug else 1 - alarm[i]
                    for i, bug in zip(action[1], bugs, strict=True)
                ]
                results.append((np.prod(rows, axis=0), any(bugs)))
            tests.append((results, action[2], always, extra))
    dearest = max([c for _, c in writes] + [a + e for *_, a, e in tests])
    score = np.column_stack([np.ones(len(side.partial)), *[side.partial] * 3])

    def key(belief):
        # Five digits only join equal beliefs that were reached in another order.
        return tuple(np.round(belief, 5).ravel().tolist())

    @cache
    def value(belief, written, last, money, rounds):
        table = np.array(belief).reshape(-1, 4)
        best = float((table * score).sum()) if written else 0.0
        if rounds == 0:
            return best
        z = table.sum(axis=1)

        def after(new, last, paid):
            left = round(money - paid, 9)
            # Money that cannot run out does not matter, so these states are equal.
            left = np.inf if left >= dearest * (rounds - 1) else left
            return value(key(new), True, last, left, rounds - 1)

        z = np.round(z, digits)
        z /= z.sum()
        for writer, cost in writes:
            if cost <= money + 1e-9:
                p = z * chance[writer, last]
                new = np.column_stack([p, np.outer(z - p, side.kinds)])
                best = max(best, after(new, NO_BUG, cost))
        # A test in the last round cannot change the program (L3).
        if written and rounds > 1:
            for results, form, always, extra in tests:
                if always + extra > money + 1e-9:
                    continue
                total = 0.0
                for likelihood, bug in results:
                    joint = table * likelihood
                    p = joint.sum()
                    if p > 1e-9:
                        paid = always + (extra if bug else 0.0)
                        total += p * after(joint / p, form if bug else last, paid)
                best = max(best, total)
        return best

    start = np.column_stack([side.weights, np.zeros((len(side.weights), 3))])
    return value(key(start), False, NO_BUG, side.money, side.rounds)


def loop_chance(skill, again, kinds, find, false, testers, programs) -> float:
    """L1 for one difficulty: test each program once with `testers`, submit the first
    without a reported bug, and submit program number `programs` without a test."""
    quiet = np.prod(1 - alarm_chances(find, false)[list(testers)], axis=0)
    total, going = 0.0, 1.0
    for n in range(programs - 1):
        p = again if n else skill
        total += going * p * quiet[RIGHT]
        going *= 1 - p * quiet[RIGHT] - (1 - p) * (np.asarray(kinds) @ quiet[1:])
    return float(total + going * (again if programs > 1 else skill))


def ceiling(skill, blind):
    """L2: no policy passes more often when nobody sees the score."""
    return skill / (skill + (1 - skill) * blind)


def test_pays(weights, right, bug_right, bug_wrong, again, partial) -> bool:
    """L3: is it better to test and rewrite after a reported bug than to submit?"""
    lost = weights * right * bug_right
    found = weights * (1 - right) * bug_wrong
    gain = (1 - partial) * ((lost + found) * again - lost)
    return bool(gain.sum() > 0)
