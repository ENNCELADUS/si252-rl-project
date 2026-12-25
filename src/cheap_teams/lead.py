"""A lead that writes, asks for tests and submits, when nobody sees the score.

Symbols and L1-L5 are defined in docs/method.md.
"""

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


def best_plan(side: Side, actions=None) -> float:
    """The highest expected score of any policy that knows the values of `side`.

    `actions` can leave out some of the actions of the side.
    shortcut: 6 rounds take about 0.1 seconds, and each extra round about 13 times more.
    """
    alarm = alarm_chances(side.find, side.false)
    # [writer, last report, z]
    chance = more_odds(side.skill[:, None], side.repair[None, :, None])
    tests, writes = [], []
    for action in actions or side.actions:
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
            tests.append((action[1], results, action[2], always, extra))
    dearest = max([c for _, c in writes] + [a + e for *_, a, e in tests], default=0)
    score = np.column_stack([np.ones(len(side.partial)), *[side.partial] * 3])

    def value(table, last, money, rounds):
        # One row per history. Split large batches before expanding the next round.
        n = len(table)
        batch = 512
        if n > batch and rounds > 1:
            parts = []
            for i in range(0, n, batch):
                rows = slice(i, i + batch)
                parts.append(value(table[rows], last[rows], money[rows], rounds))
            return np.concatenate(parts)

        written = rounds < side.rounds
        best = (table * score).sum(axis=(1, 2)) if written else np.zeros(n)
        z = table.sum(axis=2)
        children, reports, budgets, choices = [], [], [], []

        def add(new, report, paid):
            children.append(new.round(10))
            reports.append(np.broadcast_to(report, n))
            # Money that cannot run out no longer limits choices.
            left = (money - paid).round(9)
            left[left >= dearest * (rounds - 1)] = np.inf
            budgets.append(left)
            return len(children) - 1

        for writer, cost in writes:
            allowed = cost <= money + 1e-9
            if not allowed.any():
                continue
            p = z * chance[writer, last]
            new = np.empty_like(table)
            new[:, :, RIGHT] = p
            new[:, :, 1:] = (z - p)[..., None] * side.kinds
            if rounds == 1:
                points = (new.round(10) * score).sum(axis=(1, 2))
                np.maximum(best, points, out=best, where=allowed)
            else:
                choices.append((allowed, [(add(new, NO_BUG, cost), 1.0)]))

        # A last-round test cannot change the submitted program (L3).
        available = tests if written and rounds > 1 else ()
        # A quiet test has the same price and belief for both report formats.
        quiet = {}
        for testers, results, form, always, extra in available:
            allowed = always + extra <= money + 1e-9
            if not allowed.any():
                continue
            outcomes = []
            for likelihood, bug in results:
                if not bug and testers in quiet:
                    outcomes.append(quiet[testers])
                    continue
                joint = table * likelihood
                p = joint.sum(axis=(1, 2))
                p[p <= 1e-9] = 0
                if not p.any():
                    continue
                joint /= np.where(p, p, 1)[:, None, None]
                paid = always + extra if bug else always
                index = add(joint, form if bug else last, paid)
                outcomes.append((index, p))
                if not bug:
                    quiet[testers] = (index, p)
            choices.append((allowed, outcomes))

        # Solve all children together, then average outcomes within each action.
        if children:
            future = value(
                np.concatenate(children),
                np.concatenate(reports),
                np.concatenate(budgets),
                rounds - 1,
            ).reshape(-1, n)
            for allowed, outcomes in choices:
                total = sum(p * future[i] for i, p in outcomes)
                np.maximum(best, total, out=best, where=allowed)
        return best

    if side.rounds <= 0:
        return 0.0
    start = np.zeros((1, len(side.weights), 4))
    start[0, :, RIGHT] = side.weights.round(10)
    money = np.array([side.money], dtype=float)
    return float(value(start, np.array([NO_BUG]), money, side.rounds)[0])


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
