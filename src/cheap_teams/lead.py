"""A team that writes, prepares, tests and submits, when nobody sees the score.

Symbols and L1-L6 are defined in docs/oi/theory.md. The planner, the simulator and the
real runner all use ACTIONS, `use` and `allowed`, so they have the same rules.
"""

from itertools import product
from typing import NamedTuple

import numpy as np

LEAD, GEMMA, QWEN = MODELS = range(3)
RIGHT, A, B, C = range(4)
# Jobs. SHORT and FULL are a fix after the lead reads the posts about its program.
REST, WRITE, SHORT, FULL = "rest", "write", "fix, short posts", "fix, full posts"
PREPARE, TEST, READ, SUBMIT = "prepare", "test", "test and read", "submit"
WRITES = (WRITE, SHORT, FULL)
# Kinds of work, for the costs and for the call limits of one job.
WRITING, FIXING, PREPARING, TESTING = range(4)
KIND = {WRITE: WRITING, SHORT: FIXING, FULL: FIXING, PREPARE: PREPARING}
KIND |= {TEST: TESTING, READ: TESTING}
CAPS = np.array([20, 8, 10, 8])
MONEY, MINUTES, CALLS = 0.50, 60, 80  # limits of one run
PRICE = 0.05  # the full money costs 5 points, and so does the full time
# One action is a job for each model. Nobody tests while the lead changes the program.
_WORK = (REST, PREPARE, TEST, READ)
ACTIONS = tuple(
    jobs
    for jobs in product((REST, *WRITES, TEST), _WORK, _WORK)
    if set(jobs) != {REST} and not (jobs[0] in WRITES and {TEST, READ} & {*jobs[1:]})
) + ((SUBMIT,) * 3,)
STOP = len(ACTIONS) - 1


def has(job, model=None):
    """[action]: does this model, or any model, do this job?"""
    rows = [a if model is None else a[model : model + 1] for a in ACTIONS]
    return np.array([job in row for row in rows])


_KINDS = np.array(
    [[[KIND.get(job) == k for k in range(4)] for job in a] for a in ACTIONS], float
)
_NEEDS_CAPS = _KINDS.sum(axis=1) @ CAPS
_IS = {job: has(job) for job in (*WRITES, PREPARE, TEST, READ)}
_TESTS = _IS[TEST] | _IS[READ]
_MAKES_SLOW, _MAKES_INPUTS = has(PREPARE, QWEN), has(PREPARE, GEMMA)
_LEAD_ONLY = has(REST, GEMMA) & has(REST, QWEN)
# The same jobs without the preparations.
_LESS = [tuple(REST if job == PREPARE else job for job in a) for a in ACTIONS]
_READS = np.stack([has(READ, m) for m in MODELS], axis=1).astype(float)
# What an action pays: the jobs, short and full posts for the lead, posts for a reader.
_FLAT = _KINDS.reshape(len(ACTIONS), -1).T
_PAID = np.vstack([_FLAT, _IS[SHORT], _IS[FULL], _READS.T])
# [model, action]: the column of its job in a flat [model, kind] table, 12 for a rest.
_COLUMN = np.array(
    [[4 * m + KIND.get(a[m], 12 - 4 * m) for a in ACTIONS] for m in MODELS]
)


class Side(NamedTuple):
    """The values of one side. `z` is the difficulty: easy, medium, hard.

    A batch of sides has one more axis in front of each field.
    """

    weights: np.ndarray  # [z]: chance of each difficulty
    skill: np.ndarray  # [z]: a, chance that a new program is right
    missing: np.ndarray  # [z]: n, chance that a write gives no program
    find: np.ndarray  # [model]: t, chance to report a bug that the model can find
    false: np.ndarray  # [model]: phi, chance of a false alarm
    silent: np.ndarray  # [model]: nu, chance of no verdict
    kinds: np.ndarray  # shares of the bug kinds A, B, C
    repair: np.ndarray  # odds factor for the next program: 1, g_R, g_F
    kit: np.ndarray  # odds factor of a test with the slow program, and with inputs
    reading: np.ndarray  # m_F, odds factor of a test after reading
    copy: np.ndarray  # rho, chance that a reader copies the view of the lead
    fail: np.ndarray  # chance that a preparation fails: slow program, inputs
    partial: np.ndarray  # [z]: score of a wrong program
    slow: np.ndarray  # [z]: score of the slow program
    cost: np.ndarray  # [model, kind]: money for one job
    read: np.ndarray  # [model, level]: money to read one post: 0, short, full
    minutes: np.ndarray  # [model, kind]
    calls: np.ndarray  # [model, kind]
    money: float = MONEY
    time: float = MINUTES
    limit: float = CALLS
    steps: float = CALLS  # only for short runs in the simulation
    team: bool = True  # False: the lead has no workers and no call limit for a job


class View(NamedTuple):
    """What the controller sees, for a batch of runs. Counts are for this program."""

    money_left: np.ndarray
    minutes_left: np.ndarray
    calls_left: np.ndarray
    steps_left: np.ndarray
    has_program: np.ndarray
    programs: np.ndarray
    slow: np.ndarray  # is there a slow program?
    inputs: np.ndarray  # are there input generators?
    bug: np.ndarray  # [run, model]: verdicts
    no_bug: np.ndarray
    none: np.ndarray
    past_bugs: np.ndarray  # reported bugs on earlier programs
    cost: np.ndarray
    read: np.ndarray
    minutes: np.ndarray
    calls: np.ndarray
    team: np.ndarray


def first_view(sides: Side) -> View:
    """The start of a run, for a batch of sides."""
    n = len(sides.money)

    def zeros(*shape, kind=int):
        return np.zeros((n, *shape), kind)

    return View(
        money_left=np.array(sides.money, float),
        minutes_left=np.array(sides.time, float),
        calls_left=np.array(sides.limit, float),
        steps_left=np.array(sides.steps, float),
        has_program=zeros(kind=bool),
        programs=zeros(),
        slow=zeros(kind=bool),
        inputs=zeros(kind=bool),
        bug=zeros(3),
        no_bug=zeros(3),
        none=zeros(3),
        past_bugs=zeros(),
        cost=sides.cost,
        read=sides.read,
        minutes=sides.minutes,
        calls=sides.calls,
        team=np.array(sides.team, bool),
    )


def use(view: View):
    """[run, action] tables: money, minutes and calls that each action uses."""
    posts = view.bug + view.no_bug + view.none
    others = posts[:, GEMMA:].sum(axis=1)  # the lead does not pay for its own posts
    every = 1 + posts.sum(axis=1)  # a worker also reads the post of the writer
    n = len(others)
    paid = [view.cost.reshape(n, -1), others[:, None] * view.read[:, LEAD, 1:]]
    money = np.hstack([*paid, every[:, None] * view.read[:, :, 2]]) @ _PAID
    times = np.hstack([view.minutes.reshape(n, -1), np.zeros((n, 1))])
    minutes = times.take(_COLUMN[LEAD], axis=1)
    for model in (GEMMA, QWEN):
        np.maximum(minutes, times.take(_COLUMN[model], axis=1), out=minutes)
    return money, minutes, view.calls.reshape(n, -1) @ _FLAT


def allowed(view: View, used=None) -> np.ndarray:
    """[run, action]: what the rules and the budgets allow."""
    money, minutes, calls = used or use(view)
    program, team = view.has_program[:, None], view.team[:, None]
    calls = np.where(team, _NEEDS_CAPS, calls)
    mask = (money <= view.money_left[:, None] + 1e-9) & (view.steps_left[:, None] > 0)
    mask &= minutes <= view.minutes_left[:, None] + 1e-9
    mask &= calls <= view.calls_left[:, None] + 1e-9
    mask &= program | ~(_TESTS | _IS[SHORT] | _IS[FULL])
    mask &= view.bug.any(axis=1)[:, None] | ~_IS[SHORT]
    mask &= view.bug[:, GEMMA:].any(axis=1)[:, None] | ~_IS[FULL]
    mask &= ~(view.slow[:, None] & _MAKES_SLOW)
    mask &= ~(view.inputs[:, None] & _MAKES_INPUTS)
    mask &= team | _LEAD_ONLY
    mask[:, STOP] = True  # without any program, this gives 0 points
    return mask


def more_odds(chance, factor):
    return chance * factor / (1 - chance + chance * factor)


def alarm_chances(find, false):
    """[..., model, x]: chance that a model reports a bug, for each program state.
    This is the simple case of L1 to L4: no prepared files and no reading."""
    find, false = np.asarray(find), np.asarray(false)
    table = np.stack([false, find, find, false], axis=-1)
    table[..., LEAD, B] = false[..., LEAD]
    return table


def alarms(sides: Side, slow, inputs):
    """[..., model, reads, x]: chance that a verdict is "bug"."""
    false = sides.false
    factor = np.where(slow, sides.kit[..., 0], 1) * np.where(
        inputs, sides.kit[..., 1], 1
    )
    find = np.maximum(more_odds(sides.find, factor[..., None]), false)
    better = more_odds(find, sides.reading[..., None])
    better = np.maximum(better, false)
    copied = sides.copy[..., None]
    plain = np.stack([false, find, find, false], axis=-1)
    # The lead finds the bugs of kind B only with the slow program of a worker.
    plain[..., LEAD, B] = np.where(slow, find[..., LEAD], false[..., LEAD])
    reads = np.stack(
        [false, better, (1 - copied) * better + copied * false, false], axis=-1
    )
    return np.stack([plain, reads], axis=-2)


def best_plan(side: Side, actions=ACTIONS, lead_finds_b=False) -> float:
    """The highest objective of any policy that knows the values of `side`.

    `actions` can leave out some of the actions. With `lead_finds_b`, the lead finds the
    bugs of kind B as well as those of kind A. Nothing changes for the workers.
    shortcut: exact for at most 4 steps, each extra step takes about 40 times longer.
    """
    score = np.column_stack([np.ones(3), *[side.partial] * 3])
    chance = more_odds(side.skill[None], np.asarray(side.repair)[:, None])
    left_out = np.array([a not in actions for a in ACTIONS])
    kits = {
        (s, g): alarms(Side(*map(np.asarray, side)), s, g)
        for s, g in product((False, True), repeat=2)
    }
    if lead_finds_b:
        for table in kits.values():
            table[LEAD, :, B] = table[LEAD, :, A]
    useless = _IS[PREPARE] & [set(a) == {REST} or a in actions for a in _LESS]
    one = {f: np.asarray(getattr(side, f))[None] for f in ("cost", "read", "minutes")}
    one |= {"calls": side.calls[None], "team": np.array([side.team])}

    def value(table, seen, budget):
        """`table` [n, z, x] has the chance of each history, so values add up."""
        program, slow, inputs, own_bug, bug, own, posts = seen
        if program:
            best = (table * score).sum(axis=(1, 2))
        else:
            best = table[:, :, 0] @ side.slow * slow
        money, minutes, calls, steps = budget
        if steps <= 0:
            return best
        view = View(
            *(np.array([v]) for v in budget),
            has_program=np.array([program]),
            programs=np.array([0]),
            slow=np.array([slow]),
            inputs=np.array([inputs]),
            bug=np.array([[own_bug, bug, 0]]),
            no_bug=np.array([[own - own_bug, posts - bug, 0]]),
            none=np.zeros((1, 3)),
            past_bugs=np.array([0]),
            **one,
        )
        used = use(view)
        mask = allowed(view, used)[0] & ~left_out
        if program:  # these cannot change the last program any more
            if steps < 3:
                mask &= ~useless
            if steps < 2:
                mask &= ~_TESTS
        mass = table.sum(axis=(1, 2))
        for index in np.flatnonzero(mask[:STOP]):
            jobs = ACTIONS[index]
            spent = [float(part[0, index]) for part in used]
            rest = (money - spent[0], minutes - spent[1], calls - spent[2], steps - 1)
            # Results of the lead's program or of the tests: [(table, seen)].
            results = [(table, seen)]
            if jobs[LEAD] in WRITES:
                z = table.sum(axis=2)
                level = WRITES.index(jobs[LEAD])
                came = z * (1 - side.missing)
                new = np.empty_like(table)
                new[:, :, RIGHT] = came * chance[level]
                new[:, :, 1:] = (came * (1 - chance[level]))[..., None] * side.kinds
                results = [
                    (table * side.missing[:, None], seen),
                    (new, (True, slow, inputs, False, False, 0, 0)),
                ]
            for model in MODELS:
                if jobs[model] not in (TEST, READ):
                    continue
                q = kits[slow, inputs][model, int(jobs[model] == READ)]
                nu, split = side.silent[model], []
                for old, (p, s, g, lead_bug, some, n, m) in results:
                    n, m = n + (model == LEAD), m + (model != LEAD)
                    same = (p, s, g, lead_bug, some, n, m)
                    found = (
                        p,
                        s,
                        g,
                        lead_bug or model == LEAD,
                        some or model > 0,
                        n,
                        m,
                    )
                    split.append((old * nu, same))
                    split.append((old * ((1 - nu) * (1 - q)), same))
                    split.append((old * ((1 - nu) * q), found))
                results = split
            for model, which in ((QWEN, 0), (GEMMA, 1)):
                if jobs[model] == PREPARE:
                    f, split = side.fail[which], []
                    for old, now in results:
                        done = list(now)
                        done[1 + which] = True
                        split += [(old * f, now), (old * (1 - f), tuple(done))]
                    results = split
            groups = {}
            for new, now in results:
                groups.setdefault(now, []).append(new)
            total = -PRICE * (spent[0] / MONEY + spent[1] / MINUTES) * mass
            for now, tables in groups.items():
                values = value(np.concatenate(tables), now, rest)
                total = total + values.reshape(len(tables), -1).sum(axis=0)
            best = np.maximum(best, total)
        return best

    start = np.zeros((1, 3, 4))
    start[0, :, 0] = side.weights
    seen = (False, False, False, False, False, 0, 0)
    budget = (side.money, side.time, side.limit, side.steps)
    return float(value(start, seen, budget)[0])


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
    return skill / (skill + (1 - skill) * blind) if skill else 0.0


def test_pays(weights, right, bug_right, bug_wrong, again, partial) -> bool:
    """L3: is it better to test and rewrite after a reported bug than to submit?"""
    lost = weights * right * bug_right
    found = weights * (1 - right) * bug_wrong
    gain = (1 - partial) * ((lost + found) * again - lost)
    return bool(gain.sum() > 0)


def reading_gain(shares, find, better, copy, false) -> float:
    """L6: how much more often a tester that reads reports a bug in a wrong program.
    `shares` are the present chances of the kinds A and B for a wrong program."""
    a, b = shares
    return (a + b) * (better - find) - b * copy * (better - false)
