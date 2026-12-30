"""Plays many runs at once, each with its own side. The model is in docs/oi/theory.md.

A batch of sides is one `Side` whose fields have one more axis in front, for the runs.
"""

from typing import NamedTuple

import numpy as np

from cheap_teams.lead import (
    ACTIONS,
    CALLS,
    CAPS,
    FIXING,
    FULL,
    GEMMA,
    LEAD,
    MINUTES,
    MODELS,
    MONEY,
    PREPARE,
    PRICE,
    QWEN,
    READ,
    REST,
    RIGHT,
    SHORT,
    STOP,
    TEST,
    WRITE,
    WRITES,
    WRITING,
    Side,
    alarms,
    allowed,
    first_view,
    has,
    more_odds,
    use,
)

# Dollars for 1M tokens, not cached and cached (docs/roadmap.md#models).
INPUT_PRICES = np.array([[0.098, 0.0029], [0.075, 0.0375], [0.03, 0.006]])
# Dollars for one call: 0.5 to 2 times the mean of the first real runs. For GPT,
# an assumption: one full solution costs $0.04 to $0.25. The real mean is $0.18.
CALL_PRICES = np.array([0.00093, 0.00146, 0.00029])
GPT_CALL = (0.004, 0.0125)

_CHANGE = np.array(
    [WRITES.index(a[LEAD]) if a[LEAD] in WRITES else -1 for a in ACTIONS]
)
_TEST = np.stack([has(TEST, m) | has(READ, m) for m in MODELS], axis=1)
_READ = np.stack([has(READ, m) for m in MODELS], axis=1)
_PREPARE = np.stack([has(PREPARE, QWEN), has(PREPARE, GEMMA)], axis=1)


class Result(NamedTuple):
    score: np.ndarray
    money: np.ndarray
    minutes: np.ndarray

    @property
    def objective(self):
        return objective(self.score, self.money, self.minutes)


def objective(score, money, minutes):
    return score - PRICE * (money / MONEY + minutes / MINUTES)


def draw_sides(rng, count, steps=CALLS, talk=(1, 30)) -> tuple[Side, Side]:
    """Random teams and their GPT opponents, from the ranges in the design.

    Factors are uniform on a log scale. `talk` multiplies the price of reading.
    """

    def uniform(low, high, *shape):
        return rng.uniform(low, high, (count, *shape))

    def factor(low, high, *shape):
        return np.exp(uniform(np.log(low), np.log(high), *shape))

    def repair():
        short = factor(1, 3)
        return np.stack([np.ones(count), short, short * factor(0.7, 2.5)], axis=1)

    def tests(false):
        return uniform(np.maximum(0.1, false), 0.8, 3)

    def minutes():
        table = uniform(1, 6, 3, 4)
        table[:, LEAD, WRITING] = uniform(2, 15)
        return table

    skill = uniform([0.5, 0.1, 0.0], [0.95, 0.6, 0.2], 3)
    false, own_false = uniform(0, 0.4, 3), uniform(0, 0.4, 3)
    calls = CAPS * uniform(0.5, 1, 3, 4)
    tokens = np.stack([np.zeros(count), np.full(count, 300), uniform(500, 2e3)], axis=1)
    team = Side(
        weights=rng.dirichlet(np.ones(3), count),
        skill=skill,
        missing=uniform([0, 0, 0.1], [0.05, 0.2, 0.5], 3),
        find=tests(false),
        false=false,
        silent=uniform(0, 0.5, 3),
        kinds=rng.dirichlet(np.ones(3), count),
        repair=repair(),
        kit=factor(1, 4, 2),
        reading=factor(0.7, 2.5),
        copy=uniform(0, 0.6),
        fail=uniform(0, 0.4, 2),
        partial=uniform([0.2, 0.1, 0.0], [0.7, 0.5, 0.3], 3),
        slow=uniform([0.2, 0.1, 0.0], [0.7, 0.5, 0.3], 3),
        cost=(CALL_PRICES * factor(0.5, 2, 3))[..., None] * calls,
        read=read_prices(calls)[..., None] * tokens[:, None] * factor(*talk, 1, 1),
        minutes=minutes(),
        calls=calls,
        money=np.full(count, MONEY),
        time=np.full(count, float(MINUTES)),
        limit=np.full(count, float(CALLS)),
        steps=np.broadcast_to(np.asarray(steps, float), (count,)).copy(),
        team=np.ones(count, bool),
    )
    blind = uniform(0, 1)
    own_calls = CAPS * uniform(0.5, 1, 3, 4)
    gpt = team._replace(
        skill=more_odds(skill, factor(0.7, 5, 1)),
        missing=uniform([0, 0, 0.1], [0.05, 0.2, 0.5], 3),
        find=tests(own_false),
        false=own_false,
        silent=uniform(0, 0.5, 3),
        kinds=np.stack([1 - blind, np.zeros(count), blind], axis=1),
        repair=repair(),
        cost=factor(*GPT_CALL, 1, 1) * own_calls,
        minutes=minutes(),
        calls=own_calls,
        team=np.zeros(count, bool),
    )
    return team, gpt


def read_prices(calls) -> np.ndarray:
    """[..., model]: dollars for one token of a post that a model reads. The first call
    of the job pays the full price, and the others the cached one."""
    jobs = [calls[..., LEAD, FIXING], calls[..., GEMMA, -1], calls[..., QWEN, -1]]
    repeats = np.stack(jobs, axis=-1) - 1
    return (INPUT_PRICES[:, 0] + INPUT_PRICES[:, 1] * repeats) / 1e6


def typical_use() -> dict:
    """Costs, minutes and calls of the jobs in the middle of the ranges."""
    calls = np.tile(CAPS * 0.75, (3, 1))
    return {
        "cost": CALL_PRICES[:, None] * calls,
        "read": read_prices(calls)[:, None] * [0, 300, 1250],
        "minutes": np.array([[8.5, 3.5, 3.5, 3.5]] + [[3.5] * 4] * 2),
        "calls": calls,
    }


def pick(sides, rows):
    """Some rows of a batch, or one plain `Side` if `rows` is one number."""
    return type(sides)(*(field[rows] for field in sides))


def copies(side: Side, count: int) -> Side:
    """A batch with one plain side many times."""
    return Side(*(np.repeat(np.asarray(f)[None], count, axis=0) for f in side))


def alone(sides: Side) -> Side:
    """The lead without its workers. Nobody finds its bugs of kind B then."""
    a, b, c = np.moveaxis(sides.kinds, -1, 0)
    kinds = np.stack([a, 0 * b, b + c], axis=-1)
    return sides._replace(kinds=kinds, team=np.zeros_like(sides.team))


def find_action(jobs) -> int:
    return ACTIONS.index(tuple(jobs))


def routine(testers=(), level=FULL, clean=1, prepare=False):
    """A fixed routine. The lead writes, and the workers can prepare at the same time.
    Then `testers` test each program `clean` times. After a reported bug, the lead
    fixes it with posts of this level. Without one, submit.

    `testers` maps a model to TEST or READ. No test starts if no fix can follow it."""
    testers = dict(testers)
    start = find_action((WRITE, PREPARE, PREPARE) if prepare else (WRITE, REST, REST))
    write = find_action((WRITE, REST, REST))
    test = find_action([testers.get(m, REST) for m in MODELS]) if testers else STOP
    fixes = [find_action((job, REST, REST)) for job in (level, SHORT)]

    def choose(view):
        every = np.arange(len(view.money_left))
        used = use(view)
        mask = allowed(view, used)
        tests = (view.bug + view.no_bug + view.none)[:, list(testers)].min(
            axis=1, initial=1_000
        )
        # Money, minutes and calls for one more fix with short posts after the test.
        lefts = (view.money_left, view.minutes_left, view.calls_left)
        posts = (view.bug + view.no_bug + view.none)[:, GEMMA:].sum(axis=1)
        posts += len(testers.keys() - {LEAD})
        needs = [
            view.cost[:, LEAD, FIXING] + posts * view.read[:, LEAD, 1],
            view.minutes[:, LEAD, FIXING],
            np.where(view.team, CAPS[FIXING], view.calls[:, LEAD, FIXING]),
        ]
        possible = view.steps_left > 1
        for left, table, need in zip(lefts, used, needs, strict=True):
            possible &= left - table[:, test] >= need - 1e-9
        choice = np.where((tests < clean) & possible, test, STOP)
        fix = np.where(mask[:, fixes[0]], *fixes)
        choice = np.where(view.bug.any(axis=1), fix, choice)
        first = np.where(mask[:, start], start, write)
        choice = np.where(view.has_program, choice, first)
        return np.where(mask[every, choice], choice, STOP)

    return choose


BOTH = {GEMMA: TEST, QWEN: TEST}
OWN = {LEAD: TEST}
# One model alone reads its own history, which costs nothing here.
ALONE_ROUTINES = {
    "write and submit": routine(),
    "own test": routine(OWN, SHORT),
    "own test, 2 clean": routine(OWN, SHORT, clean=2),
    "own test, 3 clean": routine(OWN, SHORT, clean=3),
    "own test to the end": routine(OWN, SHORT, clean=1_000),
}
_TESTERS = {
    "both": BOTH,
    "both read": {GEMMA: READ, QWEN: READ},
    "Qwen": {QWEN: TEST},
    "lead": OWN,
    "all": OWN | BOTH,
}
WORKER_ROUTINES = {
    f"{name}, {'full' if level == FULL else 'short'}, {clean} clean": routine(
        testers, level, clean, prepare=True
    )
    for name, testers in _TESTERS.items()
    for level in ((FULL, SHORT) if name != "lead" else (SHORT,))
    for clean in (1, 2, 3)
}

# The fixed routine of the runner. docs/oi/results.md#controllers says why.
FIXED = "both, full, 2 clean"


def play(sides, policy, rng, steps=None, repeat=0.0, keep=0.0) -> Result:
    """Plays one run for each side.

    `policy` maps a `View` of the active runs to indices of ACTIONS. `steps` collects
    (runs, view, choice) for training. The other switches change the world, and the
    policy does not know it:
    - `repeat`: chance that a tester repeats its first verdict on the same program.
    - `keep`: chance that a fix after a false alarm keeps a right program right.
    """
    count = len(sides.money)
    every = np.arange(count)
    z = (rng.random((count, 1)) > sides.weights.cumsum(axis=1)[:, :2]).sum(axis=1)
    x = np.zeros(count, int)
    first = np.full((count, 3), -1)  # the first verdict of each model
    skill, partial = sides.skill[every, z], sides.partial[every, z]
    missing, slow_score = sides.missing[every, z], sides.slow[every, z]
    view = first_view(sides)
    score = np.zeros(count)
    runs = every
    while len(runs):
        seen = pick(view, runs)
        choice = policy(seen)
        if steps is not None:
            steps.append((runs, seen, choice))
        end = runs[choice == STOP]
        points = np.where(x[end] == RIGHT, 1.0, partial[end])
        without = np.where(view.slow[end], slow_score[end], 0.0)
        score[end] = np.where(view.has_program[end], points, without)

        on = choice != STOP
        used = use(seen)
        lefts = (view.money_left, view.minutes_left, view.calls_left)
        for left, table in zip(lefts, used, strict=True):
            left[runs[on]] -= table[on, choice[on]]
        view.steps_left[runs[on]] -= 1
        r, action = runs[on], choice[on]

        # Tests, with the files that existed before this step.
        side = pick(sides, r)
        chance = alarms(side, view.slow[r], view.inputs[r])
        chance = np.take_along_axis(chance, _READ[action][..., None, None] * 1, axis=2)
        chance = np.take_along_axis(chance[:, :, 0], x[r][:, None, None], axis=2)
        bug = rng.random((len(r), 3)) < chance[..., 0]
        quiet = rng.random((len(r), 3)) < side.silent
        if repeat:
            again = (first[r] >= 0) & (rng.random((len(r), 3)) < repeat)
            bug = np.where(again, first[r] == 1, bug)
        test = _TEST[action]
        spoke = test & ~quiet
        first[r] = np.where(spoke & (first[r] < 0), bug, first[r])
        alarm_before = view.bug[r].any(axis=1)
        view.bug[r] += spoke & bug
        view.no_bug[r] += spoke & ~bug
        view.none[r] += test & quiet

        # Preparations.
        done = _PREPARE[action] & (rng.random((len(r), 2)) >= side.fail)
        view.slow[r] |= done[:, 0]
        view.inputs[r] |= done[:, 1]

        # A new program.
        level = _CHANGE[action]
        came = (level >= 0) & (rng.random(len(r)) >= missing[r])
        w, level = r[came], level[came]
        right = rng.random(len(w)) < more_odds(skill[w], sides.repair[w, level])
        if keep:
            kept = (x[w] == RIGHT) & alarm_before[came] & (level > 0)
            right |= kept & (rng.random(len(w)) < keep)
        shares = sides.kinds[w].cumsum(axis=1)[:, :2]
        kind = 1 + (rng.random((len(w), 1)) > shares).sum(axis=1)
        x[w] = np.where(right, RIGHT, kind)
        view.past_bugs[w] += view.bug[w].sum(axis=1)
        for counts in (view.bug, view.no_bug, view.none):
            counts[w] = 0
        first[w] = -1
        view.has_program[w] = True
        view.programs[w] += 1
        runs = r
    return Result(score, sides.money - view.money_left, sides.time - view.minutes_left)
