"""The formulas T1 to T4 of docs/swe/theory.md. All prices are in points."""

import numpy as np

from cheap_teams.lead import loop_chance


def gate_threshold(children, broken, repair, wait, wait_after, find, false):
    """T1: wait for the test of a module if it is wrong with a chance above this.

    `wait` is the price of the wait for the verdict, and `wait_after` the price of the
    longer wait after a reported bug."""
    saved = children * broken * repair - wait_after
    return (wait / saved - false) / (find - false) if saved > 0 else np.inf


def message_gain(posts, detail, overload):
    """T2: gain of a fix from its posts, as a share of the largest possible gain."""
    return (1 - (1 - detail) ** posts) * np.exp(-overload * posts)


def best_posts(detail, overload) -> int:
    """T2: the best number of posts if reading is free."""
    rate = -np.log(1 - detail)
    low = int(np.log(1 + rate / overload) / rate)
    return max((low, low + 1), key=lambda m: message_gain(m, detail, overload))


def compact_threshold(base, reset, jobs, price, read) -> float:
    """T2: compact a longer context, if `jobs` more jobs each pay `price` per token.

    A compact of a context of length L costs `reset + read * L`. Infinite if it never
    pays."""
    saved = jobs * price - read
    return (jobs * price * base + reset) / saved if saved > 0 else np.inf


def compact_gain(length, base, reset, jobs, price, read):
    """T2: points that a compact saves now. Above 0 exactly above the threshold."""
    return jobs * price * (length - base) - reset - read * length


def depth_chance(skill, again, find, false, programs) -> float:
    """T3: Q, the chance of L1 for one tester that can find each bug."""
    return loop_chance(skill, again, [1, 0, 0], [find] * 3, [false] * 3, (1,), programs)


def breadth_gain(
    skill, again, find, false, drafts, family, value, slack, minute, draft, fix, test
) -> float:
    """T3: points of `drafts` parallel drafts minus those of one draft and its fixes.

    `draft`, `fix` and `test` are (minutes, price) of one job. `minute` is the price of
    a minute after the slack of the critical path."""
    wide = family * skill + (1 - family) * depth_chance(
        skill, skill, find, false, drafts
    )
    deep = depth_chance(skill, again, find, false, drafts)

    def alarm(chance):
        return chance * false + (1 - chance) * find

    # Chance that depth writes at least n programs, for n = 1 to `drafts`.
    reached = [1.0] + [alarm(skill) * alarm(again) ** (n - 1) for n in range(1, drafts)]
    ends = -np.diff([*reached, 0.0])
    n = np.arange(1, drafts + 1)
    tests = np.minimum(n, drafts - 1)  # nobody tests the last program
    # The first program of depth is a draft, and the next ones are fixes.
    minutes = draft[0] + (n - 1) * fix[0] + tests * test[0]
    late = np.maximum(minutes - slack, 0)
    late_wide = max(draft[0] + test[0] - slack, 0)
    paid = ends @ (minute * late + draft[1] + (n - 1) * fix[1] + tests * test[1])
    paid_wide = minute * late_wide + drafts * (draft[1] + test[1])
    return float(value * (wide - deep) + paid - paid_wide)


def longest_time(work, path, workers):
    """T4: a dispatcher that keeps free workers busy never needs more minutes."""
    return work / workers + (1 - 1 / workers) * path


def workers_needed(modules, layers, slower) -> float:
    """T4: the team size that is in time, if the strong model needs `slower` times the
    minutes of a cheap worker for a module. Infinite if no size is enough."""
    if modules == layers:  # a chain has no parallel work
        return 1 if slower >= 1 else np.inf
    left = slower * modules - layers
    return (modules - layers) / left if left > 0 else np.inf


def veto_bound(false, silent, workers, rounds):
    """T4: the highest chance that a right program ever passes a test by everybody."""
    return np.minimum(1, rounds * (1 - (1 - silent) * false) ** workers)
