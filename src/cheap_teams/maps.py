"""Break-even price ratio: the boundary of the win/lose maps.

The cheap side makes `b` attempts at one stage and the expensive model makes `x`. Take
the smallest `b` that passes at least as often. The cheap side wins if the price ratio
is above `b / x`. At exactly `b / x` it wins only if it passes more often.
"""

from itertools import product

import numpy as np

_SHARES = 20  # a large budget is divided over the models in steps of 1/20
_STEP = 1.03  # step between large budgets


def split_grid(models: int, most: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Budgets up to `most` attempts, their splits, and the first split of each budget.

    Budgets up to 20 attempts have every split.
    """
    steps = int(np.log(most) / np.log(_STEP)) + 1
    budgets = np.unique(
        np.append(np.arange(1, _SHARES + 1), np.geomspace(1, most, steps).astype(int))
    )
    budgets = budgets[budgets <= most]
    splits, starts = [], []
    for budget in budgets:
        units = min(budget, _SHARES)
        parts = [
            (*first, units - sum(first))
            for first in product(range(units + 1), repeat=models - 1)
            if sum(first) <= units
        ]
        starts.append(sum(map(len, splits)))
        # Round the running total, so that every split spends the whole budget.
        totals = np.cumsum(parts, axis=1) * int(budget) // int(units)
        splits.append(np.diff(totals, axis=1, prepend=0))
    return budgets, np.concatenate(splits), np.array(starts)


def least_fail(fails: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Failure chance of the best split within each budget. Splits are on axis 0."""
    best = np.minimum.reduceat(fails, starts, axis=0)
    return np.minimum.accumulate(best, axis=0)


def attempts_needed(budgets: np.ndarray, fails: np.ndarray, target: float) -> float:
    """Smallest budget that fails at most as often as `target`. Infinity if none."""
    # The tolerance counts equal failure chances as a tie.
    enough = fails <= target * (1 + 1e-9)
    return float(budgets[np.argmax(enough)]) if enough.any() else np.inf
