"""Teams that do not share, for comparison with the policies."""

from itertools import combinations

import numpy as np
from scipy.signal import fftconvolve

from cheap_teams.stages import Level, SampledLevel


def no_sharing(level: Level | SampledLevel, stages: int, budget: int) -> np.ndarray:
    """Expected share of stages passed for each budget up to `budget` units of money.

    Each model works alone from its own last solution, and the best model counts. The
    budget is divided over the models before the start, in the best way for the average
    task. Time has no limit.
    """
    if stages < 1 or budget < 0:
        raise ValueError("give at least one stage, and a budget from 0")
    models = range(len(level.costs))
    sizes = [budget // price + 1 for price in level.costs]
    splits = np.indices(sizes)
    # missed[k][n]: chance that no model passes k + 1 stages with the split n. It comes
    # from the chances that all models of a group do, with inclusion and exclusion.
    missed = np.ones((stages, *sizes))
    for size in range(1, len(sizes) + 1):
        for group in combinations(models, size):
            shape = [sizes[i] if i in group else 1 for i in models]
            grid = np.indices(shape).reshape(len(sizes), -1).T
            # Chance that the first pass of each model in the group is attempt n.
            first = level.fail(grid).reshape(shape)
            for i in group:
                first = -np.diff(first, axis=i, prepend=0)
                np.moveaxis(first, i, 0)[0] = 0
            crop = tuple(slice(n) for n in shape)
            total = first
            for k in range(stages):
                if k:
                    total = fftconvolve(total, first)[crop]
                passed = total
                for i in group:
                    passed = passed.cumsum(axis=i)
                missed[k] += (-1) ** size * passed
    share = 1 - missed.mean(axis=0)
    cost = np.tensordot(level.costs, splits, axes=1)
    best = [share[cost == money].max(initial=0) for money in range(budget + 1)]
    return np.maximum.accumulate(best)
