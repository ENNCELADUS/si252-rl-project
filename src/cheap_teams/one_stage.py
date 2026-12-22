"""One stage of the model in docs/method.md: failure chances, best split, overlap limit.

`S`, `C`, `L` and `rho*` are the symbols of that document. All attempts can run in
parallel, so only money limits them.
"""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import betaincinv, betaln, expit

# Nodes for the integral over U. With U = expit(t) the integrand decays at both ends,
# so the trapezoid rule is accurate. The step resolves alpha down to about 0.01.
_STEP = 0.02
_T = np.arange(-40, 40 + _STEP / 2, _STEP)
_U, _U_REST = expit(_T), expit(-_T)
WEIGHTS = _STEP * _U * _U_REST

_CHUNK = 1000  # splits evaluated at once, to bound memory
# shortcut: rounding in S stays below this up to about 1e5 attempts. For more, use a
# direct series for the ratio of gamma functions.
_TOLERANCE = 1e-9  # relative difference that counts as a tie


@dataclass(frozen=True)
class Model:
    """Pass chance `Beta(alpha, beta)` over stages. `cost` includes reading."""

    alpha: float
    beta: float
    cost: float = 1.0

    def __post_init__(self):
        for name in ("alpha", "beta", "cost"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value}")


def fail_alone(model: Model, n):
    """`S(n)`: chance that `n` attempts of one model all fail."""
    if not np.all(np.asarray(n) >= 0):
        raise ValueError("attempts must not be negative")
    a, b = model.alpha, model.beta
    return np.exp(betaln(a, b + n) - betaln(a, b))


@lru_cache(maxsize=256)
def log_fail_nodes(alpha: float, beta: float) -> np.ndarray:
    """`ln(1 - p(u))` at every node."""
    p = quantile(alpha, beta, _U)
    # Near p = 1, take 1 - p directly from the mirrored Beta to keep its digits.
    q = np.maximum(quantile(beta, alpha, _U_REST), np.finfo(float).tiny)
    result = np.where(p < 0.5, np.log1p(-np.minimum(p, 0.5)), np.log(q))
    if not np.all(np.isfinite(result)):
        raise ArithmeticError(f"no quantiles for Beta({alpha}, {beta})")
    return result


def quantile(alpha: float, beta: float, u: np.ndarray) -> np.ndarray:
    """Beta quantile. SciPy returns NaN for some tiny `u`, so use the limit there."""
    tail = np.exp((np.log(alpha * u) + betaln(alpha, beta)) / alpha)
    return np.where(tail < 1e-12, tail, betaincinv(alpha, beta, u))


def _fail_parts(models: Sequence[Model], splits) -> tuple[np.ndarray, np.ndarray]:
    """Failure chance of each split without overlap and with full overlap (`C`)."""
    splits = np.asarray(splits, dtype=float)
    if splits.shape[1:] != (len(models),):
        raise ValueError("give one number of attempts for each model")
    alone = np.column_stack([fail_alone(m, splits[:, i]) for i, m in enumerate(models)])
    independent = alone.prod(axis=1)
    log_fail = np.stack([log_fail_nodes(m.alpha, m.beta) for m in models])
    shared = np.concatenate(
        [
            np.exp(splits[i : i + _CHUNK] @ log_fail) @ WEIGHTS
            for i in range(0, len(splits), _CHUNK)
        ]
    )
    # With at most one active model, overlap has no effect and S is exact.
    one_active = np.count_nonzero(splits, axis=1) <= 1
    return independent, np.where(one_active, independent, shared)


def fail_team(models: Sequence[Model], attempts: Sequence[float], rho: float) -> float:
    """`L(f)`: chance that all attempts of the team fail. `rho = 1` gives `C(f)`."""
    _check_overlap(rho)
    independent, shared = _fail_parts(models, [attempts])
    return float(rho * shared[0] + (1 - rho) * independent[0])


def best_split(
    models: Sequence[Model], budget: float, rho: float
) -> tuple[tuple[int, ...], float]:
    """Attempts per model with the highest pass chance in `budget`, and that chance."""
    _check_overlap(rho)
    splits = _full_splits(models, budget)
    independent, shared = _fail_parts(models, splits)
    fail = rho * shared + (1 - rho) * independent
    best = int(np.argmin(fail))
    return tuple(int(n) for n in splits[best]), float(1 - fail[best])


def overlap_limit(models: Sequence[Model], expensive: Model, x: int) -> float:
    """`rho*(x)`: with money for `x` expensive attempts, the team wins if `rho < rho*`.

    A win is a strictly higher pass chance. A tie at less money does not count here.
    0 means that the team never wins. Infinity means that it wins even at `rho = 1`.
    """
    if not (math.isfinite(x) and x >= 0 and x == int(x)):
        raise ValueError(f"x must be a whole number of attempts, got {x}")
    target = fail_alone(expensive, x)
    independent, shared = _fail_parts(models, _full_splits(models, x * expensive.cost))
    tie = _TOLERANCE * target
    if np.any(shared < target - tie):
        return math.inf
    wins = independent < target - tie
    if not np.any(wins):
        return 0.0
    limits = (target - independent[wins]) / (shared[wins] - independent[wins])
    return float(min(1.0, limits.max()))


def _check_overlap(rho: float) -> None:
    if not 0 <= rho <= 1:
        raise ValueError(f"rho must be between 0 and 1, got {rho}")


def _full_splits(models: Sequence[Model], budget: float) -> np.ndarray:
    """Every split that leaves too little money for one more attempt of the last model.

    One more attempt never raises the failure chance, so the best split is among them.
    """
    if not models:
        raise ValueError("the team needs at least one model")
    if not (math.isfinite(budget) and budget >= 0):
        raise ValueError(f"budget must be finite and not negative, got {budget}")

    slack = 1e-12 * budget  # for rounding, such as 0.3 / 0.1 < 3

    # shortcut: lists every split, about budget^(K-1) of them. Use a search for K > 3.
    def splits(costs: Sequence[float], money: float) -> Iterator[tuple[int, ...]]:
        most = math.floor((money + slack) / costs[0])
        if len(costs) == 1:
            yield (most,)
            return
        for n in range(most + 1):
            for rest in splits(costs[1:], max(0.0, money - n * costs[0])):
                yield (n, *rest)

    return np.array(list(splits([m.cost for m in models], budget)))
