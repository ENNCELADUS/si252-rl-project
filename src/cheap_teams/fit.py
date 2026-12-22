"""Fit skills and overlap on repeated attempts, as defined in docs/method.md.

Each model has `passes` out of `attempts` on every problem, and problems are in the same
order for all models.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, expit, gammaln, logit, ndtr, xlog1py, xlogy

from cheap_teams.one_stage import WEIGHTS, log_fail_nodes, quantile

LAWS = {
    "constant": ("p",),
    "able or never": ("p", "able"),
    "beta": ("alpha", "beta"),
    "beta and never": ("alpha", "beta", "able"),
}


@dataclass(frozen=True)
class Skill:
    """A law of pass chances over problems. A share `1 - able` never passes."""

    law: str
    params: dict[str, float]

    def log_chance(self, passes, attempts):
        """Log chance of one exact order of `passes` and failures in `attempts`."""
        k, n = np.broadcast_arrays(np.asarray(passes), np.asarray(attempts))
        p = self.params
        if "alpha" in p:
            a, b = p["alpha"], p["beta"]
            value = betaln(a + k, b + n - k) - betaln(a, b)
        else:
            value = xlogy(k, p["p"]) + xlog1py(n - k, -p["p"])
        if "able" not in p:
            return value
        never = np.where(k == 0, np.log1p(-p["able"]), -np.inf)
        return np.logaddexp(np.log(p["able"]) + value, never)

    def pass_chance(self, attempts):
        """Chance that at least one of `attempts` passes on a new problem."""
        return -np.expm1(self.log_chance(0, attempts))


def fit_skill(law: str, passes, attempts) -> Skill:
    """Maximum likelihood fit of one law."""
    passes, attempts = np.broadcast_arrays(np.asarray(passes), np.asarray(attempts))
    if not (np.all(passes >= 0) and np.all(passes <= attempts)):
        raise ValueError("passes must be between 0 and attempts")
    if passes.sum() in (0, attempts.sum()):
        raise ValueError("a fit needs at least one pass and one failure")
    names = LAWS[law]
    # Problems with the same counts have the same likelihood, so count them once.
    (k, n), problems = np.unique(
        np.stack([passes.ravel(), attempts.ravel()]), axis=1, return_counts=True
    )

    def skill(x):
        values = [
            float(np.exp(v) if name in ("alpha", "beta") else expit(v))
            for name, v in zip(names, x, strict=True)
        ]
        return Skill(law, dict(zip(names, values, strict=True)))

    def loss(x):
        return -(problems * skill(x).log_chance(k, n)).sum()

    rate = passes.sum() / attempts.sum()
    solved = np.clip(np.mean(passes > 0), 0.02, 0.98)
    # Few passes can give several local optima. A large alpha is close to one constant
    # chance.
    results = []
    for alpha in (0.03, 0.3, 30) if "alpha" in names else (None,):
        start = {
            "p": logit(rate if law == "constant" else min(0.98, rate / solved)),
            "able": logit(solved),
        }
        if alpha:
            start["alpha"] = np.log(alpha)
            start["beta"] = np.log(alpha * (1 - rate) / rate)
        # The box keeps the search away from overflow. A fit may end on it when the
        # best law is a limit, such as one constant chance.
        x = np.clip([start[name] for name in names], -12, 12)
        bounds = [(-12, 12)] * len(names)
        results.append(minimize(loss, x, method="L-BFGS-B", bounds=bounds))
    return skill(min(results, key=lambda result: result.fun).x)


def fail_share(passes, attempts, n) -> np.ndarray:
    """For each problem, the unbiased chance that `n` of its attempts all fail."""
    k, total = np.asarray(passes, dtype=float), np.asarray(attempts, dtype=float)
    if np.any(n > total):
        raise ValueError("n must not be larger than the recorded attempts")
    failures = total - k
    with np.errstate(invalid="ignore"):
        log = (
            gammaln(failures + 1)
            - gammaln(np.maximum(failures - n, 0) + 1)
            - gammaln(total + 1)
            + gammaln(total - n + 1)
        )
    return np.where(failures >= n, np.exp(log), 0.0)


def measured_overlap(passes: Sequence, attempts, n: int) -> float:
    """`rho` that explains the joint failures at `n` attempts for each model.

    It uses the measured pass chances and no Beta law, so it needs many attempts per
    problem. Full overlap is the case in which the problems have the same order of
    difficulty for all models.
    """
    shares = np.array([fail_share(k, attempts, n) for k in passes])
    independent = shares.mean(axis=1).prod()
    full = np.sort(shares, axis=1).prod(axis=0).mean()
    if full - independent < 1e-12:
        return np.nan
    return float((shares.prod(axis=0).mean() - independent) / (full - independent))


def _count_table(attempts: int, log_fail: np.ndarray) -> np.ndarray:
    """Chance of one exact order with k passes, for each k (row) and node (column)."""
    k = np.arange(attempts + 1)[:, None]
    p = -np.expm1(log_fail)
    return np.exp(xlogy(k, p) + (attempts - k) * log_fail)


def fit_overlap(
    skills: Sequence[Skill], passes: Sequence, attempts: int
) -> tuple[float, float]:
    """Maximum likelihood `rho` for two models with Beta skills, and its log likelihood.

    The skills stay fixed, so fit them first on the same attempts. If the overlap law is
    not exact, this value can differ from `measured_overlap`.
    """
    a, b = skills
    tables = [
        _count_table(attempts, log_fail_nodes(s.params["alpha"], s.params["beta"]))
        for s in skills
    ]
    shared = ((tables[0] * WEIGHTS) @ tables[1].T)[passes[0], passes[1]]
    independent = np.exp(
        a.log_chance(passes[0], attempts) + b.log_chance(passes[1], attempts)
    )

    def loss(rho):
        return -np.log(rho * shared + (1 - rho) * independent).sum()

    return _best_on_unit_interval(loss)


def able_fail_parts(able: Sequence[dict], splits) -> tuple[np.ndarray, np.ndarray]:
    """Failure chance of splits without and with full overlap, for able-or-never skills.

    `able` has the parameters `p` and `able` of each model.
    """
    share = np.array([a["able"] for a in able])
    misses = (1 - np.array([a["p"] for a in able])) ** np.asarray(splits)
    independent = (1 - share + share * misses).prod(axis=1)
    # With full overlap, a model is able at every stage at which a model with a smaller
    # share is able.
    order = np.argsort(-share)
    edges = np.append(share[order], 0)
    together = np.cumprod(misses[:, order], axis=1)
    return independent, 1 - edges[0] + together @ (edges[:-1] - edges[1:])


# Nodes of the Gaussian law: z is the difficulty of a problem in standard units.
# shortcut: too coarse if alpha and beta are both below about 0.03. Then add nodes.
_Z = np.linspace(-8, 8, 801)


def _gaussian_weights(r: float) -> np.ndarray:
    """Joint weights of two standard normal values with correlation `r`."""
    s = np.sqrt(1 - r * r)
    first = np.exp(-(_Z**2) / 2)
    second = np.exp(-((_Z[None, :] - r * _Z[:, None]) ** 2) / (2 * s * s))
    return first[:, None] / first.sum() * second / second.sum(axis=1, keepdims=True)


def _gaussian_log_fail(skill: Skill) -> np.ndarray:
    a, b = skill.params["alpha"], skill.params["beta"]
    p, q = quantile(a, b, ndtr(_Z)), quantile(b, a, ndtr(-_Z))
    q = np.maximum(q, np.finfo(float).tiny)
    return np.where(p < 0.5, np.log1p(-np.minimum(p, 0.5)), np.log(q))


def fit_gaussian_overlap(
    skills: Sequence[Skill], passes: Sequence, attempts: int
) -> tuple[float, float]:
    """The same for the correlation of a Gaussian copula, the alternative law."""
    tables = [_count_table(attempts, _gaussian_log_fail(s)) for s in skills]

    def loss(r):
        joint = tables[0] @ _gaussian_weights(r) @ tables[1].T
        return -np.log(joint[passes[0], passes[1]]).sum()

    return _best_on_unit_interval(loss, 0.99)


def gaussian_fail_team(skills: Sequence[Skill], n: int, r: float) -> float:
    """Chance that `n` attempts of each of two models all fail under that copula."""
    a, b = (np.exp(n * _gaussian_log_fail(s)) for s in skills)
    return float(a @ _gaussian_weights(r) @ b)


def _best_on_unit_interval(loss, upper: float = 1.0) -> tuple[float, float]:
    inside = minimize_scalar(loss, bounds=(0, upper), method="bounded").x
    best = min((0.0, inside, upper), key=loss)
    return float(best), float(-loss(best))
