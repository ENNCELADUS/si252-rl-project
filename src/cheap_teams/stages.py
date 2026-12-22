"""The task with several stages in docs/method.md, its exact scores and a simulator.

A policy has two methods:
- `act(state)` gives the attempts per model in the next round, or None to stop.
- `share(passed, money, rounds)` gives the index in `Problem.levels` for the next stage.
"""

import itertools
import math
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from typing import NamedTuple

import numpy as np

from cheap_teams.one_stage import Model, fail_parts, quantile


@dataclass(frozen=True)
class Level:
    """Skills, overlap and costs of the team at one share level.

    The cost of a model is the money for one attempt, with reading, in whole units.
    """

    models: tuple[Model, ...]
    rho: float

    def __post_init__(self):
        if not self.models:
            raise ValueError("the team needs at least one model")
        if not 0 <= self.rho <= 1:
            raise ValueError(f"rho must be between 0 and 1, got {self.rho}")
        if any(m.cost != int(m.cost) for m in self.models):
            raise ValueError("costs must be whole numbers of the money unit")

    @property
    def costs(self) -> tuple[int, ...]:
        return tuple(int(m.cost) for m in self.models)

    def cost(self, attempts) -> int:
        return sum(int(n) * c for n, c in zip(attempts, self.costs, strict=True))

    def fail(self, splits) -> np.ndarray:
        """`L(f)`: chance that all attempts fail, for each row of `splits`."""
        independent, shared = fail_parts(self.models, splits)
        return self.rho * shared + (1 - self.rho) * independent

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        """Hidden pass chance of each model at one new stage."""
        u = np.full(len(self.models), rng.random())
        if rng.random() >= self.rho:
            u = rng.random(len(self.models))
        return np.array(
            [quantile(m.alpha, m.beta, x) for m, x in zip(self.models, u, strict=True)]
        )


@dataclass(frozen=True, eq=False)
class SampledLevel:
    """A share level with any law of pass chances. An attempt costs `price` units.

    Each stage is a random row of `chances`, with one column for each model. The rows
    can be recorded problems or draws from another law.
    """

    chances: np.ndarray
    price: int = 1

    def __post_init__(self):
        p = self.chances
        if p.ndim != 2 or not p.size or not np.all((p >= 0) & (p <= 1)):
            raise ValueError("chances must be a table of numbers between 0 and 1")
        if self.price != int(self.price) or self.price < 1:
            raise ValueError("price must be a whole number from 1")

    @property
    def costs(self) -> tuple[int, ...]:
        return (self.price,) * self.chances.shape[1]

    def cost(self, attempts) -> int:
        return int(sum(attempts)) * self.price

    def fail(self, splits) -> np.ndarray:
        with np.errstate(divide="ignore"):
            log_fail = np.maximum(np.log1p(-self.chances.astype(float)), -1e9)
        splits = np.asarray(splits, dtype=float)
        return np.array([np.exp(log_fail @ n).mean() for n in splits])

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        return self.chances[rng.integers(len(self.chances))]


class State(NamedTuple):
    passed: int  # stages passed, so the current stage is passed + 1
    level: int  # index in Problem.levels
    failures: tuple[int, ...]  # of each model at this stage
    money: int
    rounds: int


class Outcome(NamedTuple):
    """Result of one task, or the expected result."""

    passed: float  # share of the stages
    finished: float  # 1 if all stages passed
    money: float
    rounds: float


@dataclass(frozen=True)
class Problem:
    """`levels[0]` is stage 1, without reading. The others are the share levels."""

    levels: tuple[Level | SampledLevel, ...]
    stages: int
    budget: int
    rounds: int
    cap: int | None = None  # most attempts of one model at one stage
    sizes: tuple[int, ...] | None = None  # attempts of one model in a round, or all
    price: float = 0.0  # lambda: reward lost for one unit of money

    def __post_init__(self):
        for name, least in (("stages", 1), ("budget", 0), ("rounds", 0)):
            value = getattr(self, name)
            if value != int(value) or value < least:
                raise ValueError(f"{name} must be a whole number from {least}")
        if self.cap is not None and (self.cap != int(self.cap) or self.cap < 1):
            raise ValueError("cap must be a whole number from 1")
        if self.sizes is not None and (0 not in self.sizes or 1 not in self.sizes):
            raise ValueError("sizes must contain 0 and 1")
        if not (math.isfinite(self.price) and self.price >= 0):
            raise ValueError("price must be finite and not negative")
        if not self.levels or (self.stages > 1 and len(self.levels) < 2):
            raise ValueError("give a level for stage 1 and one for the later stages")
        if len({len(level.costs) for level in self.levels}) != 1:
            raise ValueError("all levels need the same models")

    @cached_property
    def limits(self) -> tuple[int, ...]:
        """Most attempts of each model at one stage, from the cap and the budget."""
        costs = zip(*(level.costs for level in self.levels), strict=True)
        most = [int(self.budget // min(c)) for c in costs]
        return tuple(n if self.cap is None else min(n, self.cap) for n in most)

    @cached_property
    def choices(self) -> tuple[tuple[int, ...], ...]:
        """Allowed numbers of attempts of each model in one round, in order."""
        return tuple(
            tuple(k for k in range(n + 1) if self.sizes is None or k in self.sizes)
            for n in self.limits
        )

    @cached_property
    def fail(self) -> tuple[np.ndarray, ...]:
        """`L(f)` of each level, for every `f` in the limits. For small teams only."""
        shape = [n + 1 for n in self.limits]
        splits = np.array(list(itertools.product(*map(range, shape))))
        tables = {level: level.fail(splits).reshape(shape) for level in self.levels}
        return tuple(tables[level] for level in self.levels)

    def with_levels(self, levels) -> "Problem":
        """The same task for a team with other skills."""
        return replace(self, levels=levels)

    def allows(self, state: State, attempts) -> bool:
        return (
            all(n in allowed for n, allowed in zip(attempts, self.choices, strict=True))
            and bool(np.all(np.add(state.failures, attempts) <= self.limits))
            and self.levels[state.level].cost(attempts) <= state.money
        )

    def pass_chance(self, state: State, attempts) -> float:
        """Chance that a round passes the stage, given the failures so far."""
        level = self.levels[state.level]
        after = tuple(f + n for f, n in zip(state.failures, attempts, strict=True))
        return 1 - _fail(level, after) / _fail(level, state.failures)


@lru_cache(maxsize=2**20)
def _fail(level: Level | SampledLevel, failures: tuple[int, ...]) -> float:
    return float(level.fail([failures])[0])


def _start(problem: Problem) -> State:
    failures = (0,) * len(problem.limits)
    return State(0, 0, failures, problem.budget, problem.rounds)


def _choose(problem: Problem, policy, state: State):
    """The checked action of the policy, or None if the task ends here."""
    if state.passed == problem.stages or state.rounds == 0:
        return None
    attempts = policy.act(state)
    if attempts is None:
        return None
    if not any(attempts) or not problem.allows(state, attempts):
        raise ValueError(f"the policy chose {attempts}, not allowed in {state}")
    return attempts


def _after(problem: Problem, policy, state: State, attempts, passes: bool) -> State:
    money = state.money - problem.levels[state.level].cost(attempts)
    rounds = state.rounds - 1
    if not passes:
        failures = tuple(f + n for f, n in zip(state.failures, attempts, strict=True))
        return state._replace(failures=failures, money=money, rounds=rounds)
    passed, level = state.passed + 1, 0
    if passed < problem.stages:
        level = policy.share(passed, money, rounds)
        if not 1 <= level < len(problem.levels):
            raise ValueError(f"the policy chose share level {level}")
    return State(passed, level, (0,) * len(state.failures), money, rounds)


def evaluate(problem: Problem, policy) -> Outcome:
    """Exact expected result of a policy that depends only on the state."""

    @lru_cache(maxsize=None)
    def ahead(state):
        attempts = _choose(problem, policy, state)
        if attempts is None:
            return np.zeros(4)
        chance = problem.pass_chance(state, attempts)
        passed = _after(problem, policy, state, attempts, True)
        failed = _after(problem, policy, state, attempts, False)
        done = passed.passed == problem.stages
        now = np.array([1 / problem.stages, done, 0, 0])
        spent = np.array([0, 0, state.money - failed.money, 1])
        return spent + chance * (now + ahead(passed)) + (1 - chance) * ahead(failed)

    return Outcome(*ahead(_start(problem)).tolist())


def stage_counts(record: list) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Share level, attempts and passes of each stage in a record of `simulate`."""
    counts = []
    for stage in sorted({row[0] for row in record}):
        rounds = [row for row in record if row[0] == stage]
        tried, won = (np.sum([row[i] for row in rounds], axis=0) for i in (2, 3))
        counts.append((rounds[0][1], tried, won))
    return counts


def simulate(
    problem: Problem, policy, rng: np.random.Generator, record: list | None = None
) -> Outcome:
    """Result of the policy on one random task.

    `record` gets one row for each round: stage, share level, attempts, and passes.
    """
    state = _start(problem)
    chances = problem.levels[0].draw(rng)
    while (attempts := _choose(problem, policy, state)) is not None:
        found = rng.binomial(attempts, chances)
        if record is not None:
            record.append((state.passed, state.level, attempts, tuple(found.tolist())))
        passes = bool(found.any())
        state = _after(problem, policy, state, attempts, passes)
        if passes and state.passed < problem.stages:
            chances = problem.levels[state.level].draw(rng)
    return Outcome(
        state.passed / problem.stages,
        float(state.passed == problem.stages),
        problem.budget - state.money,
        problem.rounds - state.rounds,
    )
