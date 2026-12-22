"""Policies for the task in stages.py: exact planner, simple rule and variants."""

import itertools

import numpy as np

from cheap_teams.stages import Level, Problem, State

# Policies with equal quality differ in money and rounds. These small prices make the
# planner choose the one that spends less money, and then fewer rounds.
_MONEY, _ROUND = 1e-9, 1e-11
_ROUNDING = 1e-14


class ExactPlanner:
    """Solves the planning equation of docs/method.md for every state.

    One run gives the best value for every budget and number of rounds up to the limits
    of the problem.
    """

    def __init__(self, problem: Problem):
        self.problem = problem
        # shortcut: tries every round in every state, so it is for at most 3 models. Use
        # `sizes` to make the list of rounds shorter.
        self._list = [n for n in itertools.product(*problem.choices) if any(n)]
        self._moves = [self._moves_of(i) for i in range(len(problem.levels))]
        budget, stages = problem.budget, problem.stages
        shape = (budget + 1, *problem.fail[0].shape)
        # Level 0 has only stage 1. The other levels have stages 2 to m.
        counts = [1] + [stages - 1] * (len(problem.levels) - 1)
        values = [np.zeros((count, *shape)) for count in counts]
        # enter[t, j, i, b]: value at the start of stage j + 1 at level i.
        self._enter = np.zeros((problem.rounds + 1, stages, len(counts), budget + 1))
        self._choice = [
            np.full(
                (problem.rounds + 1, *v.shape),
                -1,
                np.min_scalar_type(-len(self._list) - 1),
            )
            for v in values
        ]
        origin = (0,) * len(problem.limits)
        for t in range(1, problem.rounds + 1):
            # reward[j, b]: one stage passed, then the best level for the next stage.
            reward = np.full((stages, budget + 1), 1 / stages)
            if stages > 1:
                reward[:-1] += self._enter[t - 1, 1:, 1:].max(axis=1)
            values = [
                self._solve(i, reward[:1] if i == 0 else reward[1:], v, t)
                for i, v in enumerate(values)
            ]
            self._enter[t, 0, 0] = values[0][(0, slice(None), *origin)]
            for i, v in enumerate(values[1:], 1):
                self._enter[t, 1:, i] = v[(slice(None), slice(None), *origin)]

    def _moves_of(self, i):
        """Rounds that the budget can pay for, cheapest first."""
        level, fail = self.problem.levels[i], self.problem.fail[i]
        moves = []
        for index, n in enumerate(self._list):
            cost = level.cost(n)
            if cost > self.problem.budget:
                continue
            before = tuple(slice(0, size - k) for k, size in zip(n, fail.shape))
            after = tuple(slice(k, None) for k in n)
            moves.append((cost, index, before, after, fail[after] / fail[before]))
        return sorted(moves, key=lambda move: move[:2])

    def _solve(self, i, reward, later, t):
        """Values with `t` rounds left, from the values with `t - 1` rounds left."""
        best = np.zeros_like(later)
        if not len(later):  # share levels of a task with one stage
            return best
        choice = self._choice[i][t]
        budget = self.problem.budget
        dims = (1,) * len(self.problem.limits)
        for cost, index, before, after, fails in self._moves[i]:
            left = slice(0, budget + 1 - cost)
            won = reward[:, left].reshape(len(reward), -1, *dims)
            value = won + fails * (later[(slice(None), left, *after)] - won)
            value -= (self.problem.price + _MONEY) * cost + _ROUND
            here = (slice(None), slice(cost, None), *before)
            better = value > best[here] + _ROUNDING
            np.copyto(best[here], value, where=better)
            np.copyto(choice[here], index, where=better)
        return best

    def value(self, budget: int, rounds: int) -> float:
        """Best expected share of stages passed, minus `price` times the money.

        It is too low by up to 1e-9 per unit of money. `evaluate` gives the exact value.
        """
        return float(self._enter[rounds, 0, 0, budget])

    def act(self, state: State):
        first = state.passed - (state.level > 0)
        index = self._choice[state.level][
            (state.rounds, first, state.money, *state.failures)
        ]
        return None if index < 0 else self._list[index]

    def share(self, passed: int, money: int, rounds: int) -> int:
        return 1 + int(np.argmax(self._enter[rounds, passed, 1:, money]))


class SimpleRule:
    """Buys the most pass chance per unit of money and ignores later stages.

    It divides the money left equally over the rounds left. The first attempt of a round
    can cost more than this share. Then it adds attempts until the share is spent.
    """

    def __init__(self, problem: Problem):
        self.problem = problem

    def _best(self, state, attempts, money):
        """Gain per unit of money and the round with the best extra attempt."""
        prices = self.problem.levels[state.level].costs
        steps = [
            self._step(state, attempts, i, money, price)
            for i, price in enumerate(prices)
        ]
        steps = [step for step in steps if step is not None]
        return max(steps, key=lambda step: step[0], default=(0.0, None))

    def _step(self, state, attempts, i, money, price):
        """Gain per unit of money and the round with more attempts of model i."""
        problem = self.problem
        n = next((k for k in problem.choices[i] if k > attempts[i]), None)
        if n is None:
            return None
        more = (*attempts[:i], n, *attempts[i + 1 :])
        cost = (n - attempts[i]) * price
        if cost > money or not problem.allows(state, more):
            return None
        chance = problem.pass_chance(state, more) - problem.pass_chance(state, attempts)
        return chance / cost, more

    def act(self, state: State):
        problem = self.problem
        level = problem.levels[state.level]
        least = problem.price * problem.stages  # one stage is worth 1 / stages
        share = state.money / state.rounds
        nothing = (0,) * len(level.costs)
        rate, chosen = self._best(state, nothing, state.money)
        if chosen is None or rate <= least:
            return None
        while True:
            rate, more = self._best(state, chosen, share - level.cost(chosen))
            if more is None or rate <= least:
                return chosen
            chosen = more

    def share(self, passed: int, money: int, rounds: int) -> int:
        nothing = (0,) * len(self.problem.limits)
        rates = [
            SimpleRule._best(
                self, State(passed, i, nothing, money, rounds), nothing, money
            )[0]
            for i in range(1, len(self.problem.levels))
        ]
        return 1 + int(np.argmax(rates))


class StageShares(SimpleRule):
    """The simple rule, but the share level is chosen for the money of a full stage.

    It divides the money left equally over the stages left, spends this money in one
    round with the simple rule, and takes the level with the most pass chance. If the
    money pays for less than one attempt at a level, it compares one attempt.
    """

    def share(self, passed: int, money: int, rounds: int) -> int:
        problem = self.problem
        nothing = (0,) * len(problem.limits)
        chances = []
        for i, level in enumerate(problem.levels[1:], 1):
            state = State(passed, i, nothing, money, rounds)
            left = max(money // (problem.stages - passed), min(level.costs))
            chosen = nothing
            while more := self._best(state, chosen, left - level.cost(chosen))[1]:
                chosen = more
            chances.append(problem.pass_chance(state, chosen))
        return 1 + int(np.argmax(chances))


class EqualTurns(SimpleRule):
    """The models take turns at each stage. Money and share level: the simple rule."""

    def _best(self, state, attempts, money):
        rate, more = 0.0, None
        fewest = np.inf
        for i, price in enumerate(self.problem.levels[state.level].costs):
            step = self._step(state, attempts, i, money, price)
            tried = state.failures[i] + attempts[i]
            if step is not None and tried < fewest:
                fewest, (rate, more) = tried, step
        return rate, more


class BestFew:
    """The exact plan for the few models that are best alone. For large teams."""

    def __init__(self, problem: Problem, count: int = 3):
        def part(models):
            return problem.with_levels(
                tuple(
                    Level(tuple(level.models[i] for i in models), level.rho)
                    for level in problem.levels
                )
            )

        everyone = range(len(problem.limits))
        limits = problem.budget, problem.rounds
        alone = [ExactPlanner(part([i])).value(*limits) for i in everyone]
        self.models = sorted(sorted(everyone, key=lambda i: -alone[i])[:count])
        self.planner = ExactPlanner(part(self.models))
        self.share = self.planner.share

    def act(self, state: State):
        failures = tuple(state.failures[i] for i in self.models)
        chosen = self.planner.act(state._replace(failures=failures))
        if chosen is None:
            return None
        attempts = [0] * len(state.failures)
        for i, n in zip(self.models, chosen, strict=True):
            attempts[i] = n
        return tuple(attempts)
