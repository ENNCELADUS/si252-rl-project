"""PPO for a team with unknown skills, in NumPy.

The network treats all models alike, so it works for any number of models.
"""

from collections.abc import Iterator

import numpy as np

from cheap_teams.arena import (
    SAME_TASK,
    Arena,
    Rules,
    View,
    allowed,
    features,
)
from cheap_teams.stages import Problem, State, simulate, stage_counts

MODEL_INPUTS, TEAM_INPUTS = 14, 8
HUGE = 1e9


def _times(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """`x @ weights` as one product of two matrices, which is much faster."""
    flat = x.reshape(-1, x.shape[-1]) @ weights
    return flat.reshape(*x.shape[:-1], -1)


class Net:
    """One number for each model, and `outputs` numbers for the full team."""

    def __init__(self, outputs: int, rng: np.random.Generator, width: int = 64):
        def layer(inputs, size, scale=1.0):
            weights = rng.normal(size=(inputs, size)) * scale / np.sqrt(inputs)
            return [weights.astype(np.float32), np.zeros(size, np.float32)]

        self.params = [
            *layer(MODEL_INPUTS + TEAM_INPUTS, width),
            *layer(2 * width, width),
            *layer(width, 1, 0.01),
            *layer(width + TEAM_INPUTS, width),
            *layer(width, outputs, 0.01),
        ]

    def forward(self, per_model, team):
        w1, b1, w2, b2, w3, b3, w4, b4, w5, b5 = self.params
        count, models, _ = per_model.shape

        def spread(values):
            return np.broadcast_to(values[:, None], (count, models, values.shape[1]))

        x1 = np.concatenate([per_model, spread(team)], axis=-1)
        h1 = np.tanh(_times(x1, w1) + b1)
        mean = h1.mean(axis=1)
        x2 = np.concatenate([h1, spread(mean)], axis=-1)
        h2 = np.tanh(_times(x2, w2) + b2)
        x4 = np.concatenate([mean, team], axis=-1)
        h4 = np.tanh(x4 @ w4 + b4)
        self._saved = x1, h1, x2, h2, x4, h4
        return (_times(h2, w3) + b3)[..., 0], h4 @ w5 + b5

    def backward(self, for_models, for_team) -> list[np.ndarray]:
        """Gradients of the parameters, from the gradients of the two outputs."""
        _, _, w2, _, w3, _, w4, _, w5, _ = self.params
        x1, h1, x2, h2, x4, h4 = self._saved
        width = h1.shape[-1]

        def grads(x, d):
            d = d.reshape(-1, d.shape[-1])
            return [x.reshape(-1, x.shape[-1]).T @ d, d.sum(axis=0)]

        d3 = for_models[..., None]
        d2 = _times(d3, w3.T) * (1 - h2**2)
        d4 = (for_team @ w5.T) * (1 - h4**2)
        back2 = _times(d2, w2.T)
        mean = back2[..., width:].sum(axis=1) + (d4 @ w4.T)[:, :width]
        d1 = (back2[..., :width] + mean[:, None] / h1.shape[1]) * (1 - h1**2)
        return [
            *grads(x1, d1),
            *grads(x2, d2),
            *grads(h2, d3),
            *grads(x4, d4),
            *grads(h4, for_team),
        ]


class Adam:
    def __init__(self, params):
        self.params, self.time = params, 0
        self.first = [np.zeros_like(p) for p in params]
        self.second = [np.zeros_like(p) for p in params]

    def step(self, grads, rate, most=0.5):
        self.time += 1
        norm = np.sqrt(sum(float((g**2).sum()) for g in grads))
        scale = min(1.0, most / (norm + 1e-8))
        for p, g, m, v in zip(self.params, grads, self.first, self.second, strict=True):
            g = g * scale
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            unbiased = m / (1 - 0.9**self.time)
            p -= rate * unbiased / (np.sqrt(v / (1 - 0.999**self.time)) + 1e-8)


def log_chances(actor: Net, inputs, mask) -> np.ndarray:
    logits = np.concatenate(actor.forward(*inputs), axis=1)
    logits = np.where(mask, logits, -HUGE)
    logits -= logits.max(axis=1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def best_choice(actor: Net, view: View, rules: Rules) -> np.ndarray:
    return log_chances(actor, features(view, rules), allowed(view, rules)).argmax(1)


class PpoPolicy:
    """The best choices of the network for one team, with fixed counts of past tasks."""

    def __init__(self, actor: Net, rules: Rules, price, reading, history, tasks):
        self.actor, self.rules = actor, rules
        self.team = [np.asarray(x)[None] for x in (price, reading, history, tasks)]

    def _choose(self, passed, level, failures, pending, money, rounds, sharing):
        state = (passed, level, failures, pending, money, rounds, sharing)
        view = View(*(np.asarray(x)[None] for x in state), *self.team)
        return int(best_choice(self.actor, view, self.rules)[0])

    def act(self, state: State):
        price, reading = self.team[0][0], self.team[1][0]
        if state.money < price.min() + (state.level == 2) * reading:
            return None
        sizes, pending = self.rules.sizes, [0] * len(state.failures)
        while True:
            choice = self._choose(
                state.passed,
                state.level,
                state.failures,
                pending,
                state.money,
                state.rounds,
                False,
            )
            if choice == len(pending):
                return tuple(pending)
            pending[choice] = sizes[sizes.index(pending[choice]) + 1]

    def share(self, passed: int, money: int, rounds: int) -> int:
        models = self.team[0].shape[1]
        nothing = [0] * models
        choice = self._choose(passed, 0, nothing, nothing, money, rounds, True)
        return choice - models


def advantages(rewards, values, after, trace: float):
    """Generalized advantages. `values` has one row more than the other tables.

    Each task counts alone. In our tests, a weight on later tasks made learning slower.
    """
    keep = after == SAME_TASK
    result, ahead = np.zeros_like(rewards), 0.0
    for t in reversed(range(len(rewards))):
        error = rewards[t] + keep[t] * values[t + 1] - values[t]
        result[t] = ahead = error + keep[t] * trace * ahead
    return result


def train(
    actor: Net,
    arena: Arena,
    rng: np.random.Generator,
    updates: int,
    length: int = 128,
    epochs: int = 3,
    batch: int = 2048,
    rate: float = 2e-3,
    trace: float = 0.95,
    clip: float = 0.2,
    entropy: float = 0.01,
) -> Iterator[int]:
    """Improves `actor` in place. Yields the number of finished tasks so far."""
    critic = Net(1, rng)
    learn_actor, learn_critic = Adam(actor.params), Adam(critic.params)
    rows, finished = np.arange(len(arena.view.money)), 0
    for update in range(updates):
        left = 1 - update / updates
        steps = []
        for _ in range(length):
            inputs = features(arena.view, arena.rules)
            mask = allowed(arena.view, arena.rules)
            logs = log_chances(actor, inputs, mask)
            noise = rng.gumbel(size=logs.shape)
            choice = np.where(mask, logs + noise, -np.inf).argmax(axis=1)
            value = critic.forward(*inputs)[1][:, 0]
            reward, after = arena.step(choice)
            finished += np.count_nonzero(after)
            steps.append(
                (*inputs, mask, choice, logs[rows, choice], value, reward, after)
            )
        last = critic.forward(*features(arena.view, arena.rules))[1][:, 0]
        table = [np.stack(part) for part in zip(*steps, strict=True)]
        *_, values, rewards, afters = table
        gains = advantages(rewards, np.vstack([values, last]), afters, trace)
        targets = gains + values
        x, g, mask, choice, old, gain, target = (
            part.reshape(-1, *part.shape[2:]) for part in (*table[:5], gains, targets)
        )
        gain = (gain - gain.mean()) / (gain.std() + 1e-8)
        for _ in range(epochs):
            order = rng.permutation(len(choice))
            for start in range(0, len(order), batch):
                pick = order[start : start + batch]
                n, each = len(pick), np.arange(len(pick))
                logs = log_chances(actor, (x[pick], g[pick]), mask[pick])
                chance = np.exp(logs)
                ratio = np.exp(logs[each, choice[pick]] - old[pick])
                # Gradient of the clipped objective for the logits.
                active = np.where(gain[pick] > 0, ratio < 1 + clip, ratio > 1 - clip)
                weight = -(active * ratio * gain[pick])[:, None]
                slope = -weight * chance
                slope[each, choice[pick]] += weight[:, 0]
                spread = -(chance * logs).sum(axis=1, keepdims=True)
                slope += entropy * left * chance * (logs + spread)
                slope = (np.where(mask[pick], slope, 0) / n).astype(np.float32)
                models = x.shape[1]
                learn_actor.step(
                    actor.backward(slope[:, :models], slope[:, models:]), rate * left
                )
                value = critic.forward(x[pick], g[pick])[1][:, 0]
                error = ((value - target[pick]) / n).astype(np.float32)
                learn_critic.step(
                    critic.backward(np.zeros((n, models), np.float32), error[:, None]),
                    rate * left,
                )
        yield finished


def play(actor: Net, arena: Arena) -> np.ndarray:
    """Share of stages passed for each sequence and each task, with the best choices."""
    count = len(arena.view.money)
    passed, task = np.zeros((count, arena.tasks)), np.zeros(count, int)
    while (task < arena.tasks).any():
        reward, after = arena.step(best_choice(actor, arena.view, arena.rules))
        going = np.flatnonzero(task < arena.tasks)
        passed[going, task[going]] += reward[going]
        task += after > 0
    return passed


def adapt(
    actor: Net, problem: Problem, reading: int, tasks: int, rng: np.random.Generator
) -> Iterator[PpoPolicy]:
    """Yields the policy for each task on the true `problem`, then adds its counts."""
    price = np.array(problem.levels[0].costs)
    rules = Rules(problem.stages, problem.budget, problem.rounds, problem.sizes)
    history = np.zeros((len(price), 2, 4), int)
    for task in range(tasks):
        policy = PpoPolicy(actor, rules, price, reading, history.copy(), task)
        yield policy
        record = []
        simulate(problem, policy, rng, record)
        for level, tried, won in stage_counts(record):
            history[:, int(level == 2)] += np.stack(
                [won, tried - won, tried > 0, won > 0], axis=-1
            )
