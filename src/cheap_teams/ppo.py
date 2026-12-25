"""PPO in NumPy. It learns one rule for the lead from runs with random teams.

The rule does not see the values of its team, only what happened in the run. The
learning step uses an NVIDIA card if CuPy is installed. NumPy functions also accept
its arrays.
"""

from collections.abc import Iterator

import numpy as np

from cheap_teams.arena import draw_sides, play
from cheap_teams.lead import (
    ACTIONS,
    CALLS,
    GEMMA,
    LEAD,
    MINUTES,
    MONEY,
    REST,
    TEST,
    WRITE,
    View,
    allowed,
    use,
)

try:
    import cupy

    _send, _fetch = cupy.asarray, cupy.asnumpy
except ImportError:
    _send = _fetch = np.asarray

INPUTS = 44
# Budgets are shown as the number of these jobs that they can still pay.
_SHOWN = [
    ACTIONS.index(jobs)
    for jobs in (
        (WRITE, REST, REST),
        (TEST, REST, REST),
        (REST, TEST, REST),
        (REST, REST, TEST),
    )
]


def features(view: View, used=None) -> np.ndarray:
    money, minutes, _ = used or use(view)

    def number(counts, most=6):
        return np.minimum(counts, most) / 2

    def left(budget, table):
        need = np.maximum(table[:, _SHOWN], 1e-9)
        return (np.log1p(np.minimum(budget[:, None] / need, 50)) / 4).T

    tests = view.bug + view.no_bug + view.none
    steps = np.minimum(view.steps_left, 10)
    columns = [
        view.money_left / MONEY,
        view.minutes_left / MINUTES,
        view.calls_left / CALLS,
        steps / 10,
        1 / (1 + steps),
        view.has_program,
        number(view.programs, 10),
        view.slow,
        view.inputs,
        view.bug.any(axis=1),
        view.bug[:, GEMMA:].any(axis=1),
        number(view.past_bugs, 12) / 3,
        *number(view.bug).T,
        *number(view.no_bug).T,
        *number(view.none).T,
        number(tests.sum(axis=1), 12),
        *left(view.money_left, money),
        *left(view.minutes_left, minutes),
        *(view.minutes[:, :, -1] / 6).T,
        *(view.calls[:, :, -1] / 8).T,
        *(np.log10(np.maximum(view.cost[:, :, -1], 1e-6)) + 3).T,
        *(np.log10(np.maximum(view.read[:, :, 2], 1e-9)) + 4).T / 2,
        view.minutes[:, LEAD, 1] / 6,
        np.log10(np.maximum(view.read[:, LEAD, 1], 1e-9)) / 4 + 1,
    ]
    return np.stack(columns, axis=1).astype(np.float32)


class Net:
    """Two hidden layers with tanh."""

    def __init__(self, outputs: int, rng: np.random.Generator, width: int = 128):
        sizes = [INPUTS, width, width, outputs]
        self.params = []
        for layer, (n, m) in enumerate(zip(sizes, sizes[1:], strict=False)):
            scale = (0.01 if layer == 2 else 1.0) / np.sqrt(n)
            weights = rng.normal(size=(n, m)) * scale
            self.params += [weights.astype(np.float32), np.zeros(m, np.float32)]

    def forward(self, x):
        w1, b1, w2, b2, w3, b3 = self.params
        h1 = np.tanh(x @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        self._saved = x, h1, h2
        return h2 @ w3 + b3

    def backward(self, d3) -> list[np.ndarray]:
        """Gradients of the parameters, from the gradient of the output."""
        _, _, w2, _, w3, _ = self.params
        x, h1, h2 = self._saved
        d2 = (d3 @ w3.T) * (1 - h2**2)
        d1 = (d2 @ w2.T) * (1 - h1**2)
        pairs = ((x, d1), (h1, d2), (h2, d3))
        return [g for h, d in pairs for g in (h.T @ d, d.sum(axis=0))]


class Adam:
    def __init__(self, params):
        self.params, self.time = params, 0
        self.first = [np.zeros_like(p) for p in params]
        self.second = [np.zeros_like(p) for p in params]

    def step(self, grads, rate, most=0.5):
        self.time += 1
        norm = np.sqrt(sum((g**2).sum() for g in grads))
        scale = np.minimum(1.0, most / (norm + 1e-8))
        for p, g, m, v in zip(self.params, grads, self.first, self.second, strict=True):
            g = g * scale
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            unbiased = m / (1 - 0.9**self.time)
            p -= rate * unbiased / (np.sqrt(v / (1 - 0.999**self.time)) + 1e-8)


def log_chances(net: Net, inputs, mask) -> np.ndarray:
    logits = np.where(mask, net.forward(inputs), -1e9)
    logits -= logits.max(axis=1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def choices(view: View, used, limit=None) -> np.ndarray:
    """The allowed actions, without those that `limit` takes away."""
    mask = allowed(view, used)
    return mask if limit is None else limit(view, mask)


def rule(net: Net, limit=None):
    """The policy that takes the best action of the network. `limit` maps a view and the
    allowed actions to fewer actions."""

    def choose(view):
        used = use(view)
        mask = choices(view, used, limit)
        return log_chances(net, features(view, used), mask).argmax(axis=1)

    return choose


def save_rule(net: Net, path) -> None:
    np.savez(path, *net.params)


def load_rule(path) -> Net:
    net = Net(len(ACTIONS), np.random.default_rng(0))
    with np.load(path) as file:
        net.params = [file[name] for name in file.files]
    return net


def random_teams(rng, runs):
    """A part of the runs is short, so that we can compare them with the best plan."""
    steps = np.where(rng.random(runs) < 0.3, rng.integers(2, 5, runs), CALLS)
    return draw_sides(rng, runs, steps)[0]


def train(
    net: Net,
    rng: np.random.Generator,
    updates: int,
    runs: int = 4096,
    epochs: int = 3,
    batch: int = 4096,
    rate: float = 1e-3,
    clip: float = 0.2,
    entropy: float = 0.005,
    teams=random_teams,
    limit=None,
) -> Iterator[float]:
    """Improves `net` in place. Yields the mean objective of the runs of each update.

    `teams` draws the sides of one update. `limit` is the same as in `rule`.
    """
    learner, critic = Net(len(net.params[-1]), rng), Net(1, rng)
    learner.params = [_send(p.copy()) for p in net.params]
    critic.params = [_send(p) for p in critic.params]
    learn_net, learn_critic = Adam(learner.params), Adam(critic.params)

    for update in range(updates):
        left = 1 - update / updates
        kept = []

        def explore(view):
            used = use(view)
            mask = choices(view, used, limit)
            x = features(view, used)
            logs = log_chances(net, x, mask)
            noisy = np.where(mask, logs + rng.gumbel(size=logs.shape), -np.inf)
            choice = noisy.argmax(axis=1)
            kept.append((x, mask, choice, logs[np.arange(len(x)), choice]))
            return choice

        steps = []
        reward = play(teams(rng, runs), explore, rng, steps=steps).objective
        x, mask, choice, old = (_send(np.concatenate(part)) for part in zip(*kept))
        value = critic.forward(x)[:, 0]
        # The reward comes only at the end, so with lambda = 1 in the generalized
        # advantages, it is the target of every step.
        target = reward[np.concatenate([active for active, *_ in steps])]
        target = _send(target.astype(np.float32))
        gain = target - value
        gain = (gain - gain.mean()) / (gain.std() + 1e-8)

        for _ in range(epochs):
            order = _send(rng.permutation(len(x)))
            for start in range(0, len(x), batch):
                b = order[start : start + batch]
                n, each = len(b), np.arange(len(b), like=b)
                logs = log_chances(learner, x[b], mask[b])
                chance = np.exp(logs)
                ratio = np.exp(logs[each, choice[b]] - old[b])
                low, high = ratio < 1 - clip, ratio > 1 + clip
                stop = np.where(gain[b] > 0, high, low)
                push = np.where(stop, 0.0, ratio * gain[b])[:, None]
                chosen = np.zeros_like(chance)
                chosen[each, choice[b]] = 1.0
                real = np.where(mask[b], logs, 0.0)
                mean_log = (chance * real).sum(axis=1, keepdims=True)
                slope = push * (chance - chosen)
                slope += entropy * left * chance * (real - mean_log)
                grads = learner.backward((slope / n).astype(np.float32))
                learn_net.step(grads, rate * left)
                error = critic.forward(x[b])[:, 0] - target[b]
                grads = critic.backward((error / n).astype(np.float32)[:, None])
                learn_critic.step(grads, rate * left)
        net.params = [_fetch(p).copy() for p in learner.params]
        yield float(reward.mean())
