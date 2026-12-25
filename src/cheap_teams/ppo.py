"""PPO in NumPy. It learns one rule for the lead from runs with random teams.

The rule does not see the values of its team, only what happened in the run.
"""

from collections.abc import Iterator

import numpy as np

from cheap_teams.arena import View, allowed, draw_sides, play
from cheap_teams.lead import EXPLAIN, REPORT, TEAM_ACTIONS

INPUTS = 24


def features(view: View) -> np.ndarray:
    def actions_left(cost):
        return np.log1p(np.minimum(view.money_left[:, None] / cost, 50)) / 4

    rounds = np.minimum(view.rounds_left, 20)
    columns = [
        view.money_left / view.money,
        rounds / 20,
        1 / (1 + rounds),
        rounds % 2,
        view.has_program,
        np.minimum(view.programs, 10) / 5,
        np.minimum(view.past_bugs, 20) / 10,
        view.past_bugs / np.maximum(view.programs - 1, 1) / 2,
        view.last == REPORT,
        view.last == EXPLAIN,
        *np.minimum(view.no_bug, 6).T / 2,
        *np.minimum(view.bug, 6).T / 2,
        *actions_left(view.cost).T,
        *actions_left(view.read[:, 1:]).T,
        *np.log(view.cost / view.cost[:, :1]).T[1:],
        np.log(view.read[:, EXPLAIN] / view.read[:, REPORT]),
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
        norm = np.sqrt(sum(float((g**2).sum()) for g in grads))
        scale = min(1.0, most / (norm + 1e-8))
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


def rule(net: Net):
    """The policy that takes the best action of the network."""
    return lambda view: log_chances(net, features(view), allowed(view)).argmax(axis=1)


def advise(
    net: Net,
    *,
    money_left,
    money,
    rounds_left,
    has_program,
    programs,
    no_bug,
    bug,
    last,
    past_bugs,
    cost,
    read,
):
    """The best action for one run, as an entry of TEAM_ACTIONS."""
    seen = View(
        money_left,
        money,
        rounds_left,
        has_program,
        programs,
        no_bug,
        bug,
        last,
        past_bugs,
        cost,
        read,
    )
    return TEAM_ACTIONS[rule(net)(View(*(np.asarray(x)[None] for x in seen)))[0]]


def save_rule(net: Net, path) -> None:
    np.savez(path, *net.params)


def load_rule(path) -> Net:
    net = Net(len(TEAM_ACTIONS), np.random.default_rng(0))
    with np.load(path) as file:
        net.params = [file[name] for name in file.files]
    return net


def train(
    net: Net,
    rng: np.random.Generator,
    updates: int,
    runs: int = 8192,
    epochs: int = 3,
    batch: int = 4096,
    rate: float = 1e-3,
    clip: float = 0.2,
    entropy: float = 0.005,
) -> Iterator[float]:
    """Improves `net` in place. Yields the mean score of the runs of each update."""
    critic = Net(1, rng)
    learn_net, learn_critic = Adam(net.params), Adam(critic.params)

    def explore(view):
        mask = allowed(view)
        logs = log_chances(net, features(view), mask)
        noisy = np.where(mask, logs + rng.gumbel(size=logs.shape), -np.inf)
        return noisy.argmax(axis=1)

    for update in range(updates):
        left = 1 - update / updates
        # Less money than $0.50 in some runs, so that the rule learns to save.
        sides, _ = draw_sides(rng, runs, least_money=0.02)
        steps = []
        score, spent, _ = play(sides, explore, rng, steps=steps)
        reward = score - 0.01 * spent / sides.money

        x = np.concatenate([features(view) for _, view, _ in steps])
        mask = np.concatenate([allowed(view) for _, view, _ in steps])
        choice = np.concatenate([c for *_, c in steps])
        old = log_chances(net, x, mask)[np.arange(len(x)), choice]
        value = critic.forward(x)[:, 0]
        # The reward comes only at the end, so with lambda = 1 in the generalized
        # advantages, it is the target of every step. In our tests, 0.95 was not better.
        target = reward[np.concatenate([active for active, *_ in steps])]
        gain = target - value
        gain = (gain - gain.mean()) / (gain.std() + 1e-8)

        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch):
                b = order[start : start + batch]
                n, each = len(b), np.arange(len(b))
                logs = log_chances(net, x[b], mask[b])
                chance = np.exp(logs)
                ratio = np.exp(logs[each, choice[b]] - old[b])
                low, high = ratio < 1 - clip, ratio > 1 + clip
                stop = np.where(gain[b] > 0, high, low)
                push = np.where(stop, 0.0, ratio * gain[b])[:, None]
                chosen = np.zeros_like(chance)
                chosen[each, choice[b]] = 1.0
                kept = np.where(mask[b], logs, 0.0)
                mean_log = (chance * kept).sum(axis=1, keepdims=True)
                slope = push * (chance - chosen)
                slope += entropy * left * chance * (kept - mean_log)
                grads = net.backward((slope / n).astype(np.float32))
                learn_net.step(grads, rate * left)
                error = critic.forward(x[b])[:, 0] - target[b]
                grads = critic.backward((error / n).astype(np.float32)[:, None])
                learn_critic.step(grads, rate * left)
        yield float(score.mean())
