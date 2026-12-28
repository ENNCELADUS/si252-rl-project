"""A network that directs teams of 1 to 20 workers, and its training with PPO.

docs/swe/design.md, section 6, explains the choices. The policy sees only the `View` and
the shared belief. In the training, the critic also sees the hidden values.
"""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional

from cheap_teams.lead import more_odds
from cheap_teams.swe_belief import MIDDLE, Belief
from cheap_teams.swe_dag import (
    BUG,
    CLEAN,
    COMPACT,
    DRAFT,
    FIX,
    FRESH,
    JOIN,
    LONG,
    MESSAGES,
    MOST,
    NONE,
    RIGHT,
    STRONG,
    UNIT,
    K,
    M,
    Team,
    View,
    World,
    draw,
    keep,
    points,
    strong_team,
    tables,
    what,
    who,
)
from cheap_teams.swe_directors import Adaptive, Director

PLACES = 20
SIZES = (1, 3, 5, 7, 10, 14, 20)  # of the teams in the training


class Inputs(NamedTuple):
    project: torch.Tensor  # [run, numbers]
    module: torch.Tensor  # [run, M, numbers]
    candidate: torch.Tensor  # [run, M, K, numbers]
    worker: torch.Tensor  # [run, N, numbers]
    pair: torch.Tensor  # [run, N, M, numbers]
    edge: torch.Tensor  # [run, M, M, 4]: parent, child, ancestor, descendant
    real: torch.Tensor  # [run, M]
    here: torch.Tensor  # [run, N]
    items: torch.Tensor  # [run, ITEM]


class Order(NamedTuple):
    item: torch.Tensor
    worker: torch.Tensor
    message: torch.Tensor
    who: torch.Tensor  # [run, N]: the workers that could do it
    what: torch.Tensor  # [run, MESSAGES]
    link: torch.Tensor  # [run, N, numbers]: each worker and the target


def _one_hot(index, count):
    return functional.one_hot(index.clamp(min=0), count) * (index >= 0)[..., None]


def _stack(places, *columns):
    """Joins numbers and groups of numbers of the same places (so many axes)."""
    wide = [c if c.dim() > places else c[..., None] for c in columns]
    return torch.cat([w.float() for w in wide], dim=-1)


def look(view: View, belief: Belief) -> Inputs:
    """The numbers that the network gets."""
    here = view.price.isfinite()
    count = here.sum(dim=1)
    state, right = belief.state, belief.right()
    live = belief.module_right()
    parents, ancestors = view.parents, view.ancestors
    children, below = parents.transpose(1, 2), ancestors.transpose(1, 2)
    sure = live.clamp(min=1e-3).log()
    whole = live * (ancestors * sure[:, None]).sum(dim=2).exp()
    behind = view.value + (below * view.value[:, None]).sum(dim=2)
    tests = (view.job == UNIT) | (view.job == JOIN)
    busy = view.job >= 0
    # [run, N, M]. A compact has no module.
    at_module = _one_hot(view.module, M) * (busy & (view.job < COMPACT))[..., None]
    place = _one_hot(view.module * K + view.slot, M * K) * tests[..., None]
    testing = place.sum(dim=1).view(-1, M, K)
    slots = torch.arange(K, device=view.live.device)
    is_live = (view.live[..., None] == slots) & view.same[..., None]
    heard = view.verdicts.sum(dim=3)
    price = torch.where(here, view.price, 0)
    typical = (price.sum(dim=1) / count).clamp(min=1e-9)
    speed = belief.speed * here
    pace = speed.sum(dim=1) / count
    real = view.real.sum(dim=1)
    project = _stack(
        1,
        view.full_money.log() / 5,
        view.money / view.full_money,
        view.hour.log() / 3,
        view.now.log1p() / 6,
        (view.hour * pace / 60).clamp(max=10),
        (view.money / typical).log1p() / 4,
        (view.full_money / typical / real).log1p() / 4,
        (view.channel / pace).clamp(max=5),
        1000 / view.rate,
        count / PLACES,
        (busy & here).sum(dim=1) / count,
        real / M,
        view.layer.amax(dim=1) / 6,
        (whole * view.value).sum(dim=1),
        (view.live >= 0).sum(dim=1) / real,
        view.exists.any(dim=2).sum(dim=1) / real,
    )
    module = _stack(
        2,
        view.value * 10,
        behind * 3,
        _one_hot(view.guess, 3),
        belief.hard,
        view.layer / 6,
        parents.sum(dim=2) / 3,
        children.sum(dim=2) / 5,
        view.live >= 0,
        view.same,
        live,
        whole,
        right.amax(dim=2),
        view.mocks,
        view.preparing,
        (view.exists | view.writing).sum(dim=2) / K,
        at_module.sum(dim=1) / 3,
    )
    candidate = _stack(
        3,
        view.exists,
        view.writing,
        view.stale,
        is_live,
        view.version.clamp(max=5) / 5,
        state,
        heard[..., [NONE, CLEAN, BUG]].float().log1p(),
        testing / 3,
        (view.post_time >= 0).sum(dim=3) / 5,
    )
    find = belief.find
    expected = speed * tables(view.live.device).length[view.job.clamp(min=0)]
    worker = _stack(
        2,
        _one_hot(view.tier, 4),
        _one_hot(view.family, 4),
        (price / typical[:, None]).clamp(min=1e-3).log() / 2,
        view.rating / 3,
        _one_hot(view.job, COMPACT + 1),
        (view.since / expected.clamp(min=1e-3)).clamp(max=5) * busy,
        view.context / LONG,
        view.context > MOST,
        find,
        belief.trust(),
        belief.silent,
        belief.skill,
        speed / pace[:, None],
        view.done_jobs.float().log1p() / 2,
        view.failed_jobs.sum(dim=2).float().log1p(),
    )
    tired = (-MIDDLE["decay"] * (view.length - FRESH) / LONG).exp()
    chance = more_odds(belief.skill[:, :, None], tired[..., None])
    ramp_up = view.length > view.context[..., None]
    share = (view.cost / view.money[:, None, None].clamp(min=1e-9)).clamp(max=2)
    pair = _stack(
        3,
        view.known,
        ramp_up,
        share,
        (chance * belief.hard[:, None]).sum(dim=3),
        at_module,
    )
    worker = torch.where(here[..., None], worker, 0)
    pair = torch.where(here[..., None, None], pair, 0)
    edge = torch.stack([parents, children, ancestors, below], dim=3).float()
    return Inputs(
        *(project, module, candidate, worker, pair, edge, view.real, here, view.items)
    )


def link(view: View, item) -> torch.Tensor:
    """[run, N, 4]: each worker and the target of the item."""
    t, rows = tables(item.device), torch.arange(len(item), device=item.device)
    job, module, slot = t.job[item], t.module[item], t.slot[item]
    slot = torch.where(job == JOIN, view.live[rows, module].clamp(min=0), slot)
    author = view.author[rows, module, slot].clamp(min=0)
    named = (job > DRAFT) & (job < COMPACT) & (job != DRAFT + 1)
    same = view.family == view.family[rows, author][:, None]
    mine = _one_hot(author, view.price.shape[1])
    seen = view.verdicts[rows, module, slot, :, CLEAN:].sum(dim=2)
    here = (view.job == UNIT) | (view.job == JOIN)
    here = here & (view.module == module[:, None]) & (view.slot == slot[:, None])
    return _stack(2, same, mine, seen.clamp(max=3) / 3, here) * named[:, None, None]


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.before, self.after = nn.LayerNorm(width), nn.LayerNorm(width)
        self.three, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.wide = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def forward(self, x, bias):
        runs, count, width = x.shape
        parts = self.three(self.before(x)).view(runs, count, 3, self.heads, -1)
        q, k, v = parts.permute(2, 0, 3, 1, 4)
        y = functional.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.out(y.transpose(1, 2).reshape(runs, count, width))
        return x + self.wide(self.after(x))


class Trunk(nn.Module):
    """Attention between the project, its modules and its workers."""

    def __init__(self, sizes, width, layers, heads):
        super().__init__()
        project, module, candidate, worker, pair = sizes
        self.heads = heads
        self.project = nn.Linear(project, width)
        self.module, self.worker = nn.Linear(module, width), nn.Linear(worker, width)
        self.candidate = nn.Sequential(
            nn.Linear(candidate, width), nn.GELU(), nn.Linear(width, width)
        )
        self.edge = nn.Linear(4, heads, bias=False)
        self.to_module = nn.Linear(pair, heads)
        self.to_worker = nn.Linear(pair, heads)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.last = nn.LayerNorm(width)

    def forward(self, x: Inputs):
        candidate = self.candidate(x.candidate)
        module = self.module(x.module) + candidate.sum(dim=2)
        tokens = [self.project(x.project)[:, None], module, self.worker(x.worker)]
        tokens = torch.cat(tokens, dim=1)
        runs, count, _ = tokens.shape
        bias = tokens.new_zeros((runs, self.heads, count, count))
        m, w = slice(1, 1 + M), slice(1 + M, None)
        bias[:, :, m, m] = self.edge(x.edge).permute(0, 3, 1, 2).to(bias.dtype)
        to_module = self.to_module(x.pair).permute(0, 3, 1, 2)
        bias[:, :, w, m] = to_module.to(bias.dtype)
        to_worker = self.to_worker(x.pair).permute(0, 3, 2, 1)
        bias[:, :, m, w] = to_worker.to(bias.dtype)
        used = functional.pad(torch.cat([x.real, x.here], dim=1), (1, 0), value=True)
        bias = bias.masked_fill(~used[:, None, None], -1e4)
        for block in self.blocks:
            tokens = block(tokens, bias)
        tokens = self.last(tokens)
        return tokens[:, 0], tokens[:, m], tokens[:, w], candidate


def _logs(logits, mask):
    return logits.float().masked_fill(~mask, -1e9).log_softmax(dim=1)


class Net(nn.Module):
    """The policy. An order is an item, then a worker, then a message."""

    def __init__(self, x: Inputs, width=96, layers=3, heads=4):
        super().__init__()
        self.shape = dict(width=width, layers=layers, heads=heads)
        self.trunk = Trunk([part.shape[-1] for part in x[:5]], width, layers, heads)
        self.of_project = nn.Linear(width, 3)  # compact, wait, deliver
        self.of_module = nn.Linear(width, 3)  # draft, prepare, integration test
        self.of_candidate = nn.Sequential(  # unit test, fix, integrate
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 3)
        )
        self.job = nn.Embedding(COMPACT + 4, width)
        self.target = nn.Linear(3 * width, width)
        self.link = nn.Linear(x.pair.shape[-1] + 4, width)
        self.pick = nn.Sequential(nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.worker, self.message = nn.Linear(width, 1), nn.Linear(width, len(MESSAGES))
        for layer in (self.of_project, self.of_module, self.of_candidate[2]):
            nn.init.normal_(layer.weight, std=0.01)

    def items(self, x: Inputs):
        """Log chances of the items, and what the next steps need."""
        project, module, worker, candidate = tokens = self.trunk(x)
        one, two = self.of_project(project), self.of_module(module)
        wide = module[:, :, None].expand_as(candidate)
        three = self.of_candidate(torch.cat([wide, candidate], dim=3))
        three = three.permute(0, 3, 1, 2).flatten(2)  # [run, 3, M * K]
        blocks = [two.transpose(1, 2).flatten(1), three[:, 0], three[:, 1], one[:, :1]]
        logits = torch.cat([*blocks, three[:, 2], one[:, 1:]], dim=1)
        return _logs(logits, x.items), tokens

    def workers(self, x: Inputs, tokens, item, links, can):
        t, rows = tables(item.device), torch.arange(len(item), device=item.device)
        project, modules, workers, candidates = tokens
        job, module, slot = t.job[item], t.module[item], t.slot[item]
        named = (job < COMPACT)[:, None]
        # An integration test is about the integrated candidate, column 3 of `look`.
        live = x.candidate[rows, module, :, 3].argmax(dim=1)
        slot = torch.where(job == JOIN, live, slot)
        exact = ((job == JOIN) | (job == UNIT) | (job == FIX))[:, None]
        target = [
            project,
            modules[rows, module] * named,
            candidates[rows, module, slot] * exact,
        ]
        target = self.job(job) + self.target(torch.cat(target, dim=1))
        pair = x.pair[rows, :, module] * named[..., None]
        links = self.link(torch.cat([pair, links.to(pair.dtype)], dim=2))
        mixed = self.pick(target[:, None] + workers + links)
        # An item that needs no worker gets the first one, with chance 1.
        first = torch.arange(can.shape[1], device=can.device) == 0
        can = can | (first & ~can.any(dim=1, keepdim=True))
        return _logs(self.worker(mixed)[..., 0], can), mixed

    def messages(self, mixed, worker, can):
        rows = torch.arange(len(worker), device=worker.device)
        return _logs(self.message(mixed[rows, worker]), can)

    def rate(self, x: Inputs, order: Order):
        """Log chance of each order, and the entropy of its three steps. The entropy
        of a later step counts only for the choice that was made before it."""
        items, tokens = self.items(x)
        workers, mixed = self.workers(x, tokens, order.item, order.link, order.who)
        messages = self.messages(mixed, order.worker, order.what)
        total = entropy = 0
        steps = (
            (items, order.item),
            (workers, order.worker),
            (messages, order.message),
        )
        for logs, chosen in steps:
            total = total + logs.gather(1, chosen[:, None])[:, 0]
            entropy = entropy - (logs.exp() * logs.clamp(min=-1e3)).sum(dim=1)
        return total, entropy

    @torch.no_grad()
    def act(
        self, view: View, x: Inputs, rng, heat=1.0, any_worker=False
    ) -> tuple[Order, torch.Tensor]:
        """Draws an order. `heat` 0 takes the most likely one at each step. With
        `any_worker`, a random worker that can do the job gets it."""

        def select(logs):
            if heat == 0:
                chosen = logs.argmax(dim=1)
            else:
                chances = (logs / heat).softmax(dim=1)
                chosen = torch.multinomial(chances, 1, generator=rng)[:, 0]
            return chosen, logs.gather(1, chosen[:, None])[:, 0]

        logs, tokens = self.items(x)
        item, first = select(logs)
        links, can = link(view, item), who(view, item)
        logs, mixed = self.workers(x, tokens, item, links, can)
        worker, second = select(logs)
        if any_worker:
            luck = torch.rand(can.shape, generator=rng, device=can.device)
            worker = (luck + can).argmax(dim=1)
        options = what(view, item, worker)
        message, third = select(self.messages(mixed, worker, options))
        order = Order(item, worker, message, can, options, links)
        return order, first + second + third


def describe(view: View, item, worker, message) -> Order:
    """An order of another director, with what the network needs to learn it."""
    can = who(view, item)
    worker = torch.where(can.any(dim=1), worker, 0)
    options = what(view, item, worker)
    return Order(item, worker, message, can, options, link(view, item))


def secrets(world: World) -> tuple[torch.Tensor, ...]:
    """What only the critic sees: numbers of the project, the modules, the candidates
    and the workers. The first one is the present score."""
    p, team = world.project, world.team
    right = world.live_state == RIGHT
    score = world.result().score
    numbers = [getattr(p, name) for name in _SECRET]
    left = ((world.end - world.now[:, None]) / team.speed).clamp(max=5)
    project = _stack(1, score, p.kinds, p.loss, *numbers)
    module = _stack(2, right, _one_hot(p.hard, 3))
    candidate = _one_hot(world.state, 6).float()
    outcome = _one_hot(world.outcome + 1, 7) * (world.job >= 0)[..., None]
    worker = _stack(
        2, team.skill, team.find, team.silent, left * (world.job >= 0), outcome
    )
    here = team.price.isfinite()[..., None]
    return project, module, candidate, worker * here


_SECRET = ("ripple", "mask", "bit", "gain", "overload", "copy", "family", "decay")
_SECRET += ("merge", "read", "mock")


def _with(x: Inputs, hidden) -> Inputs:
    names = ("project", "module", "candidate", "worker")
    more = zip(names, hidden, strict=True)
    return x._replace(**{n: torch.cat([getattr(x, n), h], dim=-1) for n, h in more})


class Critic(nn.Module):
    """The value of a state: the present score, and what still changes."""

    def __init__(self, x: Inputs, hidden, width=96, layers=2, heads=4):
        super().__init__()
        x = _with(x, hidden)
        self.trunk = Trunk([part.shape[-1] for part in x[:5]], width, layers, heads)
        self.value = nn.Linear(width, 1)
        nn.init.zeros_(self.value.weight)

    def forward(self, x: Inputs, hidden):
        change = self.value(self.trunk(_with(x, hidden))[0])[:, 0]
        return hidden[0][:, 0].float() + change.float()


class Learned(Director):
    """The network as a director. With `any_worker` it selects only the job, and a
    random free worker does it."""

    def __init__(self, net: Net, heat=1.0, seed=0, limit=None, any_worker=False):
        super().__init__({})
        self.net, self.heat, self.seed, self.limit = net, heat, seed, limit
        self.any_worker = any_worker

    def start(self, view):
        self.rng = torch.Generator(view.money.device).manual_seed(self.seed)

    def choose(self, view):
        x = look(view, self.belief)
        if self.limit is not None:
            x = x._replace(items=self.limit(view, x.items))
        with _fast(view.money.device):
            order, _ = self.net.act(view, x, self.rng, self.heat, self.any_worker)
        return order.item, order.worker, order.message


def _fast(device):
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


def random_teams(
    rng, runs: int, sizes=SIZES, strong=0.125, world=World, change=None
) -> World:
    """New projects, with small teams of mixed sizes. In a share `strong` of the runs,
    the strong model is alone. `world` can have other rules, and `change` can change
    the projects."""
    project, small = draw(rng, runs, PLACES)
    project = change(project) if change else project
    _, large = strong_team(rng, project, PLACES)
    alone = torch.rand(runs, generator=rng, device=rng.device) < strong
    team = Team(
        *(
            torch.where(alone.view(-1, *[1] * (a.dim() - 1)), b, a)
            for a, b in zip(small, large, strict=True)
        )
    )
    choice = torch.randint(len(sizes), (runs,), generator=rng, device=rng.device)
    size = torch.tensor(sizes, device=rng.device)[choice].masked_fill(alone, 1)
    missing = torch.arange(PLACES, device=rng.device) >= size[:, None]
    team = team._replace(price=team.price.masked_fill(missing, torch.inf))
    return world(project, team, rng)


def _put(thing, rows, new, these):
    """Writes runs of `new` over runs of `thing`, in its tensors and what it holds."""
    if isinstance(thing, torch.Tensor):
        thing[rows] = new[these]
    elif isinstance(thing, tuple):
        for a, b in zip(thing, new, strict=True):
            _put(a, rows, b, these)
    elif isinstance(thing, World | Belief):
        for name, value in vars(thing).items():
            _put(value, rows, getattr(new, name), these)


class Runs:
    """Projects that are played side by side. Each one that ends makes place for a
    new one."""

    def __init__(self, make, runs: int):
        self.make, self.runs = make, runs
        self.world, self.belief = self._fresh()
        self.pool, self.used = self._fresh(), 0
        self.view = self.world.view()
        self.total = torch.zeros(runs, device=self.world.device)
        self.finished = []  # objectives of the projects that ended

    def _fresh(self):
        world = self.make(self.runs)
        belief = Belief(world.view())
        # The index makes copies, so that no two tables share their memory.
        rows = torch.arange(self.runs, device=world.device)
        return keep(world, rows), keep(belief, rows)

    def step(self, item, worker, message):
        """One order for each run. Gives the rewards, and the runs that ended."""
        world, p = self.world, self.world.project
        money, now = world.money.clone(), world.now.clone()
        world.step(item, worker, message, self.belief.trust())
        reward = -points(money - world.money, world.now - now, p.hour)
        done = world.done.clone()
        rows = done.nonzero()[:, 0]
        if len(rows):
            reward[rows] += world.result().score[rows]
        self.total += reward
        if len(rows):
            self.finished.append(self.total[rows])
            self.total[rows] = 0
            if self.used + len(rows) > self.runs:
                self.pool, self.used = self._fresh(), 0
            these = torch.arange(self.used, self.used + len(rows), device=rows.device)
            self.used += len(rows)
            # Others can still hold the tables of the last view, so write into copies.
            world.project, world.team = _copy(world.project), _copy(world.team)
            self.belief.view = _copy(self.belief.view)
            _put(world, rows, self.pool[0], these)
            _put(self.belief, rows, self.pool[1], these)
        self.view = world.view()
        self.belief.update(self.view)
        return reward, done


def _copy(values):
    return type(values)(*(v.clone() for v in values))


def _half(values):
    return type(values)(*(v.half() if v.is_floating_point() else v for v in values))


def _float(values):
    return type(values)(*(v.float() if v.is_floating_point() else v for v in values))


def _join(steps):
    return type(steps[0])(*(torch.cat(parts) for parts in zip(*steps, strict=True)))


def _some(values, rows):
    return type(values)(*(v[rows] for v in values))


class Teacher:
    """The best tuned heuristic, with the settings of the nearest team size, limit and
    value of an hour. The strong model takes only settings that were tuned for it."""

    def __init__(self, tuned: dict[tuple[str, float, float], dict], device):
        teams, limits, hours = zip(*tuned, strict=True)
        self.strong = torch.tensor(["strong" in t for t in teams], device=device)
        if self.strong.all() or not self.strong.any():
            raise ValueError("needs settings of small teams and of strong 1")
        sizes = [int(t.removeprefix("strong ")) for t in teams]
        # The size decides first: limits and hours are never 100 apart on a log scale.
        self.cases = torch.stack(
            [
                100 * torch.tensor(sizes, device=device),
                torch.tensor(limits, device=device).log(),
                torch.tensor(hours, device=device).log(),
            ],
            dim=1,
        )
        self.table = {
            name: torch.tensor([s[name] for s in tuned.values()], device=device)
            for name in next(iter(tuned.values()))
        }

    def __call__(self, view: View, belief: Belief):
        size = view.price.isfinite().sum(dim=1)
        case = [100 * size, view.full_money.log(), view.hour.log()]
        far = (torch.stack(case, dim=1)[:, None] - self.cases).abs().sum(dim=2)
        strong = view.tier[:, [0]] == STRONG
        nearest = far.masked_fill(strong != self.strong, torch.inf).argmin(dim=1)
        director = Adaptive({name: v[nearest] for name, v in self.table.items()})
        director.belief = belief
        item, worker, message = director.choose(view)
        fits = what(view, item, worker).gather(1, message[:, None])[:, 0]
        return item, worker, torch.where(fits, message, 0)


def copy_heuristic(
    net, runs: Runs, teacher, rng, updates, steps=16, batch=4096, say=print
):
    """The network learns the orders of the heuristic, in states of both."""
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    device = runs.world.device
    plan = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 1e-3, total_steps=updates * max(1, runs.runs * steps // batch)
    )
    for update in range(updates):
        # The share of runs that the network directs goes from 0 to 0.9.
        own = torch.rand(runs.runs, generator=rng, device=device)
        own = own < 0.9 * min(1.0, 2 * update / updates)
        seen, wanted = [], []
        for _ in range(steps):
            view = runs.view
            x = look(view, runs.belief)
            item, worker, message = teacher(view, runs.belief)
            label = describe(view, item, worker, message)
            seen.append(_half(x))
            wanted.append(_half(label))
            with _fast(device):
                order, _ = net.act(view, x, rng)
            mixed = [
                torch.where(own, a, b) for a, b in zip(order[:3], label, strict=False)
            ]
            runs.step(*mixed)
        seen, wanted = _join(seen), _join(wanted)
        losses = []
        for rows in torch.randperm(len(seen.real), generator=rng, device=device).split(
            batch
        ):
            if len(rows) < batch and len(seen.real) > batch:
                continue
            with _fast(device):
                logs, _ = net.rate(
                    _float(_some(seen, rows)), _float(_some(wanted, rows))
                )
            loss = -logs.clamp(min=-20).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            if plan.last_epoch < plan.total_steps - 1:
                plan.step()
            losses.append(loss.detach())
        if update % 25 == 0 or update == updates - 1:
            say(f"copy {update}: {torch.stack(losses).mean().item():.3f}")


class Settings(NamedTuple):
    updates: int = 600
    steps: int = 96
    batch: int = 8192
    epochs: int = 2
    rate: float = 3e-4
    last_rate: float = 3e-5
    clip: float = 0.2
    entropy: float = 0.003
    smooth: float = 0.97  # lambda of GAE. There is no discount.
    most_change: float = 0.03  # stop the epochs at this KL
    only_critic: int = 20  # updates before the policy starts to change
    groups: int = 4  # parts of a batch, each with teams of similar size
    stop: int | None = None  # updates to do, if not all of the plan


def collect(runs: Runs, net, critic, rng, steps):
    """Plays, and gives inputs, orders, log chances, advantages and returns."""
    device = runs.world.device
    seen, hidden, orders, logs, values, rewards, ends = [], [], [], [], [], [], []

    def value(x, h):
        with _fast(device), torch.no_grad():
            return critic(x, h)

    for _ in range(steps):
        x, h = look(runs.view, runs.belief), secrets(runs.world)
        with _fast(device):
            order, log = net.act(runs.view, x, rng)
        values.append(value(x, h))
        reward, done = runs.step(*order[:3])
        seen.append(_half(x))
        hidden.append(tuple(part.half() for part in h))
        orders.append(_half(order))
        logs.append(log)
        rewards.append(reward)
        ends.append(done)
    values.append(value(look(runs.view, runs.belief), secrets(runs.world)))
    return seen, hidden, orders, logs, values, rewards, ends


def advantages(values, rewards, ends, smooth):
    """GAE without a discount. `values` has one more step than the others."""
    gains, gain = [], torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        goes_on = (~ends[t]).float()
        surprise = rewards[t] + goes_on * values[t + 1] - values[t]
        gain = surprise + smooth * goes_on * gain
        gains.append(gain)
    return gains[::-1]


def _groups(seen: Inputs, orders: Order, hidden, rows, count):
    """The rows in groups with teams of similar size, without the places that are empty
    in the whole group. This changes only the speed. The sizes are multiples of 5: each
    size is compiled once, so there must be few."""
    here = seen.here[rows]
    last = (here * torch.arange(1, here.shape[1] + 1, device=rows.device)).amax(dim=1)
    last, by_size = last.sort()
    groups = []
    for some, sizes in zip(rows[by_size].chunk(count), last.chunk(count), strict=True):
        w = slice(-(-int(sizes[-1]) // 5) * 5)
        x, order = _float(_some(seen, some)), _float(_some(orders, some))
        x = x._replace(worker=x.worker[:, w], pair=x.pair[:, w], here=x.here[:, w])
        order = order._replace(who=order.who[:, w], link=order.link[:, w])
        *h, workers = (part[some].float() for part in hidden)
        groups.append((some, x, order, (*h, workers[:, w])))
    return groups


def train(net, critic, runs: Runs, rng, s: Settings = Settings(), after=None):
    """PPO. `after(update, numbers)` is called after each update."""
    device = runs.world.device
    policy_step = torch.optim.AdamW(net.parameters(), lr=s.rate, weight_decay=1e-4)
    critic_step = torch.optim.AdamW(critic.parameters(), lr=1e-3, weight_decay=1e-4)
    rate_orders, judge = net.rate, critic.forward
    if device.type == "cuda":
        # Up to 4 sizes for each of the two. After 8 the default is to compile no more.
        torch._dynamo.config.recompile_limit = 32
        rate_orders = torch.compile(rate_orders, dynamic=False)
        judge = torch.compile(judge, dynamic=False)
    for update in range(s.stop or s.updates):
        part = update / s.updates
        rate = s.rate + (s.last_rate - s.rate) * part
        policy_step.param_groups[0]["lr"] = rate
        critic_step.param_groups[0]["lr"] = min(1e-3, 3 * rate)
        seen, hidden, orders, logs, values, rewards, ends = collect(
            runs, net, critic, rng, s.steps
        )
        gains = advantages(values, rewards, ends, s.smooth)
        goals = torch.cat([g + v for g, v in zip(gains, values, strict=False)])
        old_values, gain, old = (
            torch.cat(values[:-1]),
            torch.cat(gains),
            torch.cat(logs),
        )
        left = (goals - old_values).var() / goals.var().clamp(min=1e-9)
        gain = (gain - gain.mean()) / (gain.std() + 1e-8)
        seen, orders = _join(seen), _join(orders)
        hidden = tuple(torch.cat(parts) for parts in zip(*hidden, strict=True))
        frozen, change, spread = (
            update < s.only_critic,
            torch.zeros(()),
            torch.zeros(()),
        )
        for _ in range(s.epochs):
            changes = []
            for rows in torch.randperm(len(old), generator=rng, device=device).split(
                s.batch
            ):
                groups = _groups(seen, orders, hidden, rows, s.groups)
                critic_step.zero_grad()
                for some, x, _, h in groups:
                    with _fast(device):
                        value = judge(x, h)
                    error = (value - goals[some]).square().sum() / len(rows)
                    error.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                critic_step.step()
                if frozen:
                    continue
                policy_step.zero_grad()
                moved = spread = 0
                for some, x, order, _ in groups:
                    with _fast(device):
                        log, entropy = rate_orders(x, order)
                    ratio = (log - old[some]).exp()
                    near = ratio.clamp(1 - s.clip, 1 + s.clip)
                    worst = torch.minimum(ratio * gain[some], near * gain[some])
                    bonus = s.entropy * (1 - part) * entropy
                    loss = -(worst + bonus).sum() / len(rows)
                    loss.backward()
                    far = (ratio - 1 - (log - old[some])).detach()
                    moved = moved + far.sum() / len(rows)
                    spread = spread + entropy.detach().sum() / len(rows)
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                policy_step.step()
                changes.append(moved)
            if changes:
                change = torch.stack(changes).mean()
                if change > s.most_change:
                    break
        # Without this, the next play needs its memory at the same time as this one.
        del seen, orders, hidden, groups, x, h
        if after is not None:
            count = torch.stack(ends).sum()
            numbers = dict(projects=count, unexplained=left)
            numbers |= dict(change=change, entropy=spread)
            if runs.finished:
                numbers["objective"] = torch.cat(runs.finished).mean()
            runs.finished.clear()
            after(update, {k: float(v) for k, v in numbers.items()})


def make(rng, width=96, layers=3, teams=random_teams):
    """A new policy and its critic, for the shapes of the numbers above."""
    world = teams(rng, 4)
    x = look(world.view(), Belief(world.view()))
    net = Net(x, width, layers).to(world.device)
    return net, Critic(x, secrets(world), width, max(1, layers - 1)).to(world.device)


def save(net: Net, path) -> None:
    torch.save({"shape": net.shape, "weights": net.state_dict()}, path)


def load(path, device) -> Net:
    saved = torch.load(path, map_location=device, weights_only=True)
    rng = torch.Generator(device).manual_seed(0)
    world = random_teams(rng, 4)
    net = Net(look(world.view(), Belief(world.view())), **saved["shape"]).to(device)
    net.load_state_dict(saved["weights"])
    return net
