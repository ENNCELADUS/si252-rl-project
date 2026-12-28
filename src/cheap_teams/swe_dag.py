"""The world of the SWE simulation: many cheap models build one software project.

docs/swe/design.md describes it. A `World` plays many projects at once. All tables have
the runs as their first axis. Then: M modules, K candidates of a module, N workers.
A director sees only `World.view()`. `Project` and `Team` also hold the hidden values.
"""

from functools import lru_cache
from itertools import product
from typing import NamedTuple

import torch

from cheap_teams.lead import more_odds

M, K = 16, 3
# States of a candidate. INTERFACE is B2 in the design, and nobody finds HIDDEN.
EMPTY, RIGHT, SIMPLE, LOGIC, INTERFACE, SPEED, HIDDEN = range(-1, 6)
# Jobs. JOIN is the integration test. The ones after COMPACT need no worker.
DRAFT, PREPARE, JOIN, UNIT, FIX, COMPACT, INTEGRATE, WAIT, DELIVER = range(9)
NONE, CLEAN, BUG = range(3)  # verdicts
BIT, SUMMARY, FULL = range(3)  # levels of a message
WHICH = ("newest 1", "newest 3", "trusted 1", "trusted 3", "all")

# One item for each job and its target. The items of a draft are the first M numbers.
_ITEMS = [(job, m, 0) for job in (DRAFT, PREPARE, JOIN) for m in range(M)]
_ITEMS += [(job, m, k) for job in (UNIT, FIX) for m in range(M) for k in range(K)]
_ITEMS += [(COMPACT, 0, 0)]
_ITEMS += [(INTEGRATE, m, k) for m in range(M) for k in range(K)]
_ITEMS += [(WAIT, 0, 0), (DELIVER, 0, 0)]
ITEM = {item: index for index, item in enumerate(_ITEMS)}
MESSAGES = [(None, None), *product((BIT, SUMMARY, FULL), WHICH)]
MESSAGE = {message: index for index, message in enumerate(MESSAGES)}

# Compared with a draft: draft, prepare, integration test, unit test, fix, compact.
SIZE = (1.0, 0.5, 0.5, 0.4, 0.5, 0.1)  # price
LENGTH = (1.0, 0.7, 0.7, 0.6, 0.7, 0.2)  # minutes
LATE = 3.0  # a job stops after this many times its median minutes
RAMP_UP = 0.25  # more minutes in an unknown module, compared with a draft
# Tokens of a context: at the start, for each job, for the ramp-up and for one post.
FRESH, GROWTH, RAMP_TOKENS = 4_000, (12_000, 8_000, 8_000, 8_000, 8_000), 6_000
POST = (20, 300, 1_500)
LONG, MOST = 32_000, 128_000  # the unit of the loss of quality, the longest context
COPY = (0.0, 0.25, 1.0)  # copying and overload of a level, compared with full posts
LOAD = (0.0, 0.5, 1.0)

STRONG = 3  # the tier of Fable. 0, 1 and 2 are the best small, middle and nano models.
# For the small tiers: dollars for a draft, how many times weaker (in odds) than the
# best small model, median minutes of a draft, false alarms, chance to find a bug that
# is not special. The first three are on a log scale.
TIERS = {
    "price": [(0.08, 0.2), (0.05, 0.075), (0.018, 0.027)],
    "odds": [(1, 1), (1.5, 2), (2, 3)],
    "minutes": [(3, 20)] * 3,
    "false": [(0.1, 0.3), (0.05, 0.25), (0.2, 0.4)],
    "find": [(0.2, 0.5), (0.05, 0.4), (0.05, 0.4)],
}
# How many times weaker (in odds) than Fable the best small model is, in easy, medium
# and hard modules. Log scale, for each worker.
GAPS = [(1.5, 2), (3, 5), (10, 50)]
# The tiers of the workers. A team of n workers has the first n, so teams are nested.
_POOL = [0, 0, 1, 1, 2, 0, 1, 1, 2, 2, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2]
FAILED = 0.02  # chance that a call fails, for each job
DOLLAR = 0.1  # points for a dollar
RANGES = {
    "strong": [(0.95, 0.99), (0.7, 0.9), (0.3, 0.6)],  # skill: easy, medium, hard
    "strong price": (2.5, 3.5),  # dollars for a draft
    "strong minutes": (6, 11),  # log scale
    "strong false": (0.0, 0.4),
    "strong find": (0.4, 0.9),
    "strong silent": (0.0, 0.1),
    "limit": (6, 200),  # dollars, log scale
    "hour": (0.7, 20),  # points for an hour, log scale
    "simple": (0.4, 0.9),  # chance to find a simple bug
    "special": (0.5, 0.9),  # the same for a kind that a specialist is good at
    "silent": (0.0, 0.4),  # no result
    "spread": (0.5, 0.8),  # log-sd of the minutes
    "ripple": (0.1, 0.6),
    "mask": (0.3, 0.9),
    "bit": (1.0, 1.5),  # odds factor of a fix that knows only the verdicts
    "gain": (2.0, 6.0),  # the same with all details
    "loss": [(0.2, 0.7), (0.0, 0.2)],  # a summary and a full post without the detail
    "overload": (0.02, 0.3),
    "copy": (0.02, 0.3),
    "family": (0.1, 0.6),
    "decay": (0.0, 1.0),
    "merge": (1.0, 1.5),  # odds factor of a fix that sees other candidates
    "read": (1.0, 2.0),  # odds factor of a test that reads posts
    "mock": (1.0, 2.0),  # odds factor of a unit test with mocks
    "rate": (1_000, 4_000),  # tokens of messages for each minute
}


class Project(NamedTuple):
    real: torch.Tensor  # [M]: False for the places that a small project does not use
    parents: torch.Tensor  # [M, M]: is u a direct parent of v? Rows are v.
    ancestors: torch.Tensor  # [M, M]
    layer: torch.Tensor  # [M]
    value: torch.Tensor  # [M], sum 1
    guess: torch.Tensor  # [M]: public guess of the difficulty
    money: torch.Tensor  # the limit in dollars
    hour: torch.Tensor  # points for an hour
    rate: torch.Tensor
    # Hidden from here on. RANGES explains the last ones.
    hard: torch.Tensor  # [M]: 0 to 2
    kinds: torch.Tensor  # [5]: shares of the bugs
    strong: torch.Tensor  # [3]: skill of the strong model
    strong_price: torch.Tensor
    ripple: torch.Tensor
    mask: torch.Tensor
    bit: torch.Tensor
    gain: torch.Tensor
    loss: torch.Tensor  # [2]
    overload: torch.Tensor
    copy: torch.Tensor
    family: torch.Tensor
    decay: torch.Tensor
    merge: torch.Tensor
    read: torch.Tensor
    mock: torch.Tensor


class Team(NamedTuple):
    tier: torch.Tensor  # [N]
    family: torch.Tensor  # [N]
    price: torch.Tensor  # [N]: dollars for a draft with an empty context
    rating: torch.Tensor  # [N]: public guess of the log odds against the strong model
    # Hidden from here on.
    skill: torch.Tensor  # [N, 3]
    find: torch.Tensor  # [N, 6]: chance to report a bug in each state
    silent: torch.Tensor  # [N]
    speed: torch.Tensor  # [N]: median minutes of a draft
    spread: torch.Tensor  # [N]


class View(NamedTuple):
    """What each director sees."""

    real: torch.Tensor
    parents: torch.Tensor
    ancestors: torch.Tensor
    layer: torch.Tensor
    value: torch.Tensor
    guess: torch.Tensor
    full_money: torch.Tensor  # the limit
    hour: torch.Tensor  # points for an hour
    rate: torch.Tensor
    tier: torch.Tensor
    family: torch.Tensor
    price: torch.Tensor
    rating: torch.Tensor
    money: torch.Tensor  # what is left
    now: torch.Tensor  # minutes since the start
    channel: torch.Tensor  # minutes until the channel is free
    exists: torch.Tensor  # [M, K]
    writing: torch.Tensor  # [M, K]: a job makes a new version now
    stale: torch.Tensor  # [M, K]: a parent changed after the start of this version
    version: torch.Tensor  # [M, K]
    author: torch.Tensor  # [M, K]
    verdicts: torch.Tensor  # [M, K, N, 3]: counts for this version
    post_time: torch.Tensor  # [M, K, N]: last post of a worker on it, or -1
    post_bug: torch.Tensor  # [M, K, N]
    live: torch.Tensor  # [M]: the integrated candidate, or -1
    same: torch.Tensor  # [M]: is the integrated version still the newest one?
    mocks: torch.Tensor  # [M]
    preparing: torch.Tensor  # [M]
    job: torch.Tensor  # [N]: -1 for a free worker
    module: torch.Tensor  # [N]: target of the job that runs
    slot: torch.Tensor  # [N]
    message: torch.Tensor  # [N]: message of the job that runs
    since: torch.Tensor  # [N]: minutes since its start
    context: torch.Tensor  # [N]: tokens
    known: torch.Tensor  # [N, M]: modules in the context
    length: torch.Tensor  # [N, M]: tokens at the start of a job, with the ramp-up
    cost: torch.Tensor  # [N, M]: dollars for a draft now
    done_jobs: torch.Tensor  # [N, 6]: finished jobs of each kind
    failed_jobs: torch.Tensor  # [N, 6]: those without a result
    pace: torch.Tensor  # [N, 2]: minutes and LENGTH of all jobs with a result
    items: torch.Tensor  # [ITEM]: allowed items
    open: torch.Tensor  # [ITEM]: the same with enough money and short contexts


class Result(NamedTuple):
    score: torch.Tensor
    money: torch.Tensor  # dollars
    minutes: torch.Tensor
    objective: torch.Tensor
    cut: torch.Tensor  # did the guard end it?


class _Tables(NamedTuple):
    job: torch.Tensor  # [ITEM]
    module: torch.Tensor
    slot: torch.Tensor
    level: torch.Tensor  # [MESSAGES], -1 for no message
    which: torch.Tensor
    size: torch.Tensor
    length: torch.Tensor
    growth: torch.Tensor
    post: torch.Tensor
    copy: torch.Tensor
    load: torch.Tensor


@lru_cache
def tables(device) -> _Tables:
    job, module, slot = torch.tensor(_ITEMS, device=device).T
    level = [-1 if name is None else name for name, _ in MESSAGES]
    which = [-1 if name is None else WHICH.index(name) for _, name in MESSAGES]
    ints = [torch.tensor(values, device=device) for values in (level, which)]
    rest = (SIZE, LENGTH, (*GROWTH, 0), POST, COPY, LOAD)
    floats = [torch.tensor(v, device=device, dtype=torch.float32) for v in rest]
    return _Tables(job, module, slot, *ints, *floats)


def points(dollars, minutes, hour):
    """The price of money and time, as a part of the score from 0 to 1."""
    return (DOLLAR * dollars + hour * minutes / 60) / 100


def _between(rng, low_high, *shape):
    low, high = torch.tensor(low_high, device=rng.device).float().unbind(-1)
    return low + (high - low) * torch.rand(shape, generator=rng, device=rng.device)


def _log_between(rng, low_high, *shape):
    logs = torch.tensor(low_high, dtype=torch.float32).log().tolist()
    return _between(rng, logs, *shape).exp()


def _top(score, among, count):
    """The `count` highest scores of the last axis, only `among` these places."""
    order = score.masked_fill(~among, -1.0).argsort(dim=-1, descending=True)
    return (order.argsort(dim=-1) < count) & among


def _draw_graph(rng, runs):
    """Modules in the order of their layers, with 1 or 2 hubs of at least 4 children."""
    device, rows = rng.device, torch.arange(runs, device=rng.device)

    def random(*shape):
        return torch.rand((runs, *shape), generator=rng, device=device)

    size = 10 + (random() * 7).long()
    layers = 3 + (random() * 4).long()
    place = torch.arange(M, device=device).expand(runs, M)
    real = place < size[:, None]
    # The first modules take one layer each, so no layer is empty.
    layer = (random(M) * layers[:, None]).long()
    layer = torch.where(place < layers[:, None], place, layer)
    layer = layer.masked_fill(~real, 99).sort(dim=1).values
    earlier = (layer[:, None] < layer[:, :, None]) & real[:, :, None] & real[:, None]
    # Rank the possible parents. First the hubs, then one parent from the layer
    # before, so that each layer is really later.
    before = earlier & (layer[:, None] == layer[:, :, None] - 1)
    rank = random(M, M) + 5.0 * _top(random(M, M), before, 1)
    can = earlier.sum(dim=1) >= 4
    for chance in (1.0, 0.5):
        hub = (random(M) * can).argmax(dim=1)
        used = can.any(dim=1) & (random() < chance)
        child = _top(random(M), earlier[rows, :, hub], 4) & used[:, None]
        rank[rows, :, hub] += 10.0 * child
        can = can.clone()
        can[rows, hub] = False
    needed = ((rank >= 5.0) & earlier).sum(dim=2)
    count = torch.maximum(1 + (random(M) * 3).long(), needed)
    parents = _top(rank, earlier, count[..., None])
    ancestors = parents.clone()
    for _ in range(3):  # at most 6 layers, so 3 doublings reach all ancestors
        ancestors |= (ancestors.float() @ ancestors.float()) > 0
    return real, parents, ancestors, layer.masked_fill(~real, 0)


def draw(rng: torch.Generator, runs: int, workers: int) -> tuple[Project, Team]:
    """Random projects and their teams. The project does not depend on `workers`, and
    a small team is the start of a large one."""
    project = _draw_project(rng, runs)
    team = _draw_team(rng, project)
    return project, Team(*(values[:, :workers] for values in team))


def _draw_project(rng, runs):
    device = rng.device

    def one(name, *shape):
        return _between(rng, RANGES[name], runs, *shape)

    def random(*shape):
        return torch.rand((runs, *shape), generator=rng, device=device)

    def shares(*shape):  # uniform over all shares that add up to 1
        return -random(*shape).clamp(min=1e-9).log()

    real, parents, ancestors, layer = _draw_graph(rng, runs)
    value, kinds = shares(M) * real, shares(5)
    hard = (random(M) * 3).long()
    other = (hard + 1 + (random(M) < 0.5) * 1) % 3
    strong_price = one("strong price")
    return Project(
        real=real,
        parents=parents,
        ancestors=ancestors,
        layer=layer,
        value=value / value.sum(dim=1, keepdim=True),
        guess=torch.where(random(M) < 0.7, hard, other),
        money=_log_between(rng, RANGES["limit"], runs),
        hour=_log_between(rng, RANGES["hour"], runs),
        hard=hard,
        kinds=kinds / kinds.sum(dim=1, keepdim=True),
        strong=one("strong", 3),
        strong_price=strong_price,
        loss=one("loss", 2),
        **{
            name: one(name)
            for name in Project._fields
            if name in RANGES and name not in ("strong", "loss", "hour")
        },
    )


def _draw_team(rng, project):
    device, runs, workers = rng.device, len(project.money), len(_POOL)
    tier = torch.tensor(_POOL, device=device).expand(runs, workers)

    def one(name, *shape):
        return _between(rng, RANGES[name], runs, workers, *shape)

    def random(*shape):
        return torch.rand((runs, workers, *shape), generator=rng, device=device)

    def by_tier(name, how=_between):
        table = torch.stack([how(rng, pair, runs, workers) for pair in TIERS[name]])
        return table.gather(0, tier[None])[0]

    false, weaker = by_tier("false"), by_tier("odds", _log_between)
    gaps = [_log_between(rng, pair, runs, workers) for pair in GAPS]
    weaker_here = weaker[..., None] * torch.stack(gaps, dim=-1)
    find = torch.stack([by_tier("find") for _ in range(6)], dim=-1)
    find[..., SIMPLE] = one("simple")
    # A specialist is good at one or two of the three special kinds.
    many = 1 + (random(1) < 0.5) * 1
    good = _top(random(3), (tier > 0)[..., None].expand(runs, workers, 3), many)
    three = find[..., LOGIC : SPEED + 1]
    find[..., LOGIC : SPEED + 1] = torch.where(good, one("special", 3), three)
    find = torch.maximum(find, false[..., None])
    find[..., RIGHT] = find[..., HIDDEN] = false
    noise = torch.randn((runs, workers), generator=rng, device=device)
    return Team(
        tier=tier,
        family=(random() * 4).long(),
        price=by_tier("price", _log_between),
        rating=0.3 * noise - weaker.log(),
        skill=more_odds(project.strong[:, None], 1 / weaker_here),
        find=find,
        silent=1 - (1 - one("silent")) * (1 - FAILED),
        speed=by_tier("minutes", _log_between),
        spread=one("spread"),
    )


def strong_team(rng: torch.Generator, project: Project, copies: int = 1):
    """The same projects, and `copies` of one strong model."""
    runs = len(project.money)

    def same(name, *shape, how=_between):
        values = how(rng, RANGES[name], runs, 1, *shape)
        return values.expand(-1, copies, *shape).clone()

    false = same("strong false")
    find = torch.maximum(same("strong find", 6), false[..., None])
    find[..., RIGHT] = find[..., HIDDEN] = false
    tier = torch.full((runs, copies), STRONG, device=rng.device)
    team = Team(
        tier=tier,
        family=torch.zeros_like(tier),
        price=project.strong_price[:, None].expand(-1, copies),
        rating=torch.zeros((runs, copies), device=rng.device),
        skill=project.strong[:, None].expand(-1, copies, -1),
        find=find,
        silent=1 - (1 - same("strong silent")) * (1 - FAILED),
        speed=same("strong minutes", how=_log_between),
        spread=same("spread"),
    )
    return project, team


def _factor(tokens):
    """Price of a job with this context, compared with a draft at its list price."""
    return 0.4 + 0.6 * tokens / 12_000


def compact_price(price, context) -> torch.Tensor:
    """A compact reads the full context once."""
    return price * SIZE[COMPACT] * _factor(context)


def who(view: View, item) -> torch.Tensor:
    """[run, N]: the workers that can do this item. None if it needs no worker."""
    t, rows = tables(item.device), torch.arange(len(item), device=item.device)
    job = t.job[item]
    size = t.size[job.clamp(max=COMPACT)][:, None]
    compact = (job == COMPACT)[:, None]
    price = view.cost[rows, :, t.module[item]] * size
    price = torch.where(compact, compact_price(view.price, view.context), price)
    fits = torch.where(compact, view.context > FRESH, view.context < MOST)
    money = view.money[:, None] + 1e-9
    return (view.job < 0) & fits & (price <= money) & (job <= COMPACT)[:, None]


def _posts_of(view, item):
    """[run, N]: which workers have a post about the target of this item."""
    t, rows = tables(item.device), torch.arange(len(item), device=item.device)
    job, module = t.job[item], t.module[item]
    slot = torch.where(job == JOIN, view.live[rows, module].clamp(min=0), t.slot[item])
    reads = (job == JOIN) | (job == UNIT) | (job == FIX)
    return (view.post_time[rows, module, slot] >= 0) & reads[:, None]


def what(view: View, item, worker) -> torch.Tensor:
    """[run, MESSAGES]: the messages that this worker can get for this item."""
    t, rows = tables(item.device), torch.arange(len(item), device=item.device)
    count = _posts_of(view, item).sum(dim=1)[:, None]
    most = torch.tensor([1, 3, 1, 3, 10**6, 0], device=item.device)[t.which]
    tokens = torch.minimum(count, most) * t.post[t.level]
    length = view.length[rows, worker, t.module[item]][:, None] + tokens
    size = t.size[t.job[item].clamp(max=COMPACT)][:, None]
    price = view.price[rows, worker][:, None] * size
    price = price * _factor(length)
    can = (count > 0) & (price <= view.money[:, None] + 1e-9)
    return can | (t.level < 0)


def chosen_posts(time, trust, which):
    """[n, N]: the posts that a message has. `time` is below 0 without a post."""
    trusted = ((which == 2) | (which == 3))[:, None]
    # Trust can be negative, so shift it. The newest post decides a tie.
    trust = trust - trust.amin(dim=1, keepdim=True) + 1e-5 * time / World.guard
    most = torch.tensor([1, 3, 1, 3, 10**6, 0], device=time.device)[which]
    return _top(torch.where(trusted, trust, time), time >= 0, most[:, None])


class World:
    """Plays a batch of projects. The director gives one order for each run at a time,
    and the clock moves only with WAIT."""

    guard = 24 * 60  # minutes. It only stops a director that never delivers.

    def __init__(self, project: Project, team: Team, rng: torch.Generator):
        self.project, self.team, self.rng = project, team, rng
        self.runs, self.workers = n = team.price.shape
        device = self.device = project.money.device

        def full(value, *shape, kind=torch.long):
            return torch.full((self.runs, *shape), value, dtype=kind, device=device)

        def no(*shape):
            return full(False, *shape, kind=torch.bool)

        def zero(*shape):
            return full(0.0, *shape, kind=torch.float32)

        self.near = project.parents | project.parents.transpose(1, 2)
        self.near |= torch.eye(M, dtype=torch.bool, device=device)
        self.money, self.now, self.channel = project.money.clone(), zero(), zero()
        self.done, self.cut = no(), no()
        self.state, self.version = full(EMPTY, M, K), full(0, M, K)
        self.author = full(-1, M, K)
        self.writing, self.stale = no(M, K), no(M, K)
        # A parent changed during the job that writes, and this broke its version.
        self.crossed, self.broken = no(M, K), no(M, K)
        self.verdicts = full(0, M, K, n[1], 3)
        self.post_time = full(-1.0, M, K, n[1], kind=torch.float32)
        self.post_bug, self.post_true = no(M, K, n[1]), no(M, K, n[1])
        self.live, self.live_state = full(-1, M), full(EMPTY, M)
        self.same, self.locked = no(M), no(M)
        self.mocks, self.preparing = no(M), no(M)
        self.context = full(float(FRESH), n[1], kind=torch.float32)
        self.known = no(n[1], M)
        self.job, self.at = full(-1, n[1]), full(0, n[1], 3)  # module, slot, version
        self.message = full(0, n[1])
        # Hidden until the job ends: the result, and if a report is about a real bug.
        self.outcome, self.real_bug = full(0, n[1]), no(n[1])
        self.start = zero(n[1])
        self.end = full(torch.inf, n[1], kind=torch.float32)
        self.done_jobs, self.failed_jobs = full(0, n[1], 6), full(0, n[1], 6)
        self.pace = zero(n[1], 2)
        # Drafts of one family can share their luck: if they do, and the two draws.
        self.together = self._random(self.runs, M, 4) < project.family[:, None, None]
        self.luck = self._random(self.runs, M, 4, 2)

    def keep(self, rows):
        vars(self).update({k: keep(v, rows) for k, v in vars(self).items()})
        self.runs = len(self.done)

    def _random(self, *shape):
        return torch.rand(shape, generator=self.rng, device=self.device)

    def knows(self):
        """[run, N, M]: no ramp-up, because of this module or a direct neighbor."""
        return (self.known.float() @ self.near.float()) > 0

    def length(self):
        return self.context[..., None] + RAMP_TOKENS * ~self.knows()

    def cost(self):
        """[run, N, M]: dollars for a draft now, without messages."""
        return self.team.price[..., None] * _factor(self.length())

    def items(self, cost=None, rich=False):
        """[run, item]: what the rules and the money allow. `rich` leaves out the money
        and the full contexts, because a compact can change both."""
        cost = self.cost() if cost is None else cost
        t, real, exists = tables(self.device), self.project.real, self.state != EMPTY
        money = self.money[:, None, None] + 1e-9
        if rich:
            money = torch.full_like(money, 1e30)
        ready = exists & ~self.writing
        bug = self.verdicts[..., BUG].sum(dim=3) > 0
        slots = torch.arange(K, device=self.device)
        is_live = (self.live[..., None] == slots) & self.same[..., None]
        ancestors_on = (~self.project.ancestors | (self.live >= 0)[:, None]).all(dim=2)
        free = self.job < 0
        able = (free & (rich | (self.context < MOST)))[..., None]
        low = cost.masked_fill(~able, torch.inf).amin(dim=1)[..., None]
        pay = low * t.size <= money  # [run, M, job]
        # A test tells nothing useful if the module has only this integrated version
        # and there is no money for a fix.
        only = is_live.any(dim=2) & ((exists | self.writing).sum(dim=2) == 1)
        fix = cost.amin(dim=1)[..., None] * t.size[FIX]
        useful = ~only[..., None] | (low * t.size + fix <= money)
        compact = compact_price(self.team.price, self.context) <= money[..., 0]
        compact &= free & (self.context > FRESH)
        blocks = [
            real & (~exists & ~self.writing).any(dim=2) & pay[..., DRAFT],
            real & ~self.mocks & ~self.preparing & pay[..., PREPARE],
            (is_live & ready).any(dim=2) & ancestors_on & (pay & useful)[..., JOIN],
            ready & (pay & useful)[..., [UNIT]],
            ready & (bug | self.stale) & pay[..., [FIX]],
            compact.any(dim=1),
            ready & ~is_live & ~self.locked[..., None],
            ~free.all(dim=1),
            torch.ones_like(self.done),
        ]
        return torch.cat([b.reshape(self.runs, -1) for b in blocks], dim=1)

    def view(self) -> View:
        cost, busy = self.cost(), self.job >= 0
        values = {
            name: getattr(source, name)
            for source in (self.project, self.team)
            for name in source._fields
            if name in View._fields and name != "money"
        }
        values |= {
            name: getattr(self, name).clone()
            for name in View._fields
            if name in vars(self) and name not in values and name != "channel"
        }
        return View(
            **values,
            full_money=self.project.money,
            channel=(self.channel - self.now).clamp(min=0),
            exists=self.state != EMPTY,
            module=self.at[..., 0].clone(),
            slot=self.at[..., 1].clone(),
            since=(self.now[:, None] - self.start) * busy,
            length=self.length(),
            cost=cost,
            items=self.items(cost),
            open=self.items(cost, rich=True),
        )

    def step(self, item, worker, message=None, trust=None):
        """One order for each run. Runs that are done ignore it. `trust` [run, N] says
        who is the most trusted, for the messages that need it."""
        t, on = tables(self.device), ~self.done
        job, module, slot = t.job[item], t.module[item], t.slot[item]
        message = torch.zeros_like(item) if message is None else message
        trust = torch.zeros_like(self.context) if trust is None else trust
        r = (on & (job < COMPACT)).nonzero()[:, 0]
        if len(r):
            self._begin(r, job[r], module[r], slot[r], worker[r], message[r], trust[r])
        r = (on & (job == COMPACT)).nonzero()[:, 0]
        if len(r):
            self._compact(r, worker[r])
        r = (on & (job == INTEGRATE)).nonzero()[:, 0]
        if len(r):
            self._integrate(r, module[r], slot[r])
        r = (on & (job == WAIT)).nonzero()[:, 0]
        if len(r):
            self._advance(r)
        self.done |= on & (job == DELIVER)

    def _read(self, r, module, slot, message, trust):
        """The posts that the worker gets: their level, number, real bugs, tokens."""
        t = tables(self.device)
        time, level = self.post_time[r, module, slot], t.level[message]
        chosen = chosen_posts(time, trust, t.which[message])
        count = chosen.sum(dim=1)
        useful = (chosen & self.post_true[r, module, slot]).sum(dim=1)
        return level, count, useful, count * t.post[level]

    def _begin(self, r, job, module, slot, worker, message, trust):
        t, team, project = tables(self.device), self.team, self.project
        at = r, worker
        writes = (job == DRAFT) | (job == FIX)
        free = (self.state[r, module] == EMPTY) & ~self.writing[r, module]
        slot = torch.where(job == DRAFT, free.long().argmax(dim=1), slot)
        slot = torch.where(job == JOIN, self.live[r, module], slot)
        level, count, useful, tokens = self._read(r, module, slot, message, trust)

        # Money, context and time.
        known = (self.known[at] & self.near[r, module]).any(dim=1)
        length = self.context[at] + RAMP_TOKENS * ~known + tokens
        price = team.price[at] * t.size[job] * _factor(length)
        self.money[r] -= price
        self.context[at] = length + t.growth[job]
        self.known[r, worker, module] = True
        median = team.speed[at] * t.length[job]
        minutes, silent = self._minutes(at, median)
        minutes = minutes + RAMP_UP * team.speed[at] * ~known
        sent = torch.maximum(self.channel[r], self.now[r]) + tokens / project.rate[r]
        begin = torch.where(tokens > 0, sent, self.now[r])
        self.channel[r] = torch.where(tokens > 0, sent, self.channel[r])

        # What the context and the messages do to the odds.
        level = level.clamp(min=0)
        odds = (-project.decay[r] * (length - FRESH) / LONG).exp()
        heavy = (-project.overload[r] * t.load[level] * count).exp()
        missed = project.loss[r, (level - SUMMARY).clamp(min=0)] ** useful
        detail = 1 + (project.gain[r] - 1) * (1 - missed) * heavy
        detail = torch.where(level == BIT, project.bit[r], detail)
        detail = torch.where(count > 0, detail, 1.0)

        verdict, real_bug = self._test(
            *(r, job, module, slot, worker, odds, level, count, heavy)
        )
        new = self._write(r, job, module, slot, worker, odds, detail)
        result = torch.where(writes, new, torch.where(job == PREPARE, CLEAN, verdict))
        nothing = torch.where(writes, EMPTY, NONE)
        self.outcome[at] = torch.where(silent, nothing, result)
        self.real_bug[at] = real_bug

        w = writes.nonzero()[:, 0]
        target = r[w], module[w], slot[w]
        self.writing[target] = True
        self.broken[target] = self.crossed[target] = False
        w = (job == PREPARE).nonzero()[:, 0]
        self.preparing[r[w], module[w]] = True
        self.job[at], self.message[at] = job, message
        version = self.version[r, module, slot]
        self.at[at] = torch.stack([module, slot, version], dim=1)
        self.start[at], self.end[at] = self.now[r], begin + minutes

    def _minutes(self, at, median):
        """How long a job takes, and if it ends without a result."""
        noise = torch.randn(len(median), generator=self.rng, device=self.device)
        minutes = median * (self.team.spread[at] * noise).exp().clamp(max=LATE)
        silent = self._random(len(median)) < self.team.silent[at]
        return torch.where(silent, median * LATE, minutes), silent

    def _test(self, r, job, module, slot, worker, odds, level, count, heavy):
        """The verdict about the version at the start of the job, and if a report is
        about a real bug of this module."""
        t, team, project = tables(self.device), self.team, self.project
        state = self.state[r, module, slot].clamp(min=0)
        false = team.find[r, worker, RIGHT]
        mocks = self.mocks[r, module]
        reads = (count > 0) & (level > BIT)
        odds = odds * torch.where(reads, project.read[r] * heavy, 1.0)
        odds = odds * torch.where((job == UNIT) & mocks, project.mock[r], 1.0)
        chance = more_odds(team.find[r, worker, state], odds)
        # Who cannot see the bug? Its state, the own family, and copied blind spots.
        blind = (state == RIGHT) | (state == HIDDEN)
        blind |= (state == INTERFACE) & (job == UNIT) & ~mocks
        author = self.author[r, module, slot].clamp(min=0)
        related = team.family[r, author] == team.family[r, worker]
        blind |= related & (self._random(len(r)) < project.family[r])
        copied = 1 - (1 - project.copy[r] * t.copy[level]) ** count
        special = (state >= LOGIC) & (state <= SPEED)
        blind |= special & (self._random(len(r)) < copied)
        chance = torch.where(blind, false, torch.maximum(chance, false))
        luck = self._random(len(r))
        bug, real_bug = luck < chance, (luck < chance) & (luck >= false)
        wrong = self.live_state[r] != RIGHT
        damaged = (project.ancestors[r, module] & wrong).any(dim=1) & (job == JOIN)
        bug |= damaged & (self._random(len(r)) < project.mask[r])
        return torch.where(bug, BUG, CLEAN), real_bug

    def _write(self, r, job, module, slot, worker, odds, detail):
        """The state of the new version."""
        team, project = self.team, self.project
        others = (self.state[r, module] != EMPTY).sum(dim=1) > 1
        merge = torch.where(others, project.merge[r], 1.0)
        odds = odds * torch.where(job == FIX, detail * merge, 1.0)
        skill = more_odds(team.skill[r, worker, project.hard[r, module]], odds)
        family = team.family[r, worker]
        shared = (job == DRAFT) & self.together[r, module, family]
        luck = self._random(len(r), 2)
        luck = torch.where(shared[:, None], self.luck[r, module, family], luck)
        kind = (luck[:, 1:] > project.kinds[r].cumsum(dim=1)[:, :-1]).sum(dim=1)
        return torch.where(luck[:, 0] < skill, RIGHT, SIMPLE + kind)

    def _compact(self, r, worker):
        t, at = tables(self.device), (r, worker)
        self.money[r] -= compact_price(self.team.price[at], self.context[at])
        minutes, silent = self._minutes(at, self.team.speed[at] * t.length[COMPACT])
        self.job[at], self.message[at] = COMPACT, 0
        self.outcome[at] = torch.where(silent, NONE, CLEAN)
        self.start[at], self.end[at] = self.now[r], self.now[r] + minutes

    def _integrate(self, r, module, slot):
        self.live[r, module], self.same[r, module] = slot, True
        self.live_state[r, module] = self.state[r, module, slot]
        self.locked[r, module] = True
        # The children that already have work can break, also a version in work.
        child = self.project.parents[r, :, module]
        hit = child & (self._random(len(r), M) < self.project.ripple[r, None])
        live = self.live_state[r]
        self.live_state[r] = live.masked_fill(hit & (live == RIGHT), INTERFACE)
        hit = hit[..., None]
        state = self.state[r]
        self.state[r] = state.masked_fill(hit & (state == RIGHT), INTERFACE)
        self.broken[r] |= hit & self.writing[r]
        self.crossed[r] |= child[..., None] & self.writing[r]
        self.stale[r] |= child[..., None] & (state != EMPTY)

    def _advance(self, r):
        """The clock goes to the next finished job, or to the guard."""
        end, worker = self.end[r].min(dim=1)
        late = end >= self.guard
        self.now[r] = end.clamp(max=self.guard)
        self.done[r[late]] = self.cut[r[late]] = True
        r, worker = r[~late], worker[~late]
        at = r, worker
        job, outcome, real_bug = self.job[at], self.outcome[at], self.real_bug[at]
        module, slot, version = self.at[at].T
        writes = (job == DRAFT) | (job == FIX)
        tests = (job == UNIT) | (job == JOIN)
        failed = torch.where(writes, outcome == EMPTY, outcome == NONE)
        self.done_jobs[r, worker, job] += 1
        self.failed_jobs[r, worker, job] += failed * 1
        took = torch.stack([self.now[r] - self.start[at], self._length(job)], dim=1)
        self.pace[at] += took * ~failed[:, None]
        self.job[at], self.end[at] = -1, torch.inf
        w = ((job == COMPACT) & ~failed).nonzero()[:, 0]
        self.context[r[w], worker[w]] = FRESH
        self.known[r[w], worker[w]] = False

        w = writes.nonzero()[:, 0]
        self.writing[r[w], module[w], slot[w]] = False
        w = (writes & ~failed).nonzero()[:, 0]
        target = r[w], module[w], slot[w]
        spoiled = self.broken[target] & (outcome[w] == RIGHT)
        self.state[target] = torch.where(spoiled, INTERFACE, outcome[w])
        self.stale[target] = self.crossed[target]
        self.version[target] += 1
        self.author[target] = worker[w]
        self.verdicts[target] = 0
        self.post_time[target] = -1.0
        self.same[r[w], module[w]] &= self.live[r[w], module[w]] != slot[w]
        self.locked[r[w], module[w]] = False

        # A verdict about a version that was replaced meanwhile is lost.
        still = version == self.version[r, module, slot]
        w = (tests & still).nonzero()[:, 0]
        self.verdicts[r[w], module[w], slot[w], worker[w], outcome[w]] += 1
        w = w[~failed[w]]
        target = r[w], module[w], slot[w], worker[w]
        self.post_time[target] = self.now[r[w]]
        self.post_bug[target] = outcome[w] == BUG
        self.post_true[target] = real_bug[w]
        self.locked[r[w], module[w]] = False

        w = (job == PREPARE).nonzero()[:, 0]
        self.preparing[r[w], module[w]] = False
        self.mocks[r[w], module[w]] = ~failed[w]

    def _length(self, job):
        return tables(self.device).length[job]

    def result(self) -> Result:
        right = self.live_state == RIGHT
        whole = right & (~self.project.ancestors | right[:, None]).all(dim=2)
        score = (whole * self.project.value).sum(dim=1)
        money = self.project.money - self.money
        objective = score - points(money, self.now, self.project.hour)
        return Result(score, money, self.now.clone(), objective, self.cut.clone())


def keep(thing, rows):
    """Leaves only these runs in an object, in its tensors and in what it holds."""
    if isinstance(thing, torch.Tensor):
        return thing[rows]
    if isinstance(thing, tuple):
        return type(thing)(*(keep(value, rows) for value in thing))
    if isinstance(thing, dict):
        return {key: keep(value, rows) for key, value in thing.items()}
    if hasattr(thing, "keep"):
        thing.keep(rows)
    return thing


def play(project: Project, team: Team, policy, rng, world=World, look=None) -> Result:
    """`policy` maps a `View` to an order for each run: item, worker, message, trust.
    The last two can be left out. When half of the runs are done, only the others go
    on. So a policy that remembers something for each run needs `keep(rows)`. `world`
    can be a class with other rules. `look(world, view, order, runs)` sees each order,
    and `runs` are the numbers of the runs."""
    world = world(project, team, rng)
    left = torch.arange(world.runs, device=world.device)
    parts = []
    while len(left):
        view = world.view()
        order = policy(view)
        if look is not None:
            look(world, view, order, left)
        world.step(*order)
        done = world.done
        if 2 * done.sum() >= len(left):
            parts.append((left[done], keep(world.result(), done)))
            left = left[~done]
            keep(world, ~done)
            keep(policy, ~done)
    order = torch.cat([rows for rows, _ in parts]).argsort()
    results = zip(*(result for _, result in parts), strict=True)
    return Result(*(torch.cat(values)[order] for values in results))
