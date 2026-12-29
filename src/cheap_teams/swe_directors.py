"""The directors that need no learning (docs/swe/design.md, section 7).

A director maps a `View` to an order for each run. Make a new one for each `play`.
Each setting is a tensor with one value for each run, so one batch can compare many.
"""

import math

import torch

from cheap_teams.lead import more_odds
from cheap_teams.swe_belief import MIDDLE, Belief
from cheap_teams.swe_dag import (
    BIT,
    BUG,
    CLEAN,
    COMPACT,
    DELIVER,
    DRAFT,
    FIX,
    FRESH,
    FULL,
    INTEGRATE,
    INTERFACE,
    ITEM,
    JOIN,
    LATE,
    LENGTH,
    LONG,
    MESSAGE,
    MESSAGES,
    MOST,
    NONE,
    PREPARE,
    RAMP_TOKENS,
    RIGHT,
    SIZE,
    SUMMARY,
    UNIT,
    WAIT,
    K,
    M,
    View,
    World,
    compact_price,
    keep,
    points,
    tables,
    what,
    who,
)
from cheap_teams.swe_rules import compact_gain

LEVELS = {
    f"{name} {which}": MESSAGE[level, which]
    for name, level in (("bit", BIT), ("summary", SUMMARY), ("full", FULL))
    for which in ("newest 1", "newest 3", "trusted 1", "trusted 3", "all")
}
NEVER = 1e4
# All directors plan their end: start no job after these hours, or after this share of
# the limit, and then wait for the jobs that run, or do not.
END = {
    "hours": (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 24),
    "spend": (0.25, 0.5, 0.75, 1),
    "finish": (0, 1),
}
# The values that the tuning can select from.
GRID = {
    "fixed": {
        "testers": (1, 2, 3, 5),  # tests of a version in one round
        "clean": (1, 2),  # rounds
        "majority": (0, 1),  # reject by a majority, or by one report
        "message": tuple(range(len(MESSAGES))),  # the first one is no message
        "read_tests": (0, 1),  # do testers read too?
        "gate": (0, 1),
        "drafts": (1, 2),
        "rounds": (0, 1, 2, 3),  # fixes of one candidate
        "recheck": (0, 1),  # an integration test after a parent changed
        "compact_at": (12_000, 20_000, 32_000, 64_000),
        "by_value": (0, 1),  # order of the modules: graph, or value for the price
        "drop": (0.0, 0.2, 0.4, 0.6),
        "writers": (1, 2, 3, 20),  # so many workers with the best score can write
        "choose": (0, 1, 2),  # random, best score, best writer and cheapest tester
        "mocks": (0, 1, 2),  # for no module, modules with parents, all modules
        **END,
        "hours": (0.1, *END["hours"]),
    },
    "broadcast": {
        "testers": (99,),
        "clean": (1,),
        "majority": (0, 1),
        "message": (LEVELS["full all"],),
        "read_tests": (1,),
        "gate": (0, 1),
        "drafts": (1, 2),
        "rounds": (0, 1, 2, 3),
        "recheck": (0, 1),
        "compact_at": (12_000, 20_000, 32_000, 64_000),
        "by_value": (0, 1),
        "drop": (0.0, 0.2, 0.4, 0.6),
        "writers": (1, 2, 3, 20),
        "choose": (0, 1, 2),
        "mocks": (0, 1, 2),
        **END,
        "hours": (0.1, *END["hours"]),
    },
    "greedy": {
        "tries": (0.0,),  # plan nothing: the value of a module as it is now
        "bonus": (0.0, 0.25, 0.5, 0.75),
        "hold": (0.0, 0.5, 0.7),
        "gate": (NEVER,),
        "path": (0.0,),
        "scarce": (0.0, 0.03, 0.1, 0.3, 1.0),
        "stop": (0.0, 0.3, 1.0, 3.0, 10.0, 30.0),
        "parallel": (1, 2, 5, 10, 20),
        "patience": (0.0,),
        "jobs": (0.3, 0.6, 1.0, 2.0),
        "retry": (0.0, 0.2, 0.5, 0.8),
        **END,
    },
    "adaptive": {
        "tries": (0.0, 1.0, 2.0, 3.0, 5.0),  # planned programs. 0 is the greedy one.
        "bonus": (0.0, 0.25, 0.5, 0.75, 1.0),  # worth of a draft if a fix can follow
        "hold": (0.0, 0.5, 0.7, 0.85),  # belief before the first integration
        "gate": (1.0, 3.0, 10.0, 30.0, NEVER),  # price of a wait in T1, in drafts
        "path": (0.0, 0.5, 2.0),  # weight of the critical path
        "scarce": (0.0, 0.03, 0.1, 0.3, 1.0),  # price of all the money that is left
        "parallel": (1, 2, 5, 10, 20),  # so many workers share the price of time
        "stop": (0.0, 0.3, 1.0, 3.0, 10.0, 30.0),  # least gain for the price
        "patience": (0.0, 0.3, 0.6, 0.9, 0.97),  # wait for a much better busy worker
        "jobs": (0.3, 0.6, 1.0, 2.0),  # jobs left of a worker in T2
        "retry": (0.0, 0.2, 0.5, 0.8),  # value of one more candidate
        **END,
    },
}
# The grids that can still grow, and the natural ends of their values.
ENDS = {
    "stop": (0, math.inf),
    "patience": (0, 1),
    "scarce": (0, math.inf),
    "parallel": (1, 20),
    "testers": (1, 20),
    "rounds": (0, math.inf),
    "compact_at": (FRESH, MOST),
    "bonus": (0, 1),
    "retry": (0, 1),
    "path": (0, math.inf),
    "jobs": (0, math.inf),
    "hours": (0, 24),
    "spend": (0, 1),
    "clean": (1, math.inf),
    "drafts": (1, 3),  # a module has 3 places for them
    "drop": (0, 1),
    "tries": (0, math.inf),
    "hold": (0, 1),
    "gate": (0, NEVER),
}
# The next values outside these grids, to test if a wider grid helps.
BEYOND = {
    "stop": (100.0,),
    "patience": (0.99,),
    "scarce": (3.0,),
    "testers": (8,),
    "rounds": (5,),
    "compact_at": (8_000, 100_000),
    "bonus": (1.0,),
    "retry": (1.0,),
    "path": (4.0,),
    "jobs": (0.15, 4.0),
    "hours": (0.1, 0.05),
    "spend": (0.1,),
    "clean": (3,),
    "drafts": (3,),
    "drop": (0.8,),
    "tries": (8.0,),
    "hold": (0.85, 0.95),
    "gate": (0.3,),
}


def at_edge(name: str, setting: dict) -> list[str]:
    """The settings at an edge of a grid that can still grow."""

    def is_in(value, values):
        return any(math.isclose(value, v, rel_tol=1e-5) for v in values)

    return [
        key
        for key, value in setting.items()
        if key in ENDS
        and len(GRID[name][key]) > 1
        and GRID[name][key] != (0, 1)  # a switch
        and is_in(value, (GRID[name][key][0], GRID[name][key][-1]))
        and not is_in(value, ENDS[key])
    ]


def past_edge(name: str, setting: dict) -> dict:
    """For each setting at such an edge, the next value outside the grid."""
    steps = {}
    for key in at_edge(name, setting):
        low, *_, high = GRID[name][key]
        up = setting[key] > (low + high) / 2
        steps[key] = next(v for v in BEYOND[key] if (v > high if up else v < low))
    return steps


def settings(name: str, count: int, device, seed: int = 0) -> dict:
    """`count` random settings of a director."""
    rng = torch.Generator().manual_seed(seed)
    table = {}
    for key, values in GRID[name].items():
        values = torch.tensor(values, dtype=torch.float32)
        index = torch.randint(len(values), (count,), generator=rng)
        table[key] = values[index].to(device)
    return table


def near(name: str, table: dict, seed: int) -> dict:
    """The same settings, but each value is drawn again with chance 1/4."""
    count = len(next(iter(table.values())))
    device = next(iter(table.values())).device
    other = settings(name, count, device, seed)
    rng = torch.Generator().manual_seed(seed + 1)
    change = {key: torch.rand(count, generator=rng) < 0.25 for key in table}
    return {
        key: torch.where(change[key].to(device), other[key], table[key])
        for key in table
    }


def reach(view: View):
    """What each worker pays for each job [run, N, M, job up to FIX], and if it must
    compact first, because its context makes the job too expensive or is full."""
    size = torch.tensor(SIZE[:COMPACT], device=view.money.device)
    money = view.money[:, None, None, None] + 1e-9
    runs = len(view.money)
    # The rules forbid some tests that leave no money for a fix. The price of the other
    # jobs does not need a rule: a plan can ask for a fix before a bug is reported.
    legal = torch.ones((runs, M, COMPACT), dtype=torch.bool, device=size.device)
    for job in (JOIN, UNIT):
        items = view.items[:, tables(size.device).job == job]
        legal[..., job] = items.view(runs, M, -1).any(dim=2)
    direct = view.cost[..., None] * size
    direct = direct.masked_fill((view.context >= MOST)[..., None, None], torch.inf)
    direct = direct.masked_fill((direct > money) | ~legal[:, None], torch.inf)
    fresh = 0.4 + 0.6 * (FRESH + RAMP_TOKENS) / 12_000
    price = view.price[..., None, None].masked_fill(
        (view.context <= FRESH)[..., None, None], torch.inf
    )
    compact = compact_price(view.price, view.context)[..., None, None]
    after = compact + price * size * fresh
    # After a test, the money must also pay for a fix.
    total = after.clone()
    total[..., [JOIN, UNIT]] += price * SIZE[FIX] * fresh
    first = direct.isinf() & (total <= money)
    return torch.where(first, after, direct), first


def _gather(values, index):
    return values.gather(1, index[:, None])[:, 0]


class Director:
    """Keeps the belief, and gives the order that `choose` selects."""

    def __init__(self, settings: dict, known=None):
        self.set, self.known, self.belief = settings, known, None

    def __call__(self, view: View):
        if self.belief is None:
            self.belief = Belief(view, self.known)
            self.start(view)
        else:
            self.belief.update(view)
        item, worker, message = self.choose(view)
        fits = _gather(what(view, item, worker), message)
        message = torch.where(fits, message, 0)
        return item, worker, message, self.belief.trust()

    def start(self, view):
        pass

    def over(self, view):
        """[run]: is the planned end here? Then no new job starts."""
        spent = view.full_money - view.money >= self.set["spend"] * view.full_money
        return (view.now >= 60 * self.set["hours"]) | spent

    def rest(self, view, over, end):
        """The order without a job to start: wait for the jobs that run, or `end`."""
        wait = view.items[:, ITEM[WAIT, 0, 0]] & (~over | (self.set["finish"] > 0))
        return torch.where(wait, ITEM[WAIT, 0, 0], end)

    def keep(self, rows):
        vars(self).update({k: keep(v, rows) for k, v in vars(self).items()})


class Fixed(Director):
    """One procedure for each module. Its choices do not depend on the belief."""

    def start(self, view):
        rows = torch.arange(len(view.money), device=view.money.device)
        size = view.real.sum(dim=1)
        below = view.ancestors.transpose(1, 2).float()
        total = view.value + (below @ view.value[..., None])[..., 0]
        worth = total / (1 + view.guess)
        rank = worth.masked_fill(~view.real, -1).argsort(1, descending=True).argsort(1)
        out = rank >= (size * (1 - self.set["drop"])).ceil()[:, None]
        out = out | (view.ancestors & out[:, None]).any(dim=2)
        self.chosen = view.real & ~out
        graph = torch.arange(M, device=rows.device).expand_as(rank)
        self.rank = torch.where(self.set["by_value"][:, None] > 0, rank, graph)
        best = view.rating.argsort(dim=1, descending=True).argsort(dim=1)
        self.writer = best < self.set["writers"][:, None]
        # Integrated modules whose parents changed after their last verdict.
        self.dirty = torch.zeros_like(view.real)
        parents = view.parents.any(dim=2)
        mocks = self.set["mocks"][:, None]
        self.prepare = self.chosen & ((mocks == 2) | ((mocks == 1) & parents))
        self.last = view
        self.random = torch.Generator(rows.device).manual_seed(1)

    def choose(self, view):
        s, device = self.set, view.money.device
        runs, workers = view.price.shape
        rows = torch.arange(runs, device=device)
        t = tables(device)

        def setting(name, dims=3):
            return s[name].view(-1, *[1] * (dims - 1))

        # Which modules need a new integration test?
        last, self.last = self.last, view
        new = (view.live != last.live) | (view.same & ~last.same)
        self.dirty |= (view.parents & new[:, None]).any(dim=2)
        silent = view.verdicts[..., NONE].sum(dim=(2, 3)) - last.verdicts[
            ..., NONE
        ].sum(dim=(2, 3))
        self.dirty |= silent > 0

        # What is known about each candidate?
        bug, clean = view.verdicts[..., BUG].sum(3), view.verdicts[..., CLEAN].sum(3)
        testing = torch.zeros((runs, M * K), device=device)
        tests = (view.job == UNIT) | (view.job == JOIN)
        testing.scatter_add_(1, view.module * K + view.slot, tests.float())
        testing = testing.view(runs, M, K)
        heard = bug + clean
        want = setting("testers").clamp(max=workers) * setting("clean")
        majority = setting("majority") > 0
        ready = view.exists & ~view.writing
        vetoed = ~majority & (bug > 0)
        decided = ready & (testing == 0) & ((heard >= want) | vetoed)
        bad = decided & torch.where(majority, 2 * bug > heard, bug > 0)
        good = decided & ~bad
        spent = bad & (view.version > setting("rounds"))
        count = (view.exists | view.writing).sum(dim=2)
        complete = (count >= setting("drafts", 2)) & ~view.writing.any(dim=2)
        # The candidate of the module: a good one, else the one with fewest reports.
        rating = good * 100.0 - bug - 1000.0 * ~view.exists
        first = torch.nn.functional.one_hot(rating.argmax(dim=2), K).bool()
        first &= complete[..., None] & ((good | bad) | ~ready).all(dim=2, keepdim=True)
        first |= (
            good & (rating == rating.amax(2, keepdim=True)) & (good.sum(2, True) < 2)
        )
        slots = torch.arange(K, device=device)
        is_live = (view.live[..., None] == slots) & view.same[..., None]
        finished = (is_live & (good | spent)).any(dim=2)
        parents = (~view.parents | finished[:, None]).all(dim=2)
        open_gate = parents | (setting("gate", 2) == 0)

        cost, compacts = reach(view)
        able = cost.isfinite() & (view.job < 0)[..., None, None]
        write = (able & self.writer[..., None, None]).any(dim=1)  # [run, M, job]
        anyone = able.any(dim=1)
        chosen = self.chosen
        more = ready & (heard + testing < want) & ~vetoed & ~good.any(2, keepdim=True)
        again = (setting("recheck") > 0) & is_live & view.stale & (testing == 0)
        # The first unit test waits for the mocks. If they fail, nobody tries again.
        prepare = self.prepare & open_gate & anyone[..., PREPARE]
        prepare &= view.open[:, t.job == PREPARE]
        more &= ~(prepare | view.preparing)[..., None]
        again &= self.dirty[..., None] & ~bad & anyone[..., [JOIN]]
        more &= anyone[..., [UNIT]]
        fix = first & bad & ~spent & write[..., [FIX]]
        wishes = torch.cat(
            [
                chosen & (count < setting("drafts", 2)) & open_gate & write[..., DRAFT],
                prepare,
                chosen & again.any(dim=2),
                (chosen[..., None] & more).flatten(1),
                (chosen[..., None] & fix).flatten(1),
                torch.zeros((runs, 1), dtype=torch.bool, device=device),
                (first & (good | spent) & ~is_live).flatten(1),
                torch.zeros((runs, 2), dtype=torch.bool, device=device),
            ],
            dim=1,
        )
        over = self.over(view)
        wishes &= view.open & ((t.job == INTEGRATE) | ~over[:, None])
        rank = self.rank[:, t.module].float()
        score = torch.where(t.job == INTEGRATE, 1000.0, 500.0 - rank)
        score = score.expand(runs, -1).masked_fill(~wishes, -1.0)
        best, item = score.max(dim=1)
        # At the end, take each candidate with a better rating than the integrated one,
        # also if nobody accepted it. An older integrated version had a report.
        now = rating.gather(2, view.live.clamp(min=0)[..., None])[..., 0]
        now = torch.where(view.same, now, -1.0).masked_fill(view.live < 0, -torch.inf)
        swap = view.items & (t.job == INTEGRATE)
        swap = swap & (rating[:, t.module, t.slot] > now[:, t.module])
        left, spare = rating[:, t.module, t.slot].masked_fill(~swap, -torch.inf).max(1)
        end = torch.where(left > -torch.inf, spare, ITEM[DELIVER, 0, 0])
        item = torch.where(best > 0, item, self.rest(view, over, end))
        # A free worker with a long context compacts before it gets more work.
        long = who(view, torch.full_like(item, ITEM[COMPACT, 0, 0]))
        long &= view.context > setting("compact_at", 2)
        compact = long.any(dim=1) & (t.job[item] <= FIX)
        item = torch.where(compact, ITEM[COMPACT, 0, 0], item)

        # Who does it?
        job, module, slot = t.job[item], t.module[item], t.slot[item]
        slot = torch.where(job == JOIN, view.live[rows, module].clamp(min=0), slot)
        writes = ((job == DRAFT) | (job == FIX))[:, None]
        able = able[rows, :, module, job.clamp(max=FIX)] & (self.writer | ~writes)
        able = torch.where(compact[:, None], long, able)
        seen = view.verdicts[rows, module, slot].sum(dim=2) + (
            tests & (view.module == module[:, None]) & (view.slot == slot[:, None])
        )
        seen = seen + 0.5 * (
            view.author[rows, module, slot][:, None]
            == torch.arange(workers, device=device)
        )
        luck = torch.rand((runs, workers), generator=self.random, device=device)
        choose = setting("choose", 2)
        cheap = -view.price / view.price.amax(dim=1, keepdim=True)
        liking = torch.where(choose == 0, luck, view.rating / 10)
        liking = torch.where((choose == 2) & ~writes, cheap, liking)
        liking = liking - 10.0 * seen * ~writes
        worker = liking.masked_fill(~able, -torch.inf).argmax(dim=1)
        read = (job == FIX) | (s["read_tests"] > 0)
        message = torch.where(read, s["message"].long(), 0)
        first = compacts[rows, worker, module, job.clamp(max=FIX)] & (job <= FIX)
        item = torch.where(first, ITEM[COMPACT, 0, 0], item)
        for job_done, table in ((JOIN, self.dirty), (PREPARE, self.prepare)):
            r = ((job == job_done) & ~first).nonzero()[:, 0]
            table[r, module[r]] = False
        return item, worker, message


class Adaptive(Director):
    """An index for each job: the expected gain in points for its price in money and
    time. It uses the belief, the critical path, and the thresholds of T1 and T2.
    With `tries` = 0 it plans nothing ahead, and is the greedy director."""

    def choose(self, view):
        s, belief, device = self.set, self.belief, view.money.device
        runs, workers = view.price.shape
        t = tables(device)

        def setting(name, dims):
            return s[name].view(-1, *[1] * (dims - 1))

        state, hard = belief.state, belief.hard
        right = state[..., RIGHT]  # [run, M, K]
        live = belief.module_right()
        slots = torch.arange(K, device=device)
        is_live = (view.live[..., None] == slots) & view.same[..., None]
        top = torch.maximum(right.amax(dim=2), live)

        # A place without a worker has an infinite price.
        here = view.price.isfinite()[..., None]
        size = here.sum(dim=1, keepdim=True)
        busy = torch.minimum(size, setting("parallel", 3))

        def average(values):
            return (values * here[..., 0]).sum(dim=1, keepdim=True) / size[..., 0]

        # Chance of a right draft of each worker in each module.
        tired = (-MIDDLE["decay"] * (view.length - FRESH) / LONG).exp()
        skill = belief.skill  # [run, N, 3]

        def success(odds):  # odds [run, N, M] -> [run, N, M]
            chance = more_odds(skill[:, :, None], odds[..., None])
            return (chance * hard[:, None]).sum(dim=3) * here

        draft = success(tired)

        # What does each job cost, and what is the chance that it ends with a result?
        paid, compacts = reach(view)  # [run, N, M, job]
        silent = belief.silent
        ends = 1 - silent  # [run, N]
        length = torch.tensor(LENGTH[:COMPACT], device=device)
        median = belief.speed[..., None] * length  # [run, N, job]
        usual = median * math.exp(MIDDLE["spread"] ** 2 / 2)
        usual = usual + silent[..., None] * (LATE * median - usual)

        # What is a module worth, if the others go as planned?
        plan = 1 - (1 - (draft * ends[..., None]).amax(dim=1)) ** setting("tries", 2)
        hope = torch.maximum(top, plan).clamp(0.02, 0.98)
        greedy = setting("tries", 2) == 0
        hope = torch.where(greedy, top.clamp(0.1, 0.98), hope)
        need = view.ancestors | torch.eye(M, dtype=torch.bool, device=device)
        whole = (need * hope.log()[:, None]).sum(dim=2).exp() * view.value
        worth = (need * whole[..., None]).sum(dim=1) / hope  # [run, M]

        money = view.money[:, None, None].clamp(min=1e-9)
        hour = view.hour[:, None, None]

        def price(job):  # [run, N, M]
            """The price of a job in the objective."""
            return points(paid[..., job], usual[..., [job]] / busy, hour)

        # The best message for a fix, by T2: the detail against the overload.
        posts = (view.post_time >= 0).sum(dim=3)
        order = belief.trust()[:, None, None] + 1e-5 * view.post_time / World.guard
        order = order.masked_fill(view.post_time < 0, -torch.inf)
        first = order.topk(min(3, workers), dim=3).indices
        heard = (view.post_bug & (view.post_time >= 0)).gather(3, first)
        options, factors = [MESSAGE[BIT, "newest 1"]], []
        factors.append(torch.where(posts > 0, MIDDLE["bit"], 1.0))
        for level, name in ((SUMMARY, "summary"), (FULL, "full")):
            for most in (1, 3):
                options.append(LEVELS[f"{name} trusted {most}"])
                m, reports = posts.clamp(max=most), heard[..., :most].sum(dim=3)
                factors.append(belief.detail(level, m, reports, 1 - right))
        detail, best_message = torch.stack(factors).max(dim=0)
        others = view.exists.sum(dim=2, keepdim=True) > 1
        detail = detail * torch.where(others, MIDDLE["merge"], 1.0)
        fixed = torch.stack(
            [success(tired * detail[:, None, :, k]) for k in range(K)], dim=3
        )  # [run, N, M, K]
        rest = right[..., None, :].expand(-1, -1, K, -1)
        rest = rest.masked_fill(torch.eye(K, dtype=torch.bool, device=device), 0)
        other = rest.amax(dim=3)  # the best other candidate

        # Chance that a worker reports a bug in each candidate, now and if it is right.
        find, false = belief.find, belief.false
        family = MIDDLE["family"]
        author = view.author.clamp(min=0).flatten(1)
        same = view.family[:, :, None] == view.family.gather(1, author)[:, None]
        same = same.view(runs, workers, M, K)
        mocked = view.mocks[:, None, :, None]
        blind = find.clone()
        blind[..., INTERFACE] = false

        def reports(table):
            seen = torch.einsum("rmkx,rnx->rnmk", state, table)
            seen_false = state.sum(3)[:, None] * false[..., None, None]
            return torch.where(same, (1 - family) * seen + family * seen_false, seen)

        whole_find = reports(find)
        unit = torch.where(mocked, whole_find, reports(blind))
        ancestors = (view.ancestors * live.clamp(min=1e-3).log()[:, None]).sum(2).exp()
        damaged = MIDDLE["mask"] * (1 - ancestors)[:, None, :, None]
        join = 1 - (1 - whole_find) * (1 - damaged)
        false_join = 1 - (1 - false[..., None, None]) * (1 - damaged)

        value = worth[:, None, :, None]
        # A fix after a report, by the best worker for its own price. The money must
        # also pay for the test before it.
        test_price = torch.minimum(paid[..., UNIT], paid[..., JOIN]).amin(
            1, keepdim=True
        )
        feasible = (paid[..., FIX] + test_price <= money)[..., None]
        second = other[:, None]
        done = ends[..., None, None]
        fix = done * torch.maximum(fixed, second) + (1 - done) * second
        fix = fix - price(FIX)[..., None] / value.clamp(min=1e-6)
        fix = fix.masked_fill(~feasible, 0).amax(dim=1, keepdim=True)

        def information(chance, false_chance):
            """The value of the best choice after the verdict, minus the one now. Only
            after a report, a fix is possible."""
            reported = right[:, None] * false_chance / chance.clamp(min=1e-6)
            cleared = right[:, None] * (1 - false_chance) / (1 - chance).clamp(min=1e-6)
            bad = torch.maximum(torch.maximum(reported, second), fix)
            good = torch.maximum(cleared, second)
            now = torch.maximum(right, other)[:, None]
            gain = value * (chance * bad + (1 - chance) * good - now)
            return gain * done

        test_gain = information(unit, false[..., None, None])
        join_gain = information(join, false_join)
        ahead = (
            torch.maximum(fixed, other[:, None]) - torch.maximum(right, other)[:, None]
        )
        fix_gain = value * ahead * done
        # A draft: the first one can be fixed later. One more is a second chance (T3),
        # also beside a draft that is not finished.
        writing = view.writing.sum(dim=2)
        none = (view.exists.sum(dim=2) + writing)[:, None] == 0
        usually = (draft * ends[..., None]).amax(dim=1)
        first = draft + setting("bonus", 3) * (1 - draft) * draft.amax(1, keepdim=True)
        ahead = 1 - (1 - top) * (1 - usually) ** writing
        again = setting("retry", 3) * draft * (1 - ahead[:, None])
        # Drafts of one family can be right or wrong together (T3).
        drafts = ((view.job == DRAFT) & (view.module == at) for at in range(M))
        drafts = torch.stack([*drafts], dim=2)
        kin = view.family[:, :, None] == view.family[:, None]
        kin = (kin.float() @ drafts.float()) > 0
        kin |= (same & view.exists[:, None]).any(dim=3)
        again = again * (1 - family * kin)
        draft_gain = worth[:, None] * torch.where(none, first, again)
        draft_gain = draft_gain * ends[..., None]
        # T1: a child waits while its parents can still change, if the expected loss is
        # higher than the price of the wait.
        alarm, base = average(find.mean(2) - false), average(false)
        change = base + (1 - live) * alarm
        change = torch.where(view.live >= 0, change, 1.0)
        change = (MIDDLE["ripple"] * change).masked_fill(~view.real, 0)
        broken = 1 - (view.parents * (1 - change).log()[:, None]).sum(dim=2).exp()
        repair = price(FIX).amin(dim=1).clamp(max=1)
        loss = broken * (worth * usually + repair)
        opened = loss <= setting("gate", 2) * price(DRAFT).amin(dim=1).clamp(max=1)
        # Without a job that runs, only a parent that is not integrated is a reason.
        quiet = (view.job < 0).all(dim=1, keepdim=True)
        opened |= quiet & ~(view.parents & (view.live < 0)[:, None]).any(dim=2)
        draft_gain = draft_gain * opened[:, None]
        # Mocks help if a parent changed: then only they show an interface bug.
        hurt = (state[..., INTERFACE] * view.exists).amax(dim=2)
        mock_gain = (0.3 * worth * hurt)[:, None] * ends[..., None]

        # The critical path: work that is left below a module.
        left = torch.where(top > 0.6, 0.3, 1.0) * view.real
        below = torch.zeros_like(left)
        for v in range(M - 1, -1, -1):
            chain = view.parents[:, :, v] * (below + left)
            below[:, v] = chain.amax(dim=1)
        urgent = 1 + setting("path", 2) * below / 3

        def index(gain, job):
            """[run, N, ...]: points for the price, or 0 if it does not pay."""
            least, hurry = price(job), urgent[:, None]
            # A job that nobody can do has an infinite price, also without `scarce`.
            share = paid[..., job].nan_to_num(posinf=0) / money
            cost = least + setting("scarce", 3) * share
            if gain.dim() == 4:
                cost, least, hurry = cost[..., None], least[..., None], hurry[..., None]
            # A smaller gain is only an error of the rounding.
            pays = gain > 1e-6 + setting("stop", gain.dim()) * least
            return (gain * hurry / cost.clamp(min=1e-9)) * pays

        blocks = [
            index(draft_gain, DRAFT),
            index(mock_gain, PREPARE),
            index(join_gain, JOIN).masked_fill(~is_live[:, None], 0).amax(dim=3),
            index(test_gain, UNIT).flatten(2),
            index(fix_gain, FIX).flatten(2),
        ]
        table = torch.cat(blocks, dim=2)  # [run, N, items of the jobs up to FIX]
        count = table.shape[2]
        possible = paid[:, :, t.module[:count], t.job[:count]].isfinite()
        table = table * view.open[:, None, :count] * possible
        over = self.over(view)
        mine = table * ((view.job < 0) & ~over[:, None])[..., None]
        # Do not take a worker that is much worse than a busy one.
        everyone = table.amax(dim=1)
        score, worker = mine.max(dim=1)
        score = score * (score >= setting("patience", 2) * everyone)
        best, item = score.max(dim=1)
        worker = _gather(worker, item)

        # Integrate a candidate if it is better, and if the children lose less.
        started = (view.exists | view.writing).any(dim=2)
        hold = (right >= setting("hold", 3)) | (view.live >= 0)[..., None]
        damage = (view.parents * (started * top * worth)[..., None]).sum(dim=1)
        damage = MIDDLE["ripple"] * damage
        better = worth[..., None] * (right - live[..., None]) - 0.5 * damage[..., None]
        can = view.items[:, t.job == INTEGRATE].view(runs, M, K)
        swap = (better * hold).masked_fill(~can, 0).flatten(1)
        gain, place = swap.max(dim=1)
        now = gain > 1e-6
        # At the end, take each candidate that can still help.
        late = (worth[..., None] * (right - live[..., None])).masked_fill(~can, 0)
        late_gain, late_place = late.flatten(1).max(dim=1)
        start = ITEM[INTEGRATE, 0, 0]
        end = torch.where(late_gain > 1e-6, start + late_place, ITEM[DELIVER, 0, 0])
        order = torch.where(best > 0, item, self.rest(view, over, end))

        # T2: compact before the next job of a worker with a long context. Also if it
        # can pay for the job only after a compact.
        length, left = _gather(view.context, worker), setting("jobs", 1)
        # In drafts at the list price: a mean job, and a compact with the new ramp-up.
        long = compact_gain(length, FRESH, 0.34, left, 0.36 / 12_000, 0.06 / 12_000) > 0
        long &= _gather(who(view, torch.full_like(item, ITEM[COMPACT, 0, 0])), worker)
        rows = torch.arange(runs, device=device)
        long |= compacts[rows, worker, t.module[item], t.job[item].clamp(max=FIX)]
        order = torch.where((best > 0) & long, ITEM[COMPACT, 0, 0], order)
        order = torch.where(now, start + place, order)

        job, module, slot = t.job[order], t.module[order], t.slot[order]
        choice = torch.tensor(options, device=device)[best_message[rows, module, slot]]
        message = torch.where(job == FIX, choice, 0)
        return order, worker, message


DIRECTORS = {
    "fixed": Fixed,
    "broadcast": Fixed,
    "greedy": Adaptive,
    "adaptive": Adaptive,
}
