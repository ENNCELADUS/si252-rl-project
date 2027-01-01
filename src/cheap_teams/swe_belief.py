"""What a director can know: Bayes over the hidden states, from the view only.

All directors of the SWE simulation share this filter. It is exact only for one
candidate, if the values of the workers and of the project are known. It uses the middle
of the ranges, learns the workers, and treats modules and candidates as independent.
"""

import math

import torch

from cheap_teams.lead import more_odds
from cheap_teams.swe_dag import (
    BIT,
    BUG,
    COMPACT,
    COPY,
    DRAFT,
    FAILED,
    FIX,
    FRESH,
    GAPS,
    GROWTH,
    HIDDEN,
    INTERFACE,
    JOIN,
    LOAD,
    LOGIC,
    LONG,
    RANGES,
    RIGHT,
    SIMPLE,
    SPEED,
    STRONG,
    SUMMARY,
    TIERS,
    UNIT,
    K,
    M,
    Team,
    View,
    chosen_posts,
    keep,
    tables,
)


def _middle(pair):
    return (pair[0] + pair[1]) / 2


def _log_mean(pair):
    """Mean of a value that is drawn on a log scale."""
    return (pair[1] - pair[0]) / math.log(pair[1] / pair[0])


def middles() -> tuple[dict, dict]:
    """The middle of each range, and the ranges of all tiers: the small ones, then the
    strong model."""
    middle = {
        name: _middle(pair)
        for name, pair in RANGES.items()
        if not isinstance(pair, list)
    }
    first = {
        name: [*TIERS[name], RANGES[f"strong {name}"]]
        for name in ("minutes", "false", "find")
    }
    first["silent"] = [RANGES["silent"]] * 3 + [RANGES["strong silent"]]
    return middle, first


MIDDLE, FIRST = middles()
# How many jobs the first guess about the minutes and the failures is worth: the noise
# of one job against the width of the range.
WEIGHT = 10.0


def _weight(pair):
    """The same for a chance: the Beta distribution with the spread of this range."""
    middle = _middle(pair)
    return middle * (1 - middle) * 12 / (pair[1] - pair[0]) ** 2 - 1


class Belief:
    """`known` has the true values of the workers, for the informed heuristic."""

    def __init__(self, view: View, known: Team | None = None):
        runs = len(view.price)
        device = self.device = view.price.device
        self.view, self.known = view, known

        def by_tier(name, how):
            return torch.tensor([how(p) for p in FIRST[name]], device=device)[view.tier]

        find = by_tier("find", _middle)[..., None].repeat(1, 1, 6)
        weight = by_tier("find", _weight)[..., None].repeat(1, 1, 6)
        # A specialist is good at 1 or 2 of the 3 kinds, so at half of them.
        special = (RANGES["special"], TIERS["find"][1])
        middle = sum(map(_middle, special)) / 2
        specialist = ((view.tier > 0) & (view.tier < STRONG))[..., None]
        kinds = slice(LOGIC, SPEED + 1)
        find[..., kinds] = torch.where(specialist, middle, find[..., kinds])
        whole = (special[1][0], special[0][1])
        weight[..., kinds] = torch.where(specialist, _weight(whole), weight[..., kinds])
        find[..., SIMPLE] = _middle(RANGES["simple"])
        weight[..., SIMPLE] = _weight(RANGES["simple"])
        for state in (RIGHT, HIDDEN):  # they look the same, so they share the weight
            find[..., state] = by_tier("false", _middle)
            weight[..., state] = by_tier("false", _weight) / 2
        strong = torch.tensor([_middle(p) for p in RANGES["strong"]], device=device)
        # The public score does not know that the gap grows with the difficulty.
        gap = torch.tensor([math.prod(p) ** 0.5 for p in GAPS], device=device)
        gap = torch.where((view.tier == STRONG)[..., None], 1.0, gap)
        skill = more_odds(strong, view.rating.exp()[..., None] / gap)
        # The log odds of a skill are uncertain by about 0.5.
        self._skill_n = 4 / (skill * (1 - skill)).clamp(min=0.02)
        self._find, self._find_n = find * weight, weight
        self._skill = skill * self._skill_n
        self._speed = by_tier("minutes", _log_mean)
        self._silent = 1 - (1 - by_tier("silent", _middle)) * (1 - FAILED)

        # P(difficulty) of each module, P(state | difficulty) of each candidate.
        self.hard = torch.full((runs, M, 3), 0.15, device=device)
        self.hard.scatter_(2, view.guess[..., None], 0.7)
        self.given = torch.zeros((runs, M, K, 3, 6), device=device)
        self.old = torch.zeros((runs, M, 6), device=device)  # replaced, but integrated
        self.tested = torch.zeros((runs, M, K), dtype=torch.bool, device=device)
        self.drafted = torch.zeros_like(self.tested)  # does it come from a draft?
        # The conditions at the start of the job of each worker: posts that it reads,
        # how many of them report a bug, mocks, other candidates. And how often a parent
        # changed since then.
        self.reads = torch.zeros_like(view.job)
        self.reports = torch.zeros_like(view.job)
        self.mocked = torch.zeros_like(view.job, dtype=torch.bool)
        self.merged = torch.zeros_like(view.job, dtype=torch.bool)
        self.moves = torch.zeros_like(view.job)

    def keep(self, rows):
        vars(self).update({k: keep(v, rows) for k, v in vars(self).items()})

    @property
    def find(self):
        """[run, N, 6]: chance to report a bug in each state."""
        if self.known is not None:
            return self.known.find
        rate = self._find / self._find_n
        # No kind has fewer reports than a right program.
        both = [RIGHT, HIDDEN]
        false = self._find[..., both].sum(2) / self._find_n[..., both].sum(2)
        rate = torch.maximum(rate, false[..., None])
        rate[..., RIGHT] = rate[..., HIDDEN] = false
        return rate

    @property
    def false(self):
        return self.find[..., RIGHT]

    @property
    def silent(self):
        """[run, N]: chance of no result."""
        if self.known is not None:
            return self.known.silent
        failed = self.view.failed_jobs.sum(2) + WEIGHT * self._silent
        return failed / (self.view.done_jobs.sum(2) + WEIGHT)

    @property
    def skill(self):
        """[run, N, 3]: chance of a right draft for each difficulty."""
        if self.known is not None:
            return self.known.skill
        return self._skill / self._skill_n

    @property
    def speed(self):
        """[run, N]: minutes of a draft."""
        if self.known is not None:
            return self.known.speed
        minutes, length = self.view.pace.unbind(2)
        return (minutes + WEIGHT * self._speed) / (length + WEIGHT)

    def trust(self):
        """[run, N]: how much more often a worker reports a bug if there is one."""
        find = self.find
        return find[..., SIMPLE : SPEED + 1].mean(2) - find[..., RIGHT]

    @property
    def state(self):
        """[run, M, K, 6]: chance of each hidden state. All 0 without a candidate."""
        return (self.hard[:, :, None, :, None] * self.given).sum(3)

    def right(self):
        """[run, M, K]"""
        return self.state[..., RIGHT]

    def module_right(self):
        """[run, M]: chance that the integrated version is right."""
        live = self.view.live.clamp(min=0)[..., None]
        new = self.right().gather(2, live)[..., 0]
        right = torch.where(self.view.same, new, self.old[..., RIGHT])
        return right * (self.view.live >= 0)

    def detail(self, level, posts, reports, wrong):
        """Expected odds factor of a fix that reads `posts` posts of this level about
        a program that is wrong with chance `wrong`. Only the `reports` of a bug among
        them can have a detail."""
        level = torch.as_tensor(level, device=self.device)
        loss = torch.tensor([_middle(p) for p in RANGES["loss"]], device=self.device)
        useful = (1 - loss[(level - SUMMARY).clamp(min=0)]) * wrong
        load = torch.tensor(LOAD, device=self.device)[level.clamp(min=0)]
        heavy = (-MIDDLE["overload"] * load * posts).exp()
        rich = 1 + (MIDDLE["gain"] - 1) * (1 - (1 - useful) ** reports) * heavy
        factor = torch.where(level == BIT, MIDDLE["bit"], rich)
        return torch.where(posts > 0, factor, 1.0)

    def update(self, view: View) -> None:
        """Takes what changed since the last view. Call it after each order."""
        last, self.view = self.view, view
        started = (last.job < 0) & (view.job >= 0) & (view.job < COMPACT)
        r = started.any(dim=1).nonzero()[:, 0]
        if len(r):
            self._job_started(last, r, started[r].long().argmax(dim=1))
        ended = (last.job >= 0) & (view.job < 0)
        r = ended.any(dim=1).nonzero()[:, 0]
        if len(r):
            self._job_ended(last, r, ended[r].long().argmax(dim=1))
        new = (view.live != last.live) | (view.same & ~last.same)
        r = new.any(dim=1).nonzero()[:, 0]
        if len(r):
            self._integrated(r, new[r].long().argmax(dim=1))

    def _job_started(self, last, r, worker):
        view, at = self.view, (r, worker)
        module, slot = view.module[at], view.slot[at]
        which = tables(self.device).which[view.message[at]]
        time = last.post_time[r, module, slot]
        chosen = chosen_posts(time, self.trust()[r], which)
        self.reads[at] = chosen.sum(dim=1)
        self.reports[at] = (chosen & last.post_bug[r, module, slot]).sum(dim=1)
        self.mocked[at] = last.mocks[r, module]
        self.merged[at] = last.exists[r, module].sum(dim=1) > 1
        self.moves[at] = 0

    def _job_ended(self, last, r, worker):
        view, at = self.view, (r, worker)
        job, module, slot = last.job[at], last.module[at], last.slot[at]
        target = r, module, slot
        message = tables(self.device).level[last.message[at]]
        fresh = view.version[target] > last.version[target]
        w = (((job == DRAFT) | (job == FIX)) & fresh).nonzero()[:, 0]
        if len(w):
            self._new_version(
                *(last, r[w], worker[w], job[w], module[w], slot[w], message[w])
            )
        change = view.verdicts[target] - last.verdicts[target]
        change = change[torch.arange(len(r), device=self.device), worker]
        heard = ((job == UNIT) | (job == JOIN)) & (change[:, 1:].sum(dim=1) > 0)
        w = heard.nonzero()[:, 0]
        if len(w):
            bug = change[w, BUG] > 0
            self._verdict(
                *(last, r[w], worker[w], job[w], module[w], slot[w], message[w], bug)
            )

    def _tired(self, last, r, worker, job):
        """Odds factor of the context at the start of the job that ended now."""
        growth = torch.tensor(GROWTH, device=self.device)[job]
        length = (last.context[r, worker] - growth - FRESH).clamp(min=0)
        return (-MIDDLE["decay"] * length / LONG).exp()

    def _new_version(self, last, r, worker, job, module, slot, message):
        target = r, module, slot
        # The integrated version stays the old one.
        was_live = last.same[r, module] & (last.live[r, module] == slot)
        old = self.state[target]
        self.old[r, module] = torch.where(was_live[:, None], old, self.old[r, module])
        odds = self._tired(last, r, worker, job)
        posts, reports = self.reads[r, worker], self.reports[r, worker]
        gain = self.detail(message, posts, reports, 1 - old[:, RIGHT])
        gain = gain * torch.where(self.merged[r, worker], MIDDLE["merge"], 1.0)
        odds = torch.where(job == FIX, odds * gain, odds)
        skill = more_odds(self.skill[r, worker], odds[:, None])
        # Each change of a parent during the job can break it.
        broken = 1 - (1 - MIDDLE["ripple"]) ** self.moves[r, worker][:, None]
        given = torch.empty((len(r), 3, 6), device=self.device)
        given[..., SIMPLE:] = ((1 - skill) / 5)[..., None]
        given[..., RIGHT] = skill * (1 - broken)
        given[..., INTERFACE] += skill * broken
        self.given[target] = given
        self.tested[target], self.drafted[target] = False, job == DRAFT

    def chance(self, r, worker, job, author, mocks, odds, copied):
        """[case, 6]: chance of a report in each state, without wrong ancestors."""
        find = self.find[r, worker]
        false = find[:, [RIGHT]]
        chance = torch.maximum(more_odds(find, odds[:, None]), false)
        family = self.view.family
        related = family[r, worker] == family[r, author.clamp(min=0)]
        blind = torch.zeros_like(find)
        blind[:, LOGIC : SPEED + 1] = copied[:, None]
        blind = 1 - (1 - blind) * (1 - MIDDLE["family"] * related[:, None])
        blind[:, RIGHT] = blind[:, HIDDEN] = 1.0
        blind[:, INTERFACE].masked_fill_((job == UNIT) & ~mocks, 1.0)
        return blind * false + (1 - blind) * chance

    def _verdict(self, last, r, worker, job, module, slot, message, bug):
        target = r, module, slot
        mocks, posts = self.mocked[r, worker], self.reads[r, worker]
        level = message.clamp(min=0)
        copy = MIDDLE["copy"] * torch.tensor(COPY, device=self.device)[level]
        load = torch.tensor(LOAD, device=self.device)[level]
        reads = (posts > 0) & (level > BIT)
        odds = self._tired(last, r, worker, job)
        heavy = (-MIDDLE["overload"] * load * posts).exp()
        odds = odds * torch.where(reads, MIDDLE["read"] * heavy, 1.0)
        odds = odds * torch.where((job == UNIT) & mocks, MIDDLE["mock"], 1.0)
        author = self.view.author[target]
        chance = self.chance(
            r, worker, job, author, mocks, odds, 1 - (1 - copy) ** posts
        )
        # The verdict is about the version at the start. Some of the programs that a
        # parent broke since then were still right.
        kept = (1 - MIDDLE["ripple"]) ** self.moves[r, worker]
        state = self.state[target]
        moved = state[:, RIGHT] * (1 / kept - 1)
        moved = (moved / state[:, INTERFACE].clamp(min=1e-9)).clamp(max=1)
        mixed = moved * chance[:, RIGHT] + (1 - moved) * chance[:, INTERFACE]
        chance[:, INTERFACE] = mixed
        plain = chance
        if (job == JOIN).any():
            others = self.module_right()[r].clamp(min=1e-6).log()
            fine = (others * self.view.ancestors[r, module]).sum(dim=1).exp()
            blamed = MIDDLE["mask"] * (1 - fine) * (job == JOIN)
            chance = 1 - (1 - chance) * (1 - blamed[:, None])
        like = torch.where(bug[:, None], chance, 1 - chance)
        before = self.state[target][:, RIGHT]
        given = self.given[target] * like[:, None]
        each = given.sum(dim=2, keepdim=True)
        hard = self.hard[r, module] * each[..., 0]
        self.given[target] = given / each.clamp(min=1e-12)
        self.hard[r, module] = hard / hard.sum(dim=1, keepdim=True).clamp(min=1e-12)
        shows = torch.ones_like(state)
        shows[:, INTERFACE] = ~((job == UNIT) & ~mocks)
        self._learn(r, worker, module, slot, bug, plain, chance, before, shows)

    def _learn(self, r, worker, module, slot, bug, plain, chance, before, shows):
        """Soft counts for the tester and for the author. `shows` [case, 6] is 0 for a
        state that this test cannot find."""
        target, state = (r, module, slot), self.state[r, module, slot]
        # A report can be the fault of an ancestor, and then it says nothing.
        own = torch.where(bug[:, None], plain / chance.clamp(min=1e-9), 1.0)
        own = own * shows
        self._find_n[r, worker] += state * own
        self._find[r, worker] += state * own * bug[:, None]
        author = self.view.author[target]
        first = ~self.tested[target]
        now = state[:, RIGHT]
        change = torch.where(first, now, now - before)
        # The skill is the chance of a right draft, so a fix does not show it.
        share = self.hard[r, module] * self.drafted[target][:, None]
        self._skill_n[r, author] += share * first[:, None]
        skill = self._skill[r, author] + share * change[:, None]
        self._skill[r, author] = skill.clamp(min=0.01)
        self.tested[target] = True

    def _integrated(self, r, module):
        """The children that have work can break."""
        child = self.view.parents[r, :, module]
        self.moves[r] += child.gather(1, self.view.module[r]).long()
        move = MIDDLE["ripple"] * child
        for table, share in (
            (self.given, move[..., None, None]),
            (self.old, move),
        ):
            part = table[r]
            hurt = part[..., RIGHT] * share
            part[..., RIGHT] -= hurt
            part[..., INTERFACE] += hurt
            table[r] = part
