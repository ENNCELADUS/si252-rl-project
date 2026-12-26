"""Checks the policy network of the SWE simulation and its training."""

from functools import lru_cache, partial

import pytest
import torch
from test_swe_dag import seeded

from cheap_teams import swe_ppo
from cheap_teams.swe_dag import (
    COMPACT,
    FRESH,
    INTEGRATE,
    ITEM,
    K,
    M,
    World,
    draw,
    what,
    who,
)
from cheap_teams.swe_directors import Adaptive, settings
from cheap_teams.swe_ppo import (
    Learned,
    Order,
    Runs,
    Settings,
    Teacher,
    advantages,
    describe,
    link,
    look,
    random_teams,
    train,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def states(runs=64, steps=60):
    """Views and beliefs from the middle of projects."""
    world = random_teams(seeded(), runs)
    director = Adaptive(settings("adaptive", runs, "cpu"))
    for _ in range(steps):
        world.step(*director(world.view()))
    assert (world.money >= -1e-6).all()
    director.belief.update(world.view())
    return world, director.belief


def new_net(seed=0):
    torch.manual_seed(seed)
    net, critic = swe_ppo.make(seeded(seed), width=32, layers=2)
    # At the start, the last layers are almost 0. Then the tests would see nothing.
    for part in (net.of_project, net.of_module, net.of_candidate[2]):
        torch.nn.init.normal_(part.weight, std=0.5)
    return net, critic


def test_all_orders_of_a_state_have_a_total_chance_of_1_and_are_allowed():
    world, belief = states(runs=6)
    net, _ = new_net()
    view = world.view()
    x = look(view, belief)
    total = torch.zeros(6)
    logs, tokens = net.items(x)
    assert (logs.exp()[~x.items] == 0).all()
    for item in range(len(ITEM)):
        items = torch.full((6,), item)
        can, links = who(view, items), link(view, items)
        workers, mixed = net.workers(x, tokens, items, links, can)
        for worker in range(20):
            chosen = torch.full((6,), worker)
            chance = (logs[:, item] + workers[:, worker]).exp()
            needs = can.any(dim=1)
            assert (chance[needs & ~can[:, worker]] == 0).all()
            if not (chance > 0).any():
                continue
            messages = net.messages(mixed, chosen, what(view, items, chosen)).exp()
            assert (messages[~what(view, items, chosen)] == 0).all()
            total += (chance[:, None] * messages).sum(dim=1)
    assert torch.allclose(total, torch.ones(6), atol=1e-4)


@pytest.mark.parametrize("workers", [1, 10, 20])
def test_the_network_plays_whole_projects_with_allowed_orders(workers):
    project, team = draw(seeded(), 60, workers)
    world, director = World(project, team, seeded(1)), Learned(new_net()[0])
    rows = torch.arange(60)
    for _ in range(6000):
        view = world.view()
        item, worker, message, trust = director(view)
        on = ~world.done
        assert view.items[rows, item][on].all()
        needs = on & who(view, item).any(dim=1)
        assert who(view, item)[rows, worker][needs].all()
        assert what(view, item, worker)[rows, message][on].all()
        world.step(item, worker, message, trust)
        if world.done.all():
            return
    raise AssertionError("a project does not end")


def test_the_places_of_workers_modules_and_candidates_do_not_matter():
    world, belief = states()
    net, _ = new_net()
    view = world.view()
    x = look(view, belief)
    rng = seeded(4)
    order, before = net.act(view, x, rng)
    n, m, k = (torch.randperm(size, generator=rng) for size in (20, M, K))
    other = x._replace(
        module=x.module[:, m],
        candidate=x.candidate[:, m][:, :, k],
        worker=x.worker[:, n],
        pair=x.pair[:, n][:, :, m],
        edge=x.edge[:, m][:, :, m],
        real=x.real[:, m],
        here=x.here[:, n],
    )
    # The new number of each item.
    new_m, new_k, new_n = m.argsort(), k.argsort(), n.argsort()
    place = torch.zeros(len(ITEM), dtype=torch.long)
    for (job, module, slot), index in ITEM.items():
        if job >= COMPACT and job != INTEGRATE:
            place[index] = index
            continue
        has_slot = (job, 0, 1) in ITEM
        new_slot = new_k[slot].item() if has_slot else 0
        place[index] = ITEM[job, new_m[module].item(), new_slot]
    items = torch.zeros_like(x.items)
    items[:, place] = x.items
    moved = Order(
        item=place[order.item],
        worker=new_n[order.worker],
        message=order.message,
        who=order.who[:, n],
        what=order.what,
        link=order.link[:, n],
    )
    no_worker = ~order.who.any(dim=1)
    moved = moved._replace(worker=torch.where(no_worker, 0, moved.worker))
    after, _ = net.rate(other._replace(items=items), moved)
    assert torch.allclose(before, after, atol=1e-4)


def test_the_order_of_candidates_does_not_matter_for_any_job():
    """Also for an integration test of a candidate that is not the first one."""
    world, belief = states()
    world.live[:], world.same[:] = 1, True
    view = world.view()
    x = look(view, belief)
    net, _ = new_net()
    k = torch.tensor([1, 0, 2])
    other = x._replace(candidate=x.candidate[:, :, k])
    can = torch.ones_like(x.here)
    for job in range(COMPACT):
        has_slot = (job, 0, 1) in ITEM
        item = torch.full((64,), ITEM[job, 2, 1 if has_slot else 0])
        moved = torch.full((64,), ITEM[job, 2, 0])
        links = link(view, item)
        before, _ = net.workers(x, net.items(x)[1], item, links, can)
        after, _ = net.workers(other, net.items(other)[1], moved, links, can)
        assert torch.allclose(before, after, atol=1e-5), job


def test_empty_places_do_not_change_the_orders_of_the_heuristic():
    project, team = draw(seeded(), 80, 20)
    small = type(team)(*(v[:, :5] for v in team))
    absent = torch.arange(20) >= 5
    large = team._replace(price=team.price.masked_fill(absent, torch.inf))
    worlds = [World(project, t, seeded(1)) for t in (small, large)]
    directors = [Adaptive(settings("adaptive", 80, "cpu")) for _ in worlds]
    for _ in range(150):
        views = [w.view() for w in worlds]
        assert torch.equal(views[0].items, views[1].items)
        orders = [d(v) for d, v in zip(directors, views, strict=True)]
        on = ~worlds[0].done
        needs = who(views[0], orders[0][0]).any(dim=1) & on
        assert torch.equal(orders[0][0][on], orders[1][0][on])
        assert torch.equal(orders[0][1][needs], orders[1][1][needs])
        for w, o in zip(worlds, orders, strict=True):
            w.step(*o)


def test_the_network_does_not_see_hidden_values():
    world, belief = states()
    x = look(world.view(), belief)
    team, project = world.team, world.project
    world.team = team._replace(skill=team.skill * 0.3, find=team.find * 0.3)
    world.project = project._replace(ripple=project.ripple * 0, hard=project.hard * 0)
    world.state = world.state.where(world.state < 0, 5)
    world.live_state[:] = 3
    again = look(world.view(), belief)
    assert all(torch.equal(a, b) for a, b in zip(x, again, strict=True))


def test_the_rewards_of_a_project_are_its_objective():
    """The first project of each place, also after places start again."""
    runs = Runs(lambda count: random_teams(seeded(3), count), 100)
    first = World(runs.world.project, runs.world.team, seeded(0)).project
    money, minutes = first.money.clone(), first.minutes.clone()
    net, rng = new_net()[0], seeded(5)
    total, on = torch.zeros(100), torch.ones(100, dtype=torch.bool)
    used, score = torch.zeros(100), torch.zeros(100)
    for _ in range(3000):
        world = runs.world
        before = world.money.clone()
        now = world.now.clone()
        order, _ = net.act(runs.view, look(runs.view, runs.belief), rng)
        step, results = world.step, {}

        def spy(*args, step=step, world=world, results=results):
            step(*args)
            results["score"] = world.result().score
            results["money"], results["now"] = world.money.clone(), world.now.clone()

        world.step = spy
        reward, done = runs.step(*order[:3])
        del world.step
        total += reward * on
        used += on * (before - results["money"]) / money
        used += on * (results["now"] - now) / minutes
        score = torch.where(on & done, results["score"], score)
        on &= ~done
        if not on.any():
            break
    assert not on.any()
    assert torch.allclose(total, score - 0.05 * used, atol=1e-4)
    # The belief of the new projects belongs to them.
    exists = runs.world.state >= 0
    assert torch.equal(runs.belief.state.sum(3) > 0.5, exists)


def test_a_new_project_does_not_change_what_was_stored():
    runs, rng = Runs(lambda count: random_teams(seeded(3), count), 64), seeded(5)
    net, _ = new_net()
    ended = 0
    for _ in range(40):
        x = look(runs.view, runs.belief)
        order, log = net.act(runs.view, x, rng)
        _, done = runs.step(*order[:3])
        ended += done.sum()
        assert torch.allclose(net.rate(x, order)[0], log, atol=1e-4)
    assert ended > 10


def test_the_advantages_are_the_returns_if_nothing_is_smoothed():
    values = [torch.tensor([0.5]), torch.tensor([0.2]), torch.tensor([9.0])]
    rewards = [torch.tensor([1.0]), torch.tensor([2.0])]
    ends = [torch.tensor([False]), torch.tensor([True])]
    gains = advantages(values, rewards, ends, 1.0)
    assert [g.item() for g in gains] == pytest.approx([2.5, 1.8])
    gains = advantages(values, rewards, ends, 0.0)
    assert [g.item() for g in gains] == pytest.approx([0.7, 1.8])


def test_groups_of_similar_teams_do_not_change_the_training(monkeypatch):
    # Not the weights: Adam makes the rounding of a gradient of 0 much larger. And no
    # clipping: it would hide a wrong size of the gradient.
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *_: None)
    found = []
    for groups in (1, 4):
        rng, (net, critic) = seeded(), new_net()
        runs = Runs(partial(random_teams, rng), 64)
        s = Settings(updates=2, steps=4, batch=128, only_critic=1, groups=groups)
        train(net, critic, runs, rng, s)
        found += [[p.grad.flatten() for p in net.parameters()]]
        found += [[p.grad.flatten() for p in critic.parameters()]]
    policy, judge, policy_groups, judge_groups = map(torch.cat, found)
    assert (policy - policy_groups).norm() < 1e-4 * policy.norm()
    assert (judge - judge_groups).norm() < 1e-4 * judge.norm()


def test_the_training_can_stop_before_the_end_of_its_plan():
    rng, (net, critic) = seeded(), new_net()
    seen = []
    s = Settings(updates=600, steps=2, batch=8, epochs=1, stop=3)
    runs = Runs(partial(random_teams, rng), 8)
    train(net, critic, runs, rng, s, lambda update, _: seen.append(update))
    assert seen == [0, 1, 2]


def test_the_network_can_learn_one_order_for_each_state():
    world, belief = states(runs=256)
    view = world.view()
    x = look(view, belief)
    tuned = {key: v[0].item() for key, v in settings("adaptive", 1, "cpu").items()}
    label = describe(view, *Teacher({5: tuned}, "cpu")(view, belief))
    net = new_net()[0]
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    losses = []
    for _ in range(150):
        loss = -net.rate(x, label)[0].mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0]


# A small project with an exact best plan: 2 free modules, 2 equal workers, all bugs
# are simple, and tests make no errors. Only money is short, in tenths of a draft.
SKILL, MONEY, VALUES = 0.4, 40, (0.6, 0.4)


class SmallWorld(World):
    def step(self, *order):
        super().step(*order)
        # The price of a job stays the same.
        self.context[:], self.known[:] = FRESH, True


def small_world(runs, seed=[100]):  # noqa: B006
    seed[0] += 1
    rng = torch.Generator(DEVICE).manual_seed(seed[0])
    project, team = draw(rng, runs, 2)
    zero, one = torch.zeros(runs, device=DEVICE), torch.ones(runs, device=DEVICE)
    first = torch.arange(M, device=DEVICE) < 2
    value = torch.zeros(M, device=DEVICE)
    value[:2] = torch.tensor(VALUES)
    calm = dict.fromkeys(("ripple", "family", "copy", "overload", "decay"), zero)
    calm |= dict.fromkeys(("bit", "gain", "merge", "read", "mock"), one)
    project = project._replace(
        real=first.expand(runs, -1).clone(),
        parents=project.parents & False,
        ancestors=project.ancestors & False,
        layer=project.layer * 0,
        value=value.expand(runs, -1).clone(),
        kinds=torch.eye(5, device=DEVICE)[0].expand(runs, -1).clone(),
        minutes=one * 1e7,
        # A context of 4K tokens has the factor 0.6.
        money=one * 0.01 * 0.6 * (MONEY + 0.5) / 10,
        **calm,
    )
    find = torch.ones_like(team.find)
    find[..., [0, 5]] = 0
    same = torch.ones_like(team.price)
    team = team._replace(
        price=same * 0.01,
        steep=same,
        skill=torch.full_like(team.skill, SKILL),
        find=find,
        silent=same * 0,
    )
    world = SmallWorld(project, team, rng)
    world.known[:] = True
    return world


@lru_cache(None)
def best(one, two, money):
    """The best expected score. A module is the sorted states of its programs: G is
    right, U is not tested, X has a bug."""

    def now(module):
        return 1.0 if "G" in module else SKILL if "U" in module else 0.0

    price = 0.05 / (MONEY + 0.5)
    result = VALUES[0] * now(one) + VALUES[1] * now(two)
    for place, module in enumerate((one, two)):
        other = (one, two)[1 - place]

        def after(states, cost, place=place, other=other):
            pair = tuple("".join(sorted(s)) for s in (states, other))
            pair = pair if place == 0 else pair[::-1]
            return best(*pair, money - cost) - price * cost

        if len(module) < K and money >= 10:
            result = max(result, after(module + "U", 10))
        if "U" in module and money >= 4:
            good = after(module.replace("U", "G", 1), 4)
            bad = after(module.replace("U", "X", 1), 4)
            result = max(result, SKILL * good + (1 - SKILL) * bad)
        if "X" in module and money >= 5:
            result = max(result, after(module.replace("X", "U", 1), 5))
    return result


@pytest.mark.skipif(DEVICE == "cpu", reason="takes minutes without an NVIDIA card")
def test_ppo_finds_the_best_plan_of_a_small_project():
    exact = best("", "", MONEY)
    torch.manual_seed(0)
    rng = torch.Generator(DEVICE).manual_seed(0)
    net, critic = swe_ppo.make(
        rng, width=32, layers=1, teams=lambda _, n: small_world(n)
    )
    s = Settings(updates=80, steps=32, batch=2048, epochs=4, rate=2e-3, only_critic=4)
    train(net, critic, Runs(small_world, 512), rng, s._replace(entropy=0.02))
    world, director = small_world(20_000), Learned(net, heat=0)
    while not world.done.all():
        world.step(*director(world.view()))
    found = world.result().objective.mean().item()
    assert exact - 0.02 < found < exact + 0.012, (found, exact)
