"""Checks the policy network of the SWE simulation and its training."""

import math
from functools import lru_cache, partial
from itertools import product

import pytest
import torch
from test_swe_dag import cheap, seeded

from cheap_teams import swe_ppo
from cheap_teams.swe_dag import (
    COMPACT,
    DELIVER,
    FRESH,
    INTEGRATE,
    ITEM,
    SIMPLE,
    STRONG,
    K,
    M,
    World,
    draw,
    keep,
    points,
    strong_team,
    what,
    who,
)
from cheap_teams.swe_directors import Adaptive, settings
from cheap_teams.swe_ppo import (
    SIZES,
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
    secrets,
    train,
)
from cheap_teams.swe_scenes import scene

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


def play_cases(cases, change=lambda project: project):
    """A world with one run for each case: a team, a limit and the value of an hour."""
    names, limits, hours = zip(*cases, strict=True)
    project, small = draw(seeded(), len(cases), 20)
    project = project._replace(money=torch.tensor(limits), hour=torch.tensor(hours))
    project = change(project)
    _, strong = strong_team(seeded(1), project, 20)
    team = [
        torch.stack([b[i] if "strong" in n else a[i] for i, n in enumerate(names)])
        for a, b in zip(small, strong, strict=True)
    ]
    size = torch.tensor([int(n.removeprefix("strong ")) for n in names])
    team = type(small)(*team)
    team.price[torch.arange(20) >= size[:, None]] = torch.inf
    return World(project, team, seeded(2))


def new_net(seed=0):
    torch.manual_seed(seed)
    net, critic = swe_ppo.make(seeded(seed), width=32, layers=2)
    # At the start, the last layers are almost 0. Then the tests would see nothing.
    for part in (net.of_project, net.of_module, net.of_candidate[2]):
        torch.nn.init.normal_(part.weight, std=0.5)
    return net, critic


def test_the_training_covers_all_limits_hours_and_teams():
    world = random_teams(seeded(), 8000)
    project, team = world.project, world.team
    parts = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    for values, low, high in ((project.money, 6, 200), (project.hour, 0.7, 20)):
        even = math.log(low) + parts * math.log(high / low)
        assert torch.allclose(values.log().quantile(parts), even, atol=0.1)
    here = team.price.isfinite()
    alone = team.tier[:, 0] == STRONG
    assert alone.float().mean().item() == pytest.approx(1 / 8, abs=0.015)
    assert (here[alone].sum(dim=1) == 1).all() and here[:, 0].all()
    assert set(here[~alone].sum(dim=1).tolist()) == set(SIZES)
    assert (team.tier[~alone] < STRONG).all()
    # The values of the strong model, for the same projects.
    first = type(team)(*(values[alone, 0] for values in team))
    assert torch.equal(first.price, project.strong_price[alone])
    assert torch.equal(first.skill, project.strong[alone])
    assert (first.rating == 0).all() and (first.find[:, SIMPLE] >= 0.4).all()
    assert (first.speed >= 6 - 1e-4).all() and (first.speed <= 11 + 1e-4).all()


@pytest.mark.parametrize("team", ["10", "10/channel /10"])
def test_the_inputs_are_of_normal_size_at_the_ends_of_the_training_range(team):
    cases = [*product(("1", "20", "strong 1"), (6.0, 200.0), (0.7, 20.0))] * 4
    world, rng = play_cases(cases, scene(team)[1]), seeded()
    belief = swe_ppo.Belief(world.view())
    for step in range(1000):
        view = world.view()
        belief.update(view)
        if step % 50 == 0:
            x = look(view, belief)
            for part in (*x[:5], *secrets(world)):
                assert part.isfinite().all()
                assert part.abs().max() <= 10, part.abs().flatten(0, -2).amax(dim=0)
        # Random orders, but nobody delivers while another order is possible.
        likes = view.items.float()
        likes[:, ITEM[DELIVER, 0, 0]] = 1e-9
        item = torch.multinomial(likes, 1, generator=rng)[:, 0]
        can = who(view, item)
        worker = torch.multinomial(can + 1e-9, 1, generator=rng)[:, 0]
        message = torch.multinomial(what(view, item, worker) * 1.0, 1, generator=rng)
        world.step(item, worker, message[:, 0], belief.trust())
    # The play reached what is special about a long project.
    assert world.now.max() > 10 * 60 and world.context.max() > 120_000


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


@pytest.mark.parametrize(
    ("workers", "any_worker"), [(1, False), (10, False), (20, False), (10, True)]
)
def test_the_network_plays_whole_projects_with_allowed_orders(workers, any_worker):
    project, team = draw(seeded(), 60, workers)
    project = cheap(project)
    world = World(project, team, seeded(1))
    director = Learned(new_net()[0], any_worker=any_worker)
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


def test_any_free_worker_can_get_the_job():
    # With heat 0, the network selects the same job in all copies of a state.
    world, _ = states(runs=16)
    copies = 1000
    view = keep(world.view(), torch.arange(16).repeat_interleave(copies))
    item, worker, _, _ = Learned(new_net()[0], heat=0, any_worker=True)(view)
    can = who(view, item)[::copies]
    assert (can.sum(dim=1) > 1).any()
    item, worker = item.view(16, copies), worker.view(16, copies)
    assert (item == item[:, :1]).all()
    share = torch.stack([(worker == n).float().mean(dim=1) for n in range(20)], dim=1)
    needs = can.any(dim=1)
    even = can / can.sum(dim=1, keepdim=True)
    assert torch.allclose(share[needs], even[needs], atol=0.07)
    assert (share[needs][~can[needs]] == 0).all()


def test_a_random_worker_gets_the_message_that_the_network_selects_for_it():
    world, belief = states(runs=64)
    view, net = world.view(), new_net()[0]
    x = look(view, belief)
    order, _ = net.act(view, x, seeded(), heat=0, any_worker=True)
    links, can = link(view, order.item), who(view, order.item)
    _, mixed = net.workers(x, net.items(x)[1], order.item, links, can)
    options = what(view, order.item, order.worker)
    best = net.messages(mixed, order.worker, options).argmax(dim=1)
    assert torch.equal(order.message, best)


def test_a_compact_is_no_work_on_a_module():
    world, belief = states(runs=64)
    view = world.view()
    jobs = torch.where(view.job >= 0, COMPACT, -1)
    x = look(view._replace(job=jobs), belief)
    assert (jobs == COMPACT).any()
    assert (x.pair[..., -1] == 0).all() and (x.module[..., -1] == 0).all()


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
    runs = Runs(lambda count: random_teams(seeded(3), count, change=cheap), 100)
    net, rng = new_net()[0], seeded(5)
    total, on = torch.zeros(100), torch.ones(100, dtype=torch.bool)
    objective = torch.zeros(100)
    for _ in range(3000):
        world = runs.world
        order, _ = net.act(runs.view, look(runs.view, runs.belief), rng)
        step, results = world.step, {}

        def spy(*args, step=step, world=world, results=results):
            step(*args)
            results["objective"] = world.result().objective

        world.step = spy
        reward, done = runs.step(*order[:3])
        del world.step
        total += reward * on
        objective = torch.where(on & done, results["objective"], objective)
        on &= ~done
        if not on.any():
            break
    assert not on.any()
    assert torch.allclose(total, objective, atol=1e-4)
    assert objective.min() < 0 < objective.max()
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


def test_no_objective_is_reported_if_no_project_ended():
    for deliver, objectives, projects in ((-1e3, [], 0), (1e3, [0.0], 16)):
        rng, (net, critic) = seeded(), new_net()
        net.of_project.bias.data[2] = deliver
        found = []
        s = Settings(updates=1, steps=2, batch=16, epochs=1)
        runs = Runs(partial(random_teams, rng), 8)
        train(net, critic, runs, rng, s, lambda _, numbers: found.append(numbers))
        assert found[0]["projects"] == projects
        assert [v for k, v in found[0].items() if k == "objective"] == objectives


def test_the_training_can_stop_before_the_end_of_its_plan():
    rng, (net, critic) = seeded(), new_net()
    seen = []
    s = Settings(updates=600, steps=2, batch=8, epochs=1, stop=3)
    runs = Runs(partial(random_teams, rng), 8)
    train(net, critic, runs, rng, s, lambda update, _: seen.append(update))
    assert seen == [0, 1, 2]


def test_the_teacher_gives_the_order_of_the_director_for_the_nearest_case():
    keys = list(product(("3", "10", "strong 1"), (8.0, 50.0), (1.0, 15.0)))
    table = settings("adaptive", len(keys), "cpu")
    tuned = {
        key: {name: v[i].item() for name, v in table.items()}
        for i, key in enumerate(keys)
    }
    # Team, limit and hour of a project, and the ones of the setting. The scales are
    # logarithmic: 21 is nearer to 50 than to 8, and 5 is nearer to 15 than to 1.
    pairs = [(key, key) for key in keys]
    pairs += [
        (("1", 8.0, 1.0), ("3", 8.0, 1.0)),
        (("5", 19.0, 3.5), ("3", 8.0, 1.0)),
        (("20", 21.0, 5.0), ("10", 50.0, 15.0)),
        (("strong 1", 21.0, 0.7), ("strong 1", 50.0, 1.0)),
        (("strong 1", 6.0, 20.0), ("strong 1", 8.0, 15.0)),
    ]
    cases, expected = zip(*pairs * 4, strict=True)
    index = torch.tensor([keys.index(key) for key in expected])
    world, teacher = play_cases(cases), Teacher(tuned, "cpu")
    director = Adaptive({name: v[index] for name, v in table.items()})
    for _ in range(100):
        view = world.view()
        order = director(view)
        given = teacher(view, director.belief)
        assert all(torch.equal(a, b) for a, b in zip(order[:3], given, strict=True))
        world.step(*order)


def test_the_network_can_learn_one_order_for_each_state():
    world, belief = states(runs=256)
    view = world.view()
    x = look(view, belief)
    tuned = {key: v[0].item() for key, v in settings("adaptive", 1, "cpu").items()}
    teacher = Teacher({(t, 50, 5): tuned for t in ("5", "strong 1")}, "cpu")
    label = describe(view, *teacher(view, belief))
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
# are simple, and tests make no errors. A job takes almost no time. The money is
# enough for 4 drafts. It is counted in tenths of a draft, and each one costs $1.20.
SKILL, MONEY, VALUES, TENTH = 0.4, 40, (0.6, 0.4), 1.2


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
        hour=one,
        money=one * TENTH * (MONEY + 0.5),
        **calm,
    )
    find = torch.ones_like(team.find)
    find[..., [0, 5]] = 0
    same = torch.ones_like(team.price)
    team = team._replace(
        price=same * 10 * TENTH / 0.6,  # a context of 4K tokens has the factor 0.6
        speed=same * 1e-3,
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

    price = points(TENTH, 0, 1)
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
