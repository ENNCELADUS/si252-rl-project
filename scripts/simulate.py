"""Trains the RL rule, and makes outputs 1-5 of docs/lead-team-design.md.

Writes results/rule.npz, the tables `sim_...` in results/results.sqlite, and the figures
in docs/figures/. Name parts to run only these.
"""

import argparse
import os
import sqlite3
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from cheap_teams.arena import (
    ALONE_ROUTINES,
    CALL_PRICES,
    FIXED,
    GPT_CALL,
    WORKER_ROUTINES,
    Result,
    alone,
    copies,
    draw_sides,
    objective,
    pick,
    play,
    typical_use,
)
from cheap_teams.lead import (
    ACTIONS,
    FULL,
    GEMMA,
    LEAD,
    PREPARE,
    QWEN,
    READ,
    REST,
    SHORT,
    STOP,
    TEST,
    Side,
    allowed,
    best_plan,
    has,
    more_odds,
)
from cheap_teams.ppo import Net, load_rule, rule, save_rule, train

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RULE = ROOT / "results/rule.npz"
DATABASE = ROOT / "results/results.sqlite"
FIGURES = ROOT / "docs/figures"
SEED, UPDATES, FEWER_UPDATES, WORKERS = 252, 2000, 600, 9
REPEATS = (0, 0.25, 0.5, 0.75, 1)
WORLDS = {f"repeat-{c:g}": {"repeat": c} for c in REPEATS[1:]}
WORLDS = {"model": {}, **WORLDS, "keep": {"keep": 0.5}}
MAP_WORLDS = ("model", "repeat-1", "keep")
ROUTINES = ALONE_ROUTINES | WORKER_ROUTINES
SHARES = np.linspace(0, 0.6, 7)  # kappa_B; kappa_C is 0.6 - kappa_B
ODDS = np.geomspace(0.7, 5, 9)  # odds of GPT, compared with the lead
FALSE = (0.05, 0.15, 0.3)
TALK = (1, 3, 10, 30)  # factors for the price of reading
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919"
DIVERGING = LinearSegmentedColormap.from_list(
    "gpt-team", ["#a82a2b", "#ec4647", "#efefef", "#338ced", "#0f4a96"]
)


# Output 3: take one decision away from the rule.
def _without(actions):
    return lambda view, mask: mask & ~actions


def _posts(level):
    """Only posts of this level, except where only the other one is possible."""
    this, other = has(level), has(SHORT if level == FULL else FULL)

    def limit(view, mask):
        return mask & ~(other & (mask & this).any(axis=1, keepdims=True))

    return limit


def _stop_as_routine(view, mask):
    """Submit exactly when the fixed routine submits."""
    stop = ROUTINES[FIXED](view) == STOP
    return mask & (stop[:, None] == (np.arange(len(ACTIONS)) == STOP))


LIMITS = {
    "nothing": None,
    "Gemma never works": _without(~has(REST, GEMMA) & ~has("submit")),
    "Qwen never works": _without(~has(REST, QWEN) & ~has("submit")),
    "the lead never tests": _without(has(TEST, LEAD)),
    "nobody prepares": _without(has(PREPARE)),
    "testers never read": _without(has(READ)),
    "the lead gets only short posts": _posts(SHORT),
    "the lead gets only full posts": _posts(FULL),
    "submit as the fixed routine": _stop_as_routine,
}


def store(table, columns, rows):
    with closing(sqlite3.connect(DATABASE, timeout=60)) as db, db:
        db.execute(f"DROP TABLE IF EXISTS {table}")
        db.execute(f"CREATE TABLE {table} ({', '.join(columns)})")
        marks = ", ".join("?" * len(columns))
        plain = ([v.item() if hasattr(v, "item") else v for v in row] for row in rows)
        db.executemany(f"INSERT INTO {table} VALUES ({marks})", plain)


def interval(values):
    """Mean and half of the 95% interval over teams, in points."""
    values = 100 * np.asarray(values)
    return values.mean(), 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def show(title, named):
    print(f"\n{title}")
    for name, values in named.items():
        print(f"  {name:34} {'%6.2f ± %.2f' % interval(values)}", flush=True)


def simulate(job):
    """Mean score, money and minutes of one policy, for each side."""
    sides, policy, world, runs, seed = job
    policy = rule(load_rule(RULE)) if policy == "RL rule" else ROUTINES[policy]
    return average(sides, policy, runs, seed, **WORLDS[world])


def average(sides, policy, runs, seed, **world) -> Result:
    rows = np.repeat(np.arange(len(sides.money)), runs)
    rng = np.random.default_rng(seed)
    total = np.zeros((3, len(sides.money)))
    # Small batches stay in the cache of the processor.
    for chunk in np.array_split(rows, max(1, len(rows) // 4_000)):
        result = play(pick(sides, chunk), policy, rng, **world)
        for sums, values in zip(total, result, strict=True):
            sums += np.bincount(chunk, values, len(sums))
    return Result(*total / runs)


def train_rule(pool):
    rng = np.random.default_rng(SEED)
    net = Net(len(ACTIONS), rng)
    gains = list(train(net, rng, UPDATES))
    save_rule(net, RULE)
    rows = [(SEED, k, g) for k, g in enumerate(gains)]
    store("sim_training", ("seed", "update_id", "objective"), rows)


def train_fixed(k):
    """PPO for one known team with 4 steps. Returns the best plan and the rule."""
    side = pick(draw_sides(np.random.default_rng(SEED + 1), 8, steps=4)[0], k)
    rng = np.random.default_rng(SEED + k)
    net = Net(len(ACTIONS), rng)
    for _ in train(net, rng, FEWER_UPDATES, teams=lambda _, runs: copies(side, runs)):
        pass
    result = play(copies(side, 200_000), rule(net), np.random.default_rng(k))
    return best_plan(side), result.objective.mean()


def check(pool, teams=160):
    """Does PPO come near to the best plan, and what does an unknown team cost?"""
    fixed = pool.map(train_fixed, range(8), chunksize=1)
    sides, _ = draw_sides(np.random.default_rng(SEED + 2), teams, steps=4)
    plans = pool.map(best_plan, [pick(sides, k) for k in range(teams)], chunksize=1)
    names = ("RL rule", *ROUTINES)
    jobs = [(sides, p, "model", 2000, SEED + 3) for p in names]
    played = dict(zip(names, pool.map(simulate, jobs, chunksize=1), strict=True))
    rows = [("one known team", "PPO", k, *pair) for k, pair in enumerate(fixed)]
    rows += [
        ("random teams", p, k, plans[k], r.objective[k])
        for p, r in played.items()
        for k in range(teams)
    ]
    store("sim_check", ("teams", "policy", "team_id", "best_plan", "objective"), rows)
    best, mine = np.array(fixed).T
    show("Lost to the best plan, one known team", {"PPO": best - mine})
    lost = {p: plans - r.objective for p, r in played.items()}
    show("Lost to the best plan, random teams, 4 steps", lost)


def decisions(sides, seed, best):
    """What the RL rule does, and how often two routines do something else: the one of
    the real test, and `best`."""
    steps = []
    result = play(sides, rule(load_rule(RULE)), np.random.default_rng(seed), steps)
    mine = np.concatenate([choice for *_, choice in steps])
    routine, other = (
        np.concatenate([ROUTINES[name](view) for _, view, _ in steps])
        for name in (FIXED, best)
    )
    full = np.concatenate([allowed(v)[:, has(FULL)].any(axis=1) for _, v, _ in steps])

    def share(chosen, among):
        return chosen[mine][among].mean()

    fixes = (has(SHORT) | has(FULL))[mine]
    tests = (has(TEST) | has(READ))[mine]
    workers = (has(TEST, GEMMA) | has(READ, GEMMA)) & (
        has(TEST, QWEN) | has(READ, QWEN)
    )
    runs = len(result.score)
    return {
        "steps in one run": len(mine) / runs,
        "steps where the fixed routine differs": (mine != routine).mean(),
        "steps where the best routine differs": (mine != other).mean(),
        "fixes with full posts, if possible": share(has(FULL), fixes & full),
        "test steps with a reader": share(has(READ), tests),
        "test steps with both workers": share(workers, tests),
        "test steps with the lead": share(has(TEST, LEAD), tests),
        "slow program jobs in one run": has(PREPARE, QWEN)[mine].sum() / runs,
        "generator jobs in one run": has(PREPARE, GEMMA)[mine].sum() / runs,
    }


def compare(team, gpt):
    """For each case: a higher score, a win, and a loss (docs/research-question.md)."""
    better = np.stack(
        [team.score - gpt.score, gpt.money - team.money, gpt.minutes - team.minutes]
    )
    win = (better >= 0).all(axis=0) & (better > 0).any(axis=0)
    loss = (better <= 0).all(axis=0) & (better < 0).any(axis=0)
    return better[0] > 0, win, loss


def worlds(pool, teams=1000, runs=200):
    """Outputs 1 and 5: all policies and GPT in each world.

    One half of the teams selects the best routines, and the other half gives the
    results. So the intervals for the best routines are valid."""
    sides, foes = draw_sides(np.random.default_rng(SEED + 4), 2 * teams)
    lone_sides, last = alone(sides), slice(teams, None)
    names = [("team", p) for p in ("RL rule", *ROUTINES)]
    names += [("GPT", p) for p in ALONE_ROUTINES]

    def models(side, policy):
        if side == "GPT":
            return foes
        return lone_sides if policy in ALONE_ROUTINES else sides

    jobs = [(models(*n), n[1], w, runs, SEED + 5) for w in WORLDS for n in names]
    results = iter(pool.imap(simulate, jobs, chunksize=1))
    rows, wins = [], []
    sides, foes = pick(sides, last), pick(foes, last)
    weaker = foes.skill[:, 0] < sides.skill[:, 0]
    groups = {"all": weaker | True, "below 1": weaker, "above 1": ~weaker}
    for world in WORLDS:
        everything = {name: next(results) for name in names}
        first = {n: r.objective[:teams].mean() for n, r in everything.items()}
        played = {n: pick(r, last) for n, r in everything.items()}
        mine = played["team", "RL rule"].objective
        for (side, p), r in played.items():
            row = [world, side, p, 100 * r.score.mean(), r.money.mean()]
            row += [r.minutes.mean(), 100 * r.objective.mean()]
            row += interval(mine - r.objective) if side == "team" else (None, None)
            rows.append(row)

        def best(side, policies):
            top = max(policies, key=lambda p: first[side, p])
            return top, played[side, top]

        helped, lone = best("team", WORKER_ROUTINES), best("team", ALONE_ROUTINES)
        foe, gpt = best("GPT", ALONE_ROUTINES)
        gap = {
            f"RL rule minus {helped[0]}": mine - helped[1].objective,
            f"RL rule minus the lead alone, {lone[0]}": mine - lone[1].objective,
            f"RL rule minus GPT, {foe}": mine - gpt.objective,
        }
        show(f"World {world}, objective", gap)
        if world == "model":
            routine = helped[0]
        team = {"RL rule": played["team", "RL rule"], helped[0]: helped[1]}
        for p, r in (team | {f"lead alone, {lone[0]}": lone[1]}).items():
            shares = compare(r, gpt)
            for group, chosen in groups.items():
                row = [world, p, foe, group, int(chosen.sum())]
                row += [float(s[chosen].mean()) for s in shares]
                row += interval((r.score - gpt.score)[chosen])
                wins.append(row + [*interval((r.objective - gpt.objective)[chosen])])
    columns = ("world", "side", "policy", "score", "money", "minutes", "objective")
    store("sim_worlds", (*columns, "rule_minus", "rule_error"), rows)
    columns = ("world", "policy", "gpt_policy", "gpt_odds", "teams", "higher_score")
    columns += ("team_wins", "gpt_wins", "score_gap", "score_error")
    store("sim_outcomes", (*columns, "objective_gap", "objective_error"), wins)

    print("\nOutput 1, decisions of the RL rule")
    many = pick(sides, np.repeat(np.arange(teams), 20))
    what = decisions(many, SEED + 6, routine)
    store("sim_actions", ("measure", "value"), what.items())
    for name, value in what.items():
        print(f"  {name:36} {value:.3f}")


def center(share=0.3, false=0.15):
    """A team with values near the middle of the ranges."""
    return Side(
        weights=np.full(3, 1 / 3),
        skill=np.array([0.75, 0.35, 0.1]),
        missing=np.array([0.025, 0.1, 0.3]),
        find=np.full(3, 0.45),
        false=np.full(3, false),
        silent=np.full(3, 0.25),
        kinds=np.array([0.4, share, 0.6 - share]),
        repair=np.array([1, 1.7, 1.7 * 1.3]),
        kit=np.array([2.0, 2.0]),
        reading=np.array(1.3),
        copy=np.array(0.3),
        fail=np.array([0.2, 0.2]),
        partial=np.array([0.45, 0.3, 0.15]),
        slow=np.array([0.45, 0.3, 0.15]),
        **typical_use(),
    )


def center_gpt(odds, false=0.15):
    """GPT with the same tests as the lead. It misses half of its own bugs."""
    team = center(0, false)
    return team._replace(
        skill=more_odds(team.skill, odds),
        kinds=np.array([0.5, 0, 0.5]),
        cost=team.cost / CALL_PRICES[:, None] * np.sqrt(np.prod(GPT_CALL)),
        team=False,
    )


def maps(pool, runs=20_000):
    """Output 2, and the map of output 5. The best plan is only right in the model, and
    only for short runs. So each side plays its best policy of the list."""

    def batch(sides):
        return Side(*map(np.stack, zip(*sides, strict=True)))

    keys = [("model", f) for f in FALSE] + [(w, 0.15) for w in MAP_WORLDS[1:]]
    policies = ("RL rule", *ROUTINES)
    jobs = []
    for world, f in keys:
        team, gpt = (
            batch(center(s, f) for s in SHARES),
            batch(center_gpt(o, f) for o in ODDS),
        )
        jobs += [
            (alone(team) if p in ALONE_ROUTINES else team, p, world, runs, SEED + 7)
            for p in policies
        ]
        jobs += [(gpt, p, world, runs, SEED + 7) for p in ALONE_ROUTINES]
    results = iter(pool.imap(simulate, jobs, chunksize=1))

    def best(names):
        """The policy with the highest objective, for each side of the batch."""
        tables = np.array([next(results) for _ in names])
        top = objective(*np.moveaxis(tables, 1, 0)).argmax(axis=0)
        return Result(*tables[top, :, np.arange(len(top))].T)

    rows, gaps = [], {}
    for world, f in keys:
        team, gpt = best(policies), best(ALONE_ROUTINES)
        gaps[world, f] = 100 * (team.objective[None] - gpt.objective[:, None])
        rows += [
            (world, f, s, o, *(v[i] for v in team), *(v[j] for v in gpt))
            for i, s in enumerate(SHARES)
            for j, o in enumerate(ODDS)
        ]
    columns = ("world", "phi", "kappa_b", "gpt_odds", "team_score", "team_money")
    columns += ("team_minutes", "gpt_score", "gpt_money", "gpt_minutes")
    store("sim_win_map", columns, rows)
    titles = [f"φ = {f}" for f in FALSE]
    draw_maps([gaps["model", f] for f in FALSE], titles, "win-map.png")
    titles = ("The model", "A tester repeats its verdict", "A fix can keep the program")
    draw_maps([gaps[w, 0.15] for w in MAP_WORLDS], titles, "wrong-model.png")
    for key, gap in gaps.items():
        print(f"{key}: the team has a higher objective on {(gap > 0).mean():.2f}")


def draw_maps(gaps, titles, name):
    figure, axes = plt.subplots(
        1, 3, figsize=(10, 3.3), sharex=True, sharey=True, layout="constrained"
    )
    for axis, gap, title in zip(axes, gaps, titles, strict=True):
        image = axis.pcolormesh(
            SHARES, ODDS, gap, cmap=DIVERGING, vmin=-20, vmax=20, shading="gouraud"
        )
        if gap.min() < 0 < gap.max():
            axis.contour(SHARES, ODDS, gap, levels=[0], colors=INK, linewidths=1.6)
        axis.set_yscale("log")
        axis.set_yticks([0.7, 1, 2, 5], ["0.7", "1", "2", "5"])
        axis.minorticks_off()
        axis.set_title(title, fontsize=10)
    bugs = "Share $\\kappa_B$ of bugs that only a model with its own view can find"
    figure.supxlabel(bugs, fontsize=10)
    axes[0].set_ylabel("Odds of GPT, compared\nwith the lead", fontsize=10)
    bar = figure.colorbar(image, ax=axes, shrink=0.8, extend="both")
    bar.set_label("Team minus GPT,\npoints of the objective")
    save(figure, name)


def save(figure, name):
    for axis in figure.axes:
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(figure)


def train_limited(name, seed):
    """The rule without one decision, trained and tested like the others."""
    rng = np.random.default_rng(SEED + 100 + seed)
    net = Net(len(ACTIONS), rng)
    for _ in train(net, rng, FEWER_UPDATES, limit=LIMITS[name]):
        pass
    sides, _ = draw_sides(np.random.default_rng(SEED + 4), 1000)
    return average(sides, rule(net, LIMITS[name]), 200, SEED + 5)


def value(pool, seeds=4):
    """Output 3. Each rule is trained again, with the same number of updates. One
    training changes the result by some tenths of a point, so take several seeds. The
    interval is over teams, and `low` and `high` are the lowest and highest seed."""
    jobs = [(name, seed) for name in LIMITS for seed in range(seeds)]
    tables = np.array(pool.starmap(train_limited, jobs, chunksize=1))
    tables = tables.reshape(len(LIMITS), seeds, 3, -1)
    each = 100 * objective(*np.moveaxis(tables, 2, 0)).mean(axis=2)
    noise = np.sqrt(each.var(axis=1, ddof=1).mean())
    print(f"\nStandard deviation between seeds: {noise:.2f} points")
    results = {n: Result(*t) for n, t in zip(LIMITS, tables.mean(axis=1), strict=True)}
    whole = results["nothing"].objective
    lost = {name: whole - r.objective for name, r in results.items()}
    show("Lost without one decision", lost)
    seeds_lost = each[0] - each
    for name, values in zip(LIMITS, seeds_lost, strict=True):
        print(f"  {name:34} for each seed: {np.round(values, 2)}")
    rows = [
        (n, *map(np.mean, r), *interval(lost[n]), min(by_seed), max(by_seed))
        for (n, r), by_seed in zip(results.items(), seeds_lost, strict=True)
    ]
    columns = ("removed", "score", "money", "minutes", "lost", "error", "low", "high")
    store("sim_decisions", columns, rows)


def talk(pool, teams=1000):
    """Output 4: the same teams with a higher price of reading."""
    rows = []
    for factor in TALK:
        rng = np.random.default_rng(SEED + 4)
        sides, _ = draw_sides(rng, teams, talk=(factor, factor))
        names = ("RL rule", *WORKER_ROUTINES)
        jobs = [(sides, p, "model", 200, SEED + 5) for p in names]
        played = dict(zip(names, pool.map(simulate, jobs, chunksize=1), strict=True))
        mine, half = played.pop("RL rule").objective, teams // 2
        for level in ("short", "full"):  # one half of the teams selects the routine
            group = {p: r.objective for p, r in played.items() if level in p}
            top = max(group, key=lambda p: group[p][:half].mean())
            gap = (mine - group[top])[half:]
            rows.append((factor, f"rule minus {top}", *interval(gap)))
        top = max(played, key=lambda p: played[p].objective[:half].mean())
        many = pick(sides, np.repeat(np.arange(half, teams), 20))
        what = decisions(many, SEED + 6, top)
        rows += [(factor, name, v, None) for name, v in what.items()]
    store("sim_talk", ("factor", "measure", "value", "error"), rows)
    print("\nOutput 4, price of reading")
    for row in rows:
        print("  ", row)


def drivers(pool, teams=100):
    """H9: remove one advantage of the workers at a time, for runs of 4 steps."""
    sides, foes = draw_sides(np.random.default_rng(SEED + 9), teams, steps=4)
    cases = (
        "nothing",
        "the lead finds B bugs too",
        "nobody finds B bugs",
        "workers cost as much as the lead",
        "workers cost as much as GPT",
        "full posts help no more than short ones",
        "nobody prepares",
        "only one worker",
    )
    gone = {"nobody prepares": has(PREPARE)}
    gone["only one worker"] = ~has(REST, QWEN) & ~has("submit")

    def change(k, case):
        side, cost = pick(sides, k), sides.cost[k].copy()
        a, b, c = side.kinds
        kinds, repair = side.kinds, side.repair
        if case == "nobody finds B bugs":
            kinds = np.array([a, 0, b + c])
        elif case == "workers cost as much as the lead":
            cost[GEMMA:] = cost[LEAD]
        elif case == "workers cost as much as GPT":
            cost[GEMMA:] = foes.cost[k, 0]
        elif case == "full posts help no more than short ones":
            repair = repair[[0, 1, 1]]
        left = ~gone.get(case, np.zeros(len(ACTIONS), bool))
        actions = tuple(a for a, stay in zip(ACTIONS, left, strict=True) if stay)
        finds = case == "the lead finds B bugs too"
        side = side._replace(cost=cost, kinds=kinds, repair=repair)
        return side, actions, finds

    def without_workers(side, _, finds):
        a, b, c = side.kinds
        return alone(side._replace(kinds=np.array([a + b, 0, c])) if finds else side)

    changed = [change(k, case) for case in cases for k in range(teams)]
    team = pool.starmap(best_plan, changed, chunksize=1)
    lead = pool.map(best_plan, [without_workers(*c) for c in changed], chunksize=20)
    names = [(case, k) for case in cases for k in range(teams)]
    store(
        "sim_drivers",
        ("removed", "team_id", "team", "lead_alone"),
        [(*name, a, b) for name, a, b in zip(names, team, lead, strict=True)],
    )
    gain = np.subtract(team, lead).reshape(len(cases), teams)
    show("Gain of the workers, after we remove", dict(zip(cases, gain, strict=True)))
    fall = {c: gain[0] - g for c, g in zip(cases, gain, strict=True)}
    show("Fall of this gain", fall)
    prices = [c for c in cases if "cost" in c]
    bugs = fall["the lead finds B bugs too"]
    show("H9: fall without exclusive bugs minus", {c: bugs - fall[c] for c in prices})


def figures(pool):
    with closing(sqlite3.connect(DATABASE)) as db:

        def read(query):
            return list(zip(*db.execute(query), strict=True))

        lines = read("""SELECT world, policy, rule_minus, rule_error FROM sim_worlds
            WHERE side = 'team' AND policy != 'RL rule'""")
        lost = read("""SELECT removed, lost, error FROM sim_decisions
            WHERE removed != 'nothing' ORDER BY lost""")
    rule_minus = {(w, p): (m, e) for w, p, m, e in zip(*lines, strict=True)}

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    names = sorted(ROUTINES, key=lambda p: rule_minus["model", p][0])
    names = [*names[:7], *(p for p in names[7:] if p in ALONE_ROUTINES)][::-1]
    values = [rule_minus["model", p] for p in names]
    left_title = "RL rule minus routine, points of the objective"
    right_title = "Points that the rule loses without one decision"
    for axis, labels, pairs, title in (
        (left, names, values, left_title),
        (right, lost[0], list(zip(*lost[1:], strict=True)), right_title),
    ):
        means, errors = zip(*pairs, strict=True)
        axis.barh(labels, means, xerr=errors, color=BLUE, height=0.6)
        for y, (mean, error) in enumerate(pairs):
            place = (max(mean + error, 0), y)
            axis.annotate(
                f"{mean:.1f}", place, (4, -3), textcoords="offset points", fontsize=9
            )
        axis.axvline(0, color=INK, lw=0.8)
        axis.set_xlabel(title)
        axis.margins(x=0.12)
    figure.tight_layout()
    save(figure, "policies.png")

    figure, axis = plt.subplots(figsize=(6, 3.8))
    repeats = ["model", *(f"repeat-{c:g}" for c in REPEATS[1:])]
    shown = (FIXED, FIXED.replace("2 clean", "1 clean"), "own test")
    for name, color, marker in zip(shown, (ORANGE, AQUA, GRAY), "svD", strict=True):
        means, errors = zip(*(rule_minus[w, name] for w in repeats), strict=True)
        axis.errorbar(
            REPEATS, means, errors, color=color, lw=2, marker=marker, label=name
        )
    axis.axhline(0, color=INK, lw=0.8)
    axis.set_xticks(REPEATS)
    axis.set_xlabel("Chance that a tester repeats its first verdict")
    axis.set_ylabel("RL rule minus routine, points")
    axis.legend(frameon=False, fontsize=9)
    save(figure, "repeated-tests.png")


PARTS = {
    "train": train_rule,
    "check": check,
    "worlds": worlds,
    "maps": maps,
    "value": value,
    "talk": talk,
    "drivers": drivers,
    "figures": figures,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="*", choices=[*PARTS], default=[*PARTS])
    chosen = parser.parse_args().parts
    FIGURES.mkdir(parents=True, exist_ok=True)
    # Each worker process uses one core. The training in this process uses all of them.
    os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with get_context("spawn").Pool(WORKERS) as pool:
        for name, part in PARTS.items():
            if name in chosen:
                part(pool)


if __name__ == "__main__":
    main()
