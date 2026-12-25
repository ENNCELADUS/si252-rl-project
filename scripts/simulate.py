"""Trains the rule for the lead, and makes outputs 1-4 of docs/lead-team-design.md.

Writes results/rule.npz, the tables below in results/results.sqlite, and the figures
in docs/figures/. Takes about 6 minutes without train. Name parts to
run only these: train, maps, drivers, policy, the name of a world for its runs, figures,
wrong.
"""

import argparse
import os
import sqlite3
from contextlib import closing
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from cheap_teams.arena import (
    ALONE_ROUTINES,
    GPT_PRICES,
    TEAM_PRICES,
    WORKER_ROUTINES,
    alone,
    costs,
    draw_sides,
    pick,
    play,
)
from cheap_teams.lead import LEAD, QWEN, TEAM_ACTIONS, Side, best_plan, more_odds
from cheap_teams.ppo import Net, load_rule, rule, save_rule, train

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RULE = ROOT / "results/rule.npz"
DATABASE = ROOT / "results/results.sqlite"
FIGURES = ROOT / "docs/figures"
SEED, UPDATES, WORKERS = 252, 1500, 6
WORLDS = {  # switches of `play`
    "model": {},
    "repeat-0.25": {"repeat": 0.25},
    "repeat-0.5": {"repeat": 0.5},
    "repeat-0.75": {"repeat": 0.75},
    "repeat-1": {"repeat": 1.0},
    "keep": {"keep": 0.5},
    "only-true": {"only_true": True},
    "subtle-high": {"subtle": 1},
    "subtle-low": {"subtle": -1},
    "lead-only": {"lead_only": 0.5},
}
MAP_WORLDS = ("model", "repeat-1", "keep")
LENGTHS = (3, 4, 6, 8, 10, 15, 20)
POLICIES = ALONE_ROUTINES | WORKER_ROUTINES
TEAM_POLICIES = ("RL rule", *POLICIES)
SHARES = np.linspace(0, 0.6, 9)  # kappa_B; kappa_C is 0.6 - kappa_B
ODDS = np.geomspace(0.7, 5, 9)  # odds of GPT, compared with the lead
FALSE = (0.05, 0.15, 0.3)
BUGS = "Share $\\kappa_B$ of bugs that only the workers can find"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, INK = "#8a8a8a", "#191919"
DIVERGING = LinearSegmentedColormap.from_list(
    "gpt-team", ["#a82a2b", "#ec4647", "#efefef", "#338ced", "#0f4a96"]
)


def center(share=0.3, false=0.15, rounds=6):
    """A team with values near the middle of the ranges."""
    lead = np.array([0.75, 0.35, 0.1])
    return Side(
        weights=np.full(3, 1 / 3),
        skill=np.stack([lead, more_odds(lead, 0.2), more_odds(lead, 0.2)]),
        find=np.full(3, 0.45),
        false=np.full(3, false),
        kinds=np.array([0.4, share, 0.6 - share]),
        repair=np.array([1, 1.7, 1.7 * 1.3]),
        partial=np.array([0.45, 0.3, 0.15]),
        cost=costs(TEAM_PRICES, 10e3),
        read=np.array([0, 1e3, 3.5e3]) * TEAM_PRICES[LEAD, 0] / 1e6,
        money=0.5,
        rounds=rounds,
    )


def center_gpt(odds, false=0.15, rounds=6):
    """GPT with the same tests as the lead. It misses half of its own bugs."""
    team = center(0, false, rounds)
    return team._replace(
        skill=np.repeat(more_odds(team.skill[:1], odds), 3, axis=0),
        kinds=np.array([0.5, 0, 0.5]),
        cost=np.full(3, costs(GPT_PRICES, 10e3)),
    )


def copies(side, count):
    return Side(*(np.repeat(np.asarray(f)[None], count, axis=0) for f in side))


def store(table, columns, rows, world=None):
    """Replaces the table, or only its rows of one world."""
    with closing(sqlite3.connect(DATABASE, timeout=60)) as db, db:
        if world is None:
            db.execute(f"DROP TABLE IF EXISTS {table}")
        db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(columns)})")
        if world is not None:
            db.execute(f"DELETE FROM {table} WHERE world = ?", (world,))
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
        print(f"  {name:34} {'%6.2f ± %.2f' % interval(values)}")


def train_rule():
    rng = np.random.default_rng(SEED)
    net = Net(len(TEAM_ACTIONS), rng)
    scores = list(train(net, rng, UPDATES))
    save_rule(net, RULE)
    store(
        "sim_training",
        ("seed", "update_id", "score"),
        [(SEED, k, s) for k, s in enumerate(scores)],
    )


def simulate(job):
    """Mean score, money and rounds of one policy, [3, side], in one world."""
    sides, policy, world, runs, seed = job
    policy = rule(load_rule(RULE)) if policy == "RL rule" else POLICIES[policy]
    rows = np.repeat(np.arange(len(sides.money)), runs)
    rng = np.random.default_rng(seed)
    total = np.zeros((3, len(sides.money)))
    for chunk in np.array_split(rows, max(1, len(rows) // 50_000)):
        result = play(pick(sides, chunk), policy, rng, **WORLDS[world])
        for sums, values in zip(total, result, strict=True):
            sums += np.bincount(chunk, values, len(sums))
    return total / runs


def compare(team, gpt):
    """For each pair of [3, side] tables: a higher score, a win, and a loss.

    A side wins if its score is not lower, its money and rounds are not higher, and one
    of the three is better.
    """
    better = np.stack([team[0] - gpt[0], gpt[1] - team[1], gpt[2] - team[2]])
    win = (better >= 0).all(axis=0) & (better > 0).any(axis=0)
    loss = (better <= 0).all(axis=0) & (better < 0).any(axis=0)
    return better[0] > 0, win, loss


def gpt_groups(sides, foes):
    """All pairs, and the pairs with GPT odds below or above the odds of the lead."""
    weaker = foes.skill[:, LEAD, 0] < sides.skill[:, LEAD, 0]
    return {"all": weaker | True, "below 1": weaker, "above 1": ~weaker}


def outcomes(world, rounds, team, gpt, sides, foes):
    """Rows for sim_outcomes: each team policy against the best routine of GPT."""
    groups = gpt_groups(sides, foes)
    foe = max(gpt, key=lambda name: gpt[name][0].mean())
    rows = []
    for name, table in team.items():
        higher, win, loss = compare(table, gpt[foe])
        for group, chosen in groups.items():
            shares = [float(part[chosen].mean()) for part in (higher, win, loss)]
            gap = interval((table[0] - gpt[foe][0])[chosen])
            rows.append(
                (world, rounds, name, foe, group, int(chosen.sum()), *shares, *gap)
            )
    return rows


OUTCOMES = (
    "world",
    "rounds",
    "policy",
    "gpt_policy",
    "gpt_odds",
    "teams",
    "higher_score",
    "team_wins",
    "gpt_wins",
    "score_gap",
    "gap_error",
)


def win_maps(pool):
    """Output 1, and the first half of output 2."""
    keys = [(f, t, s) for f in FALSE for t in (3, 4, 5, 6) for s in SHARES]
    teams = [center(s, f, t) for f, t, s in keys]
    team = pool.map(best_plan, teams, chunksize=1)
    lead = pool.map(best_plan, map(alone, teams), chunksize=8)
    foes = [(f, t, o) for f in FALSE for t in (3, 4, 5, 6) for o in ODDS]
    gpt = pool.map(best_plan, [alone(center_gpt(o, f, t)) for f, t, o in foes])
    gpt = dict(zip(foes, gpt, strict=True))
    team = dict(zip(keys, team, strict=True))
    lead = dict(zip(keys, lead, strict=True))
    store(
        "sim_win_map",
        ("phi", "rounds", "kappa_b", "gpt_odds", "team", "gpt"),
        [(*key, o, team[key], gpt[key[0], key[1], o]) for key in keys for o in ODDS],
    )
    store(
        "sim_workers",
        ("phi", "rounds", "kappa_b", "team", "lead_alone"),
        [(*key, team[key], lead[key]) for key in keys],
    )

    figure, axes = plt.subplots(
        3, 3, figsize=(8.6, 7.6), sharex=True, sharey=True, layout="constrained"
    )
    for row, f in zip(axes, FALSE, strict=True):
        for axis, t in zip(row, (3, 4, 6), strict=True):
            gap = [[team[f, t, s] - gpt[f, t, o] for s in SHARES] for o in ODDS]
            image = draw_map(axis, gap)
            axis.set_title(f"φ = {f}, {t} rounds", fontsize=10)
    finish_maps(figure, axes, image, "win-map.png")

    figure, axis = plt.subplots(figsize=(5.4, 3.8))
    for t, color in zip((3, 4, 5, 6), ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")):
        gain = [100 * (team[0.15, t, s] - lead[0.15, t, s]) for s in SHARES]
        axis.plot(SHARES, gain, color=color, lw=2)
        axis.annotate(
            f"{t} rounds",
            (SHARES[-1], gain[-1]),
            (5, -3),
            textcoords="offset points",
            fontsize=9,
        )
        print(f"workers' gain at the center, {t} rounds:", np.round(gain, 1))
    axis.set_xlim(0, 0.7)
    axis.set_xticks(SHARES[::2])
    axis.set_ylim(0)
    axis.set_xlabel(BUGS)
    axis.set_ylabel("Points that the workers add")
    save(figure, "workers.png")


def draw_map(axis, gap):
    gap = 100 * np.array(gap)
    image = axis.pcolormesh(
        SHARES, ODDS, gap, cmap=DIVERGING, vmin=-20, vmax=20, shading="gouraud"
    )
    if gap.min() < 0 < gap.max():
        axis.contour(SHARES, ODDS, gap, levels=[0], colors=INK, linewidths=1.6)
    axis.set_yscale("log")
    axis.set_yticks([0.7, 1, 2, 5], ["0.7", "1", "2", "5"])
    axis.minorticks_off()
    return image


def finish_maps(figure, axes, image, name):
    figure.supxlabel(BUGS, fontsize=10)
    figure.supylabel("Odds of GPT, compared with the lead", fontsize=10)
    bar = figure.colorbar(image, ax=axes, shrink=0.8, extend="both")
    bar.set_label("Team minus GPT, points")
    save(figure, name)


def save(figure, name):
    for axis in figure.axes:
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(figure)


def drivers(pool, teams=200):
    """H9: remove one advantage of the workers at a time, for random teams."""
    sides, foes = draw_sides(np.random.default_rng(SEED + 1), teams, rounds=(6, 6))

    def models(action):
        return action[1] if action[0] == "test" else (action[1],)

    def change(k, case):
        side, gpt_cost = pick(sides, k), foes.cost[k, 0]
        a, b, c = side.kinds
        cost, actions = side.cost.copy(), TEAM_ACTIONS
        if case == "workers never write":
            actions = [a for a in actions if a[0] != "write" or a[1] == LEAD]
        elif case == "only one worker":
            actions = [a for a in actions if a[0] == "submit" or QWEN not in models(a)]
        elif case == "workers cost as much as the lead":
            cost[1:] = cost[LEAD]
        elif case == "workers cost as much as GPT":
            cost[1:] = gpt_cost
        kinds = {
            "nobody finds B bugs": np.array([a, 0, b + c]),
            "the lead finds B bugs too": np.array([a + b, 0, c]),
        }.get(case, side.kinds)
        repair = side.repair
        if case == "F repairs like R":
            repair = repair[[0, 1, 1]]
        return side._replace(cost=cost, kinds=kinds, repair=repair), actions

    cases = (
        "nothing",
        "nobody finds B bugs",
        "the lead finds B bugs too",
        "F repairs like R",
        "only one worker",
        "workers never write",
        "workers cost as much as the lead",
        "workers cost as much as GPT",
    )
    changed = [change(k, case) for case in cases for k in range(teams)]
    team = pool.starmap(best_plan, changed, chunksize=2)
    lead = pool.map(best_plan, [alone(side) for side, _ in changed], chunksize=50)
    gain = np.subtract(team, lead).reshape(len(cases), teams)
    names = [(case, k) for case in cases for k in range(teams)]
    store(
        "sim_drivers",
        ("removed", "team_id", "team", "lead_alone"),
        [(*name, a, b) for name, a, b in zip(names, team, lead, strict=True)],
    )
    show("Gain of the workers, after we remove", dict(zip(cases, gain, strict=True)))
    fall = {c: gain[0] - g for c, g in zip(cases, gain)}
    show("Fall of this gain", fall)
    show(
        "Fall without exclusive bugs, minus the fall with another price",
        {
            c: fall["the lead finds B bugs too"] - fall[c]
            for c in ("workers cost as much as the lead", "workers cost as much as GPT")
        },
    )


def policy_table(pool, teams=400):
    """Output 3 for at most 6 rounds, with the best plans of all sides."""
    sides, foes = draw_sides(np.random.default_rng(SEED + 2), teams, rounds=(3, 6))
    each = range(teams)
    plans = {
        "best plan": [pick(sides, k) for k in each],
        "lead alone, best plan": [alone(pick(sides, k)) for k in each],
        "GPT alone, best plan": [alone(pick(foes, k)) for k in each],
    }
    scores = {
        n: np.array(pool.map(best_plan, p, chunksize=4)) for n, p in plans.items()
    }
    jobs = [(sides, p, "model", 2000, SEED + 3) for p in TEAM_POLICIES]
    jobs += [(foes, p, "model", 2000, SEED + 3) for p in ALONE_ROUTINES]
    results = pool.map(simulate, jobs, chunksize=1)
    team = dict(zip(TEAM_POLICIES, results))
    gpt = dict(zip(ALONE_ROUTINES, results[len(team) :], strict=True))
    rows = [("team", n, k, s[k], None, None) for n, s in scores.items() for k in each]
    rows += [
        (side, n, k, *table[:, k])
        for side, tables in (("team", team), ("GPT", gpt))
        for n, table in tables.items()
        for k in each
    ]
    store("sim_policy", ("side", "policy", "team_id", "score", "money", "rounds"), rows)
    store("sim_policy_rounds", ("team_id", "rounds"), enumerate(sides.rounds))
    shares = outcomes("model", "3-6", team, gpt, sides, foes)
    for name in ("best plan", "lead alone, best plan"):
        gap = scores[name] - scores["GPT alone, best plan"]
        for group, c in gpt_groups(sides, foes).items():
            row = ("model", "3-6", name, "best plan", group, int(c.sum()))
            row += ((gap[c] > 0).mean(), None, None, *interval(gap[c]))
            shares.append(row)
    store("sim_outcomes_short", OUTCOMES, shares)

    best = scores["best plan"]
    show("Score, 3 to 6 rounds", scores | {n: t[0] for n, t in team.items()})
    show("Score of GPT", {n: t[0] for n, t in gpt.items()})
    lead = scores["lead alone, best plan"]
    lost = {p: best - t[0] for p, t in team.items()}
    show("Lost to the best plan", {"lead alone, best plan": best - lead} | lost)
    mine = team["RL rule"][0]
    show("RL rule minus routine", {p: mine - team[p][0] for p in POLICIES})
    gap = best - scores["GPT alone, best plan"]
    show(
        "Team minus GPT, best plans",
        {"all": gap} | {f"{t} rounds": gap[sides.rounds == t] for t in (3, 4, 5, 6)},
    )


def world_runs(world, pool, teams=1000):
    """The rule, the routines and GPT in one world, for 3 to 20 rounds."""
    sides, foes = draw_sides(np.random.default_rng(SEED + 4), teams)
    names = [("team", p) for p in TEAM_POLICIES] + [("GPT", p) for p in ALONE_ROUTINES]
    jobs = [
        (batch._replace(rounds=np.full(teams, t)), p, world, 400, SEED + 5 + t)
        for t in LENGTHS
        for side, p in names
        for batch in [sides if side == "team" else foes]
    ]
    results = iter(pool.map(simulate, jobs, chunksize=1))
    rows, shares, gains = [], [], []
    for t in LENGTHS:
        played = {name: next(results) for name in names}
        team = {p: played["team", p] for p in TEAM_POLICIES}
        gpt = {p: played["GPT", p] for p in ALONE_ROUTINES}
        for (side, p), table in played.items():
            means = [float(v) for v in table.mean(axis=1)]
            row = (world, t, side, p, 100 * means[0], *means[1:])
            if side == "team":
                row += interval(team["RL rule"][0] - table[0])
                row += interval(table[0] - team["write and submit"][0])
            rows.append(row + (None,) * (11 - len(row)))
        shares += outcomes(world, t, team, gpt, sides, foes)

        def top(policies):
            return max(policies, key=lambda p: team[p][0].mean())

        helped, lone = top(("RL rule", *WORKER_ROUTINES)), top(ALONE_ROUTINES)
        gains.append(
            (world, t, helped, lone, *interval(team[helped][0] - team[lone][0]))
        )
    columns = ("world", "rounds", "side", "policy", "score", "money", "rounds_used")
    columns += ("rule_minus", "rule_error", "above_submit", "above_error")
    store("sim_worlds", columns, rows, world)
    store("sim_outcomes", OUTCOMES, shares, world)
    columns = ("world", "rounds", "policy", "alone_policy", "gain", "error")
    store("sim_worker_gain", columns, gains, world)


def figures(pool):
    """The figures of the policies, from the tables."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=(4, 5))
    short, lines = {}, {}
    with closing(sqlite3.connect(DATABASE)) as db:
        query = """SELECT policy, score FROM sim_policy WHERE side = 'team'
            ORDER BY team_id"""
        for name, value in db.execute(query):
            short.setdefault(name, []).append(value)
        query = """SELECT world, policy, rounds, above_submit, above_error, rule_minus,
            rule_error FROM sim_worlds WHERE side = 'team' ORDER BY rounds"""
        for world, name, *values in db.execute(query):
            lines.setdefault((world, name), []).append(values)
    lost = {p: np.subtract(short["best plan"], short[p]) for p in TEAM_POLICIES}
    names = TEAM_POLICIES[::-1]
    means, errors = zip(*(interval(lost[p]) for p in names), strict=True)
    colors = [BLUE if p == "RL rule" else GRAY for p in names]
    left.barh(names, means, xerr=errors, color=colors, height=0.6)
    for y, (mean, error) in enumerate(zip(means, errors, strict=True)):
        left.annotate(
            f"{mean:.1f}",
            (mean + error, y),
            (4, -3),
            textcoords="offset points",
            fontsize=9,
        )
    left.set_xlabel("Points lost to the best plan, 3 to 6 rounds")
    styles = {
        "RL rule": (BLUE, "o"),
        "workers test to the end, F": (ORANGE, "s"),
        "workers test 3 times, F": (AQUA, "v"),
        "workers test, F": (YELLOW, "^"),
        "own test": (GRAY, "D"),
    }
    for name, (color, marker) in styles.items():
        rounds, mean, error, *_ = np.array(lines["model", name]).T
        right.fill_between(rounds, mean - error, mean + error, color=color, alpha=0.15)
        right.plot(rounds, mean, color=color, lw=2, marker=marker, ms=5)
        right.annotate(
            name, (20, mean[-1]), (8, -3), textcoords="offset points", fontsize=9
        )
    right.set_xlim(2, 27)
    right.set_xticks([3, 6, 10, 15, 20])
    right.set_ylim(0)
    right.set_xlabel("Rounds of the run")
    right.set_ylabel("Points above “write and submit”")
    figure.tight_layout()
    save(figure, "policies.png")

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    chance = (0, 0.25, 0.5, 0.75, 1)
    worlds = ("model", *(f"repeat-{c}" for c in chance[1:]))
    for axis, t in zip(axes, (6, 20), strict=True):
        for name, (color, marker) in list(styles.items())[1:4]:
            rows = [r for w in worlds for r in lines[w, name] if r[0] == t]
            *_, mean, error = np.array(rows).T
            axis.errorbar(
                chance, mean, error, color=color, lw=2, marker=marker, ms=5, label=name
            )
        axis.axhline(0, color=INK, lw=0.8)
        axis.set_xticks(chance)
        axis.set_title(f"{t} rounds", fontsize=10)
        axis.set_xlabel("Chance ρ that a tester repeats its verdict")
    axes[0].set_ylabel("RL rule minus routine, points")
    axes[0].legend(frameon=False, fontsize=9)
    figure.tight_layout()
    save(figure, "repeated-tests.png")


def wrong_maps(pool):
    """Output 4: the map of 6 rounds with policies that the sides can really play.

    The best plan is only right in the model. So each side plays its best policy of a
    small list: the rule or a routine for the team, and a routine for GPT.
    """
    runs = 100_000
    team_batch = Side(*map(np.stack, zip(*(center(s) for s in SHARES), strict=True)))
    gpt_batch = Side(*map(np.stack, zip(*(center_gpt(o) for o in ODDS), strict=True)))
    jobs = [
        (team_batch, p, w, runs, SEED + 30) for w in MAP_WORLDS for p in TEAM_POLICIES
    ]
    jobs += [
        (gpt_batch, p, w, runs, SEED + 30) for w in MAP_WORLDS for p in ALONE_ROUTINES
    ]
    results = iter(pool.map(simulate, jobs, chunksize=1))
    team = {
        w: np.max([next(results)[0] for _ in TEAM_POLICIES], axis=0) for w in MAP_WORLDS
    }
    gpt = {
        w: np.max([next(results)[0] for _ in ALONE_ROUTINES], axis=0)
        for w in MAP_WORLDS
    }
    store(
        "sim_wrong_map",
        ("world", "kappa_b", "gpt_odds", "team", "gpt"),
        [
            (w, s, o, team[w][i], gpt[w][j])
            for w in MAP_WORLDS
            for i, s in enumerate(SHARES)
            for j, o in enumerate(ODDS)
        ],
    )
    figure, axes = plt.subplots(
        1, 3, figsize=(10, 3.3), sharex=True, sharey=True, layout="constrained"
    )
    titles = (
        "The model",
        "A tester repeats its verdict",
        "A repair can keep the program",
    )
    for axis, w, title in zip(axes, MAP_WORLDS, titles, strict=True):
        gap = team[w] - gpt[w][:, None]
        image = draw_map(axis, gap)
        axis.set_title(title, fontsize=10)
        print(f"{w}: the team has a higher score on {(gap > 0).mean():.2f} of the map")
    finish_maps(figure, axes, image, "wrong-model.png")


PARTS = {
    "maps": win_maps,
    "drivers": drivers,
    "policy": policy_table,
    **{world: partial(world_runs, world) for world in WORLDS},
    "figures": figures,
    "wrong": wrong_maps,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("train", *PARTS)
    parser.add_argument("parts", nargs="*", choices=names, default=names)
    chosen = parser.parse_args().parts
    FIGURES.mkdir(parents=True, exist_ok=True)
    if "train" in chosen:
        train_rule()
    os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with get_context("spawn").Pool(WORKERS) as pool:
        for name, part in PARTS.items():
            if name in chosen:
                part(pool)


if __name__ == "__main__":
    main()
