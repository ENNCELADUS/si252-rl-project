"""Roadmap item 5: when does the cheap side win?

Writes the tables break_even, held_out, overlap_map, skill_map, rule_check and
stage_map of results/results.sqlite, and three figures docs/figures/win-map-*.png.
Usage: uv run python scripts/win_maps.py
"""

from functools import lru_cache
from itertools import combinations, product
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from fit_public_data import ATTEMPTS, FIGURE, load, write
from scipy.optimize import brentq
from scipy.special import betaln, digamma, ndtr, ndtri
from scipy.stats import qmc

from cheap_teams.fit import (
    Skill,
    able_fail_parts,
    fail_share,
    fit_skill,
    gaussian_fail_team,
    measured_overlap,
)
from cheap_teams.maps import attempts_needed, least_fail, split_grid
from cheap_teams.one_stage import Model, fail_alone, fail_parts, fail_team, quantile
from cheap_teams.policies import ExactPlanner
from cheap_teams.stages import Outcome, Problem, SampledLevel, evaluate

EXPENSIVE = "Llama-3-70B-Instruct"
CHEAP = ("Llama-3-8B-Instruct", "Gemma-7B", "Llama-3-8B")
BUDGETS = (1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300)  # in expensive attempts
RESAMPLES = 500  # of the problems, for the 95% intervals
HALVES = 40  # random halves of the problems, for the held-out check
REALISTIC = (0.7, 0.95)  # measured overlap, docs/results.md
STAGES = 5
FIXED_RATIO = {"MATH": 5, "CodeContests": 40}  # for the held-out check


def cheap_models(models):
    return [name for name in CHEAP if name in models]


def recorded_fail(passes, splits):
    """Failure chance of each split (row) on each recorded problem (column)."""
    result = np.ones((len(splits), len(passes[0])))
    for k, n in zip(passes, splits.T, strict=True):
        values, index = np.unique(n, return_inverse=True)
        result *= np.array([fail_share(k, ATTEMPTS, v) for v in values])[index]
    return result


def data_job(job):
    """Break-even on the recorded attempts, with intervals and a held-out check."""
    task, models = job
    rng = np.random.default_rng(0)
    names = cheap_models(models)
    sides = {name: [models[name]] for name in names}
    if len(names) > 1:
        sides["team"] = [models[name] for name in names]
    target = np.array([fail_share(models[EXPENSIVE], ATTEMPTS, x) for x in BUDGETS])
    problems = target.shape[1]
    weights = rng.multinomial(problems, np.full(problems, 1 / problems), RESAMPLES)
    weights = np.vstack([np.ones(problems), weights]).T / problems
    curves, tables = {}, {}
    for side, passes in sides.items():
        budgets, splits, starts = split_grid(len(passes), ATTEMPTS)
        tables[side] = recorded_fail(passes, splits), starts
        curves[side] = least_fail(tables[side][0] @ weights, starts)
    curves["best single"] = np.min([curves[n] for n in names], axis=0)
    rows = []
    for i, x in enumerate(BUDGETS):
        needed = {
            side: np.array(
                [
                    attempts_needed(budgets, curve[:, j], goal) / x
                    for j, goal in enumerate(target[i] @ weights)
                ]
            )
            for side, curve in curves.items()
        }
        if "team" in needed:
            # Resamples in which neither side breaks even have no ratio.
            with np.errstate(invalid="ignore"):
                needed["team / best single"] = needed["team"] / needed["best single"]
        for side, values in needed.items():
            known = values[1:][~np.isnan(values[1:])]
            low, high = np.percentile(known, [2.5, 97.5], method="nearest")
            rows.append((task, "recorded", side, x, values[0], low, high))
    if "team" not in sides:
        return rows, []
    halves = [rng.permutation(problems) for _ in range(HALVES)]
    return rows, held_out_rows(task, tables, names, budgets, target, halves)


def held_out_rows(task, tables, names, budgets, target, halves):
    """Fix every choice on one half of the problems, then score it on the other half."""
    ratio, rows = FIXED_RATIO[task], []
    for i, x in enumerate(BUDGETS):
        if ratio * x > ATTEMPTS:
            continue
        at = np.searchsorted(budgets, ratio * x, side="right") - 1
        fails = {}
        for side, (table, starts) in tables.items():
            end = starts[at + 1] if at + 1 < len(starts) else len(table)
            fails[side] = table[starts[at] : end]
        single = np.concatenate([fails[name] for name in names])
        gains = []
        for order in [*halves, *(h[::-1] for h in halves)]:
            train, test = order[: len(order) // 2], order[len(order) // 2 :]
            team, one = (
                table[table[:, train].mean(axis=1).argmin(), test].mean()
                for table in (fails["team"], single)
            )
            gains.append((one - team, target[i, test].mean() - team))
        for name, gain in zip(("best single", "expensive"), np.transpose(gains)):
            rows.append((task, ratio, x, name, gain.mean(), (gain > 0).mean()))
    return rows


def sampled_ranks(size=13):
    """Even random numbers: one rank per cheap model, and one to select the overlap."""
    return qmc.Sobol(len(CHEAP) + 1, seed=0).random_base2(size)


def shared_ranks(rho, models):
    """Ranks under our overlap law."""
    u = sampled_ranks()
    return np.where(u[:, -1:] < rho, u[:, :1], u[:, :models])


def fitted(models):
    """Beta skills on all attempts, and the mean measured overlap of the pairs."""
    names = cheap_models(models)
    skills = {
        name: fit_skill("beta", models[name], ATTEMPTS).params
        for name in (*names, EXPENSIVE)
    }
    overlaps = [
        measured_overlap([models[a], models[b]], ATTEMPTS, 100)
        for a, b in combinations(names, 2)
    ]
    return names, skills, np.mean(overlaps) if overlaps else 0.0


def matched_correlation(a, b, rho, n=100):
    """Correlation of a Gaussian copula with the joint failures of our law at `n`."""
    skills = [Skill("beta", s) for s in (a, b)]
    goal = fail_team([Model(*s.values()) for s in (a, b)], [n, n], rho)
    return brentq(lambda r: gaussian_fail_team(skills, n, r) - goal, 0, 0.995)


def copula_chances(models, names, skills, rho=None):
    """Beta skills with a Gaussian copula, matched to `rho` or to each pair."""
    matrix = np.eye(len(names))
    for i, j in combinations(range(len(names)), 2):
        a, b = names[i], names[j]
        value = rho or measured_overlap([models[a], models[b]], ATTEMPTS, 100)
        matrix[i, j] = matrix[j, i] = matched_correlation(skills[a], skills[b], value)
    ranks = ndtr(ndtri(sampled_ranks()[:, : len(names)]) @ np.linalg.cholesky(matrix).T)
    return beta_chances(skills, names, ranks)


def beta_chances(skills, names, ranks):
    columns = zip(names, ranks.T, strict=True)
    return np.column_stack([quantile(*skills[n].values(), u) for n, u in columns])


def able_overlap(models, able, names, n=100):
    """Mean overlap that brings this law nearest to the recorded joint failures."""
    found = []
    for a, b in combinations(names, 2):
        joint = np.prod([fail_share(models[m], ATTEMPTS, n) for m in (a, b)], axis=0)
        apart, together = able_fail_parts([able[a], able[b]], [[n, n]])
        found.append(np.clip((joint.mean() - apart) / (together - apart), 0, 1))
    return np.mean(found) if found else 0.0


def law_job(job):
    """Break-even that a law predicts for the same models."""
    task, models, law = job
    names, skills, rho = fitted(models)
    budgets, splits, starts = split_grid(len(names), ATTEMPTS)
    beta = [Model(*skills[name].values()) for name in names]
    x = np.array(BUDGETS)
    if law == "beta":
        target = fail_alone(Model(*skills[EXPENSIVE].values()), x)
        independent, shared = fail_parts(beta, splits)
        fails = rho * shared + (1 - rho) * independent
    elif law.startswith("gaussian copula"):
        target = fail_alone(Model(*skills[EXPENSIVE].values()), x)
        same = None if law.endswith("each pair") else rho
        chances = copula_chances(models, names, skills, same)
        fails = SampledLevel(chances).fail(splits)
    else:
        able = {
            n: fit_skill(law, models[n], ATTEMPTS).params for n in (*names, EXPENSIVE)
        }
        p, share = able[EXPENSIVE]["p"], able[EXPENSIVE]["able"]
        target = 1 - share + share * (1 - p) ** x
        rho = able_overlap(models, able, names)
        independent, shared = able_fail_parts([able[n] for n in names], splits)
        fails = rho * shared + (1 - rho) * independent
    curve = least_fail(fails, starts)
    return [
        (task, law, "team" if len(names) > 1 else names[0], b, needed / b, None, None)
        for b, goal in zip(BUDGETS, target, strict=True)
        for needed in [attempts_needed(budgets, curve, goal)]
    ]


def overlap_job(job):
    """Break-even against the overlap, with the fitted Beta skills."""
    task, models = job
    names, skills, _ = fitted(models)
    beta = [Model(*skills[name].values()) for name in names]
    budgets, splits, starts = split_grid(len(names), ATTEMPTS)
    independent, shared = fail_parts(beta, splits)
    rows = []
    for x in (1, 10, 100):
        goal = fail_alone(Model(*skills[EXPENSIVE].values()), x)
        single = min(
            attempts_needed(budgets, fail_alone(model, budgets), goal) for model in beta
        )
        for rho in np.linspace(0, 1, 41):
            curve = least_fail(rho * shared + (1 - rho) * independent, starts)
            team = attempts_needed(budgets, curve, goal)
            rows.append((task, x, rho, team / x, single / x))
    return rows


def log_fail(alpha, beta, n):
    return betaln(alpha, beta + n) - betaln(alpha, beta)


def skill_rows(expensive, ratio):
    """Mean pass chance that a cheap model needs to tie, for each of its `alpha`."""
    rows = []
    for x in (1, 10, 100, 1000, 100_000):
        goal = log_fail(*expensive, x)
        for alpha in np.geomspace(0.1, 1.6, 60):

            def lead(mean, alpha=alpha, goal=goal, x=x):
                return goal - log_fail(alpha, alpha * (1 / mean - 1), ratio * x)

            ends = 1e-6, 1 - 1e-6
            mean = brentq(lead, *ends) if lead(ends[0]) < 0 < lead(ends[1]) else None
            rows.append((*expensive, ratio, x, alpha, mean))
    return rows


def rule_rows(law, pairs=100_000):
    """How often a simple rule names the winner, for random pairs of models.

    Budgets are continuous. `law` says how to draw the parameters from their ranges.
    """
    rng = np.random.default_rng(0)

    def between(low, high, size):
        if law == "uniform":
            return rng.uniform(low, high, size)
        return np.exp(rng.uniform(np.log(low), np.log(high), size))

    alpha = between(0.03, 1.6, (2, pairs))
    beta = between(0.15, 5, (2, pairs))
    ratio = between(2, 50, pairs)
    mean = alpha / (alpha + beta)
    rate = digamma(alpha + beta) - digamma(beta)
    # Only pairs in which the expensive model has the higher mean pass chance. The rule
    # "higher mean" always names the expensive model there.
    keep = mean[0] < mean[1]
    rules = {
        "higher alpha": alpha[0] > alpha[1],
        "higher mean": mean[0] > mean[1],
        "higher rate per unit of money": ratio * rate[0] > rate[1],
    }
    rows = []
    for x in (1, 10, 100, 1000, 10_000, 100_000):
        wins = log_fail(alpha[0], beta[0], ratio * x) < log_fail(alpha[1], beta[1], x)
        rows += [
            (law, rule, x, (named == wins)[keep].mean(), wins[keep].mean())
            for rule, named in rules.items()
        ]
    return rows


def stage_job(job):
    """Break-even for tasks with several stages, when every side plans exactly.

    `pack` cheap attempts count as one unit of money. The team has the two best cheap
    models. The result has two price ratios, infinite if they need more than `units`:
    - same limits: the cheap side gets the same rounds, and passes as many stages;
    - used: it also uses no more expected money and rounds than the expensive model.
    `check` repeats the team with less strict limits of the planner.
    """
    task, models, law, pack, units, check = job
    names, skills, _ = fitted(models)
    names = names[:2]
    if law == "beta":
        rho = measured_overlap([models[n] for n in names], ATTEMPTS, 100)
        cheap = beta_chances(skills, names, shared_ranks(rho, len(names)))
        expensive = quantile(*skills[EXPENSIVE].values(), sampled_ranks()[:, :1])
    else:
        cheap = np.column_stack([models[n] for n in names]) / ATTEMPTS
        expensive = models[EXPENSIVE][:, None] / ATTEMPTS
    cheap = 1 - (1 - cheap) ** pack
    limits, last = {"cap": 60, "sizes": (0, 1, 2, 4, 8, 16, 32)}, 20
    if check:
        limits = {"sizes": (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)}
        last = 10 if check == "smaller packs" else 20
    sides = {"team": (cheap, units, limits)}  # only the team has these limits
    if not check:
        sides |= {n: (cheap[:, [i]], units, {}) for i, n in enumerate(names)}
    parts = [np.arange(len(cheap))]
    if law == "hard tasks":
        # Every stage of a task is from the easier or from the harder half of the
        # problems. The policies plan with all problems, so their model is wrong.
        parts = np.array_split(
            np.argsort(sum(models[n] for n in (*names, EXPENSIVE))), 2
        )

    def scorer(chances, budget, limits):
        level = SampledLevel(chances)
        problem = Problem((level, level), STAGES, budget, last, **limits)
        planner = ExactPlanner(problem)
        levels = [SampledLevel(chances[rows]) for rows in parts]

        @lru_cache(maxsize=None)
        def score(money, rounds):
            tasks = [Problem((v, v), STAGES, money, rounds, **limits) for v in levels]
            return Outcome(*np.mean([evaluate(p, planner) for p in tasks], axis=0))

        if law == "hard tasks":
            return score, lambda money, rounds: score(money, rounds).passed
        return score, planner.value

    goals, _ = scorer(expensive, 20, {})
    rows = []
    for side, (chances, budget, limit) in sides.items():
        score, passed = scorer(chances, budget, limit)

        @lru_cache(maxsize=None)
        def least(goal, rounds, passed=passed):
            """Smallest budget that passes the goal, or None."""
            low, high = 0, units + 1
            while high - low > 1:
                middle = (low + high) // 2
                if passed(middle, rounds) >= goal - 1e-6:
                    high = middle
                else:
                    low = middle
            return high if high <= units else None

        for t, x in product((5, 10, 20), (5, 10, 20)):
            if t > last or (law == "hard tasks" and t != 10):
                continue
            if check == "smaller packs" and x > 10:
                continue  # needs more than `units`
            goal = goals(x, t)
            money = least(goal.passed, t)
            used = []
            # Fewer rounds than the limit can make the cheap side fast enough.
            for rounds in range(1, t + 1):
                if least(goal.passed, rounds) is not None:
                    result = score(least(goal.passed, rounds), rounds)
                    if result.rounds <= goal.rounds + 1e-6:
                        budget_ratio = least(goal.passed, rounds) * pack / x
                        spent = result.money * pack / goal.money
                        used.append(max(budget_ratio, spent))
            limit_ratio = np.inf if money is None else money * pack / x
            used_ratio = min(used, default=np.inf)
            name = f"{law}, {check}" if check else law
            rows.append((task, name, side, t, x, *goal, limit_ratio, used_ratio))
    return rows


INK, MUTED = "#191919", "#666666"
COLORS = ("#257de0", "#f47230", "#00b894")


def ratio_axis(axis):
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_yticks(
        [1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"]
    )
    axis.set_ylim(0.6, 120)


def finish(figure, axes, name, right=0.99):
    for axis in np.ravel(axes):
        axis.minorticks_off()
        axis.grid(color="#e6e6e6", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(colors=MUTED, length=0)
    figure.tight_layout(rect=(0, 0, right, 1))
    figure.savefig(FIGURE.with_name(name), dpi=160, facecolor="white")


def finite(values):
    return [v if v is not None and np.isfinite(v) else np.nan for v in values]


def plot_data(rows):
    tasks = ("MATH", "CodeContests", "MiniF2F-MATH")
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True)
    for axis, task in zip(axes, tasks, strict=True):
        found = {(r[1], r[2], r[3]): r[4:] for r in rows if r[0] == task}
        sides = {s for law, s, _ in found if law == "recorded"}
        team = "team" if "team" in sides else "best single"
        main = [found["recorded", team, x] for x in BUDGETS]
        line = finite(r[0] for r in main)
        high = [min(r[2], 1e3) for r in main]
        label = "Team" if team == "team" else "One cheap model"
        color = COLORS[0] if team == "team" else COLORS[1]
        axis.fill_between(
            BUDGETS, [r[1] for r in main], high, color=color, alpha=0.15, lw=0
        )
        axis.plot(BUDGETS, line, color=color, lw=2, label=label)
        if team == "team":
            single = finite(found["recorded", "best single", x][0] for x in BUDGETS)
            axis.plot(
                BUDGETS, single, "--", color=COLORS[1], lw=2, label="One cheap model"
            )
        name = "team" if team == "team" else CHEAP[0]
        model = finite(found["beta", name, x][0] for x in BUDGETS)
        axis.plot(BUDGETS, model, ":", color=INK, lw=1.6, label="Our model")
        ratio_axis(axis)
        axis.set_xticks([1, 10, 100], ["1", "10", "100"])
        axis.set_title(task, fontsize=9)
        axis.set_xlabel("Budget in expensive attempts")
    axes[0].text(1.1, 60, "The cheap side wins", color=MUTED)
    axes[0].text(1.1, 0.8, "The expensive model wins", color=MUTED)
    axes[0].set_ylabel("Price ratio")
    axes[0].legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.8))
    finish(figure, axes, "win-map-data.png")


def plot_overlap(rows):
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.9), sharey=True)
    for axis, task in zip(axes, ("MATH", "CodeContests"), strict=True):
        axis.axvspan(*REALISTIC, color="#f0f0f0", lw=0)
        for x, color in zip((1, 10, 100), COLORS, strict=True):
            part = [r for r in rows if r[0] == task and r[1] == x]
            rho = [r[2] for r in part]
            unit = "attempt" if x == 1 else "attempts"
            axis.plot(
                rho, finite(r[3] for r in part), color=color, lw=2, label=f"{x} {unit}"
            )
            axis.plot(rho, finite(r[4] for r in part), "--", color=color, lw=1.2)
        ratio_axis(axis)
        axis.set_xscale("linear")
        axis.set_title(task, fontsize=9)
        axis.set_xlabel("Overlap ρ")
    axes[0].text(0.825, 90, "measured", color=MUTED, ha="center")
    axes[0].set_ylabel("Lowest price ratio for a win")
    axes[1].legend(frameon=False, title="Expensive budget", loc="lower right")
    finish(figure, axes, "win-map-overlap.png")


def plot_skill(rows, points):
    figure, axis = plt.subplots(figsize=(6.4, 4.4))
    colors = ("#b7d3f5", "#7fb0ee", "#257de0", "#1a5aa6", "#0f3562")
    for x, color in zip((1, 10, 100, 1000, 100_000), colors, strict=True):
        part = [r for r in rows if r[3] == x]
        axis.plot(
            [r[4] for r in part],
            finite(r[5] for r in part),
            color=color,
            lw=2,
            label=f"{x:,}",
        )
    alpha, beta, ratio = rows[0][:3]
    axis.axvline(alpha, color=MUTED, lw=1, ls=":")
    axis.plot(alpha, alpha / (alpha + beta), "s", color=INK, ms=7)
    axis.annotate(
        "Llama-3-70B-Instruct (expensive)",
        (alpha, alpha / (alpha + beta)),
        (8, 4),
        textcoords="offset points",
        fontsize=8,
    )
    for name, (a, b) in points.items():
        axis.plot(a, a / (a + b), "o", color=INK, ms=6)
        side = (-8, -3, "right")
        axis.annotate(
            name,
            (a, a / (a + b)),
            side[:2],
            ha=side[2],
            textcoords="offset points",
            fontsize=8,
        )
    axis.set_xscale("log")
    axis.set_xticks([0.1, 0.2, 0.4, 0.8, 1.6], ["0.1", "0.2", "0.4", "0.8", "1.6"])
    axis.set_ylim(0, 0.6)
    axis.set_xlabel("α of the cheap model (low: often stuck)")
    axis.set_ylabel("Mean pass chance of the cheap model")
    axis.legend(
        frameon=False,
        title="Expensive\nattempts",
        loc="center left",
        bbox_to_anchor=(1, 0.5),
    )
    axis.set_title(
        f"Above a line, the cheap model wins (price ratio {ratio})", fontsize=9
    )
    finish(figure, axis, "win-map-skill.png")


def main():
    data = load()
    laws = [
        (task, models, law)
        for task, models in data.items()
        for law in (
            "beta",
            "gaussian copula",
            "gaussian copula, each pair",
            "able or never",
        )
        if task != "GSM8K"
    ]
    two = [(task, data[task]) for task in ("MATH", "CodeContests")]
    stages = [
        (task, models, law, *size, None)
        for (task, models), size in zip(two, ((1, 200), (10, 150)), strict=True)
        for law in ("recorded", "beta", "hard tasks")
    ]
    stages = [
        (*two[0], "recorded", 1, 80, "higher limits"),
        (*two[1], "recorded", 10, 75, "higher limits"),
        (*two[1], "recorded", 5, 80, "smaller packs"),
        *stages,
    ]
    with Pool(6) as pool:
        stage = pool.map_async(stage_job, stages, chunksize=1)
        recorded = pool.map_async(data_job, data.items(), chunksize=1)
        predicted = pool.map_async(law_job, laws, chunksize=1)
        overlap = pool.map_async(overlap_job, two, chunksize=1)
        break_even = [row for rows, _ in recorded.get() for row in rows]
        break_even += [row for rows in predicted.get() for row in rows]
        held = [row for _, rows in recorded.get() for row in rows]
        overlap = [row for rows in overlap.get() for row in rows]
        stage = [row for rows in stage.get() for row in rows]
    names, skills, _ = fitted(data["MATH"])
    skill = skill_rows(tuple(skills[EXPENSIVE].values()), ratio=5)
    write(
        {
            "break_even": (
                "task, law, side, budget, price_ratio, low, high",
                break_even,
            ),
            "held_out": (
                "task, price_ratio, budget, against, gain, share_better",
                held,
            ),
            "overlap_map": ("task, budget, rho, team, best_single", overlap),
            "skill_map": (
                "expensive_alpha, expensive_beta, price_ratio, budget, alpha, mean",
                skill,
            ),
            "rule_check": (
                "pairs, rule, budget, correct, cheap_wins",
                rule_rows("log-uniform") + rule_rows("uniform"),
            ),
            "stage_map": (
                "task, law, side, rounds, budget, expensive_passed, "
                "expensive_finished, expensive_money, expensive_rounds, "
                "price_ratio, price_ratio_used",
                stage,
            ),
        }
    )
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED})
    plot_data(break_even)
    plot_overlap(overlap)
    plot_skill(skill, {n: tuple(skills[n].values()) for n in names})


if __name__ == "__main__":
    main()
