"""Roadmap item 2: fit skills and overlap on data/monkey_business.csv.

Writes the tables skill_fit, skill_score, overlap_fit and overlap_check of
results/results.sqlite, and the figure docs/figures/public-data-fit.png.
Usage: uv run python scripts/fit_public_data.py
"""

import csv
import sqlite3
import sys
from collections import defaultdict
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
from scipy.special import betaincinv

from cheap_teams.fit import (
    LAWS,
    fail_share,
    fit_gaussian_overlap,
    fit_overlap,
    fit_skill,
    gaussian_fail_team,
    measured_overlap,
)
from cheap_teams.one_stage import Model, fail_team

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "monkey_business.csv"
RESULTS = ROOT / "results" / "results.sqlite"
FIGURE = ROOT / "docs" / "figures" / "public-data-fit.png"
ATTEMPTS = 10_000  # recorded for each problem
PILOT = 10  # attempts used for a fit, as in the real test of the roadmap
HELD_OUT = 100  # next attempts of the same problems
FAR = 1000  # budget at which pass and joint failure chances are predicted
DRAWS = 20  # random choices of the pilot attempts
FEW = 20  # problems in one half of the real test
CHECKS = 200  # simulated datasets for the accuracy of the measured overlap


def load(path=DATA):
    """Passes for each task and model, with problems in the same order."""
    counts = defaultdict(lambda: defaultdict(dict))
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            if int(row["attempts"]) != ATTEMPTS:
                raise ValueError(f"expected {ATTEMPTS} attempts: {row}")
            problem = counts[row["task"]][row["model"]]
            if int(row["problem"]) in problem:
                raise ValueError(f"problem appears twice: {row}")
            problem[int(row["problem"])] = int(row["passes"])
    data = {}
    for task, models in counts.items():
        problems = sorted(next(iter(models.values())))
        if any(sorted(m) != problems for m in models.values()):
            raise ValueError(f"models have different problems in {task}")
        data[task] = {
            name: np.array([m[i] for i in problems]) for name, m in models.items()
        }
    return data


def draw(rng, passes, size):
    """Passes in `size` random recorded attempts of each problem."""
    return rng.hypergeometric(passes, ATTEMPTS - passes, size)


def skill_job(job):
    """Fits of one model, and the scores of each law on held-out attempts."""
    task, model, passes = job
    rng = np.random.default_rng(0)
    everything = np.arange(len(passes))
    fits, scores = [], []
    for law in LAWS:
        p = fit_skill(law, passes, ATTEMPTS).params
        row = [p.get(x) for x in ("alpha", "beta", "p", "able")]
        fits.append((task, model, law, ATTEMPTS, len(passes), 0, *row))
    for size, problems in ((PILOT, len(passes)), (100, len(passes)), (PILOT, FEW)):
        for i in range(DRAWS):
            seen = draw(rng, passes, size)
            later = rng.hypergeometric(
                passes - seen, ATTEMPTS - size - passes + seen, HELD_OUT
            )
            train = rng.permutation(everything)[:problems]
            # With few problems, test on the other problems.
            same = problems == len(passes)
            test = everything if same else np.setdiff1d(everything, train)
            if seen[train].sum() in (0, size * problems):
                continue  # no law can be fitted, so the draw is missing for all laws
            truth = 1 - fail_share(passes[test], ATTEMPTS, FAR).mean()
            for law in LAWS:
                fit = fit_skill(law, seen[train], size)
                p = fit.params
                row = [p.get(x) for x in ("alpha", "beta", "p", "able")]
                fits.append((task, model, law, size, problems, i, *row))
                if same:
                    score = fit.log_chance(seen + later, size + HELD_OUT)
                    score = score - fit.log_chance(seen, size)
                else:
                    score = fit.log_chance(later[test], HELD_OUT)
                predicted = float(fit.pass_chance(FAR))
                score = score.mean() / HELD_OUT
                scores.append(
                    (task, model, law, size, problems, i, score, predicted, truth)
                )
    return fits, scores


def overlap_job(job):
    """Measured and fitted overlap of two models, and the joint failure they predict."""
    task, names, pair = job
    rng = np.random.default_rng(0)
    rows = []

    def add(kind, size, value):
        rows.append((task, *names, kind, size, value))

    for n in (1, 10, 100, 1000):
        add("measured rho", n, measured_overlap(pair, ATTEMPTS, n))
    for size, target in ((PILOT, HELD_OUT), (HELD_OUT, FAR)):
        shares = [fail_share(k, ATTEMPTS, target) for k in pair]
        truth = (shares[0] * shares[1]).mean()
        add("joint failure", target, truth)
        found = defaultdict(list)
        for _ in range(DRAWS):
            seen = [draw(rng, k, size) for k in pair]
            if min(k.sum() for k in seen) == 0:
                continue
            skills = [fit_skill("beta", k, size) for k in seen]
            rho, rho_score = fit_overlap(skills, seen, size)
            r, r_score = fit_gaussian_overlap(skills, seen, size)
            team = [Model(s.params["alpha"], s.params["beta"]) for s in skills]
            both = [target, target]
            found["fitted rho", size].append(rho)
            found["fitted gaussian r", size].append(r)
            found["log likelihood gain of gaussian", size].append(r_score - rho_score)
            found["share of draws for gaussian", size].append(r_score > rho_score)
            for kind, value in (
                ("rho", fail_team(team, both, rho)),
                ("gaussian", gaussian_fail_team(skills, target, r)),
                ("no overlap", fail_team(team, both, 0)),
                ("full overlap", fail_team(team, both, 1)),
            ):
                found[f"error with {kind}", target].append(abs(value - truth))
        for (kind, n), values in found.items():
            mean = kind.startswith(("error", "share"))
            add(kind, n, np.mean(values) if mean else np.median(values))
    return rows


def check_job(job):
    """Spread of the measured overlap on simulated data with a known `rho`."""
    rho, task, problems, skills = job
    rng = np.random.default_rng(0)
    found = defaultdict(list)
    for _ in range(CHECKS):
        u, own = rng.random((2, problems))
        ranks = u, np.where(rng.random(problems) < rho, u, own)
        chances = [betaincinv(*s, x) for s, x in zip(skills, ranks, strict=True)]
        passes = [rng.binomial(ATTEMPTS, p) for p in chances]
        for n in (1, 10, 100, 1000):
            found[n].append(measured_overlap(passes, ATTEMPTS, n))
    return [
        (rho, task, problems, n, np.mean(x), *np.percentile(x, [2.5, 97.5]))
        for n, x in found.items()
    ]


def write(tables):
    """Replace tables of the results file. Each value is the columns and the rows."""
    RESULTS.parent.mkdir(exist_ok=True)
    with sqlite3.connect(RESULTS) as db:
        for name, (columns, rows) in tables.items():
            db.execute(f"DROP TABLE IF EXISTS {name}")
            db.execute(f"CREATE TABLE {name}({columns})")
            marks = ", ".join("?" * len(rows[0]))
            rows = [[x.item() if hasattr(x, "item") else x for x in r] for r in rows]
            db.executemany(f"INSERT INTO {name} VALUES({marks})", rows)


def plot(data):
    """Fits on PILOT attempts (lines) against all recorded attempts (points)."""
    panels = [
        ("MATH", "Llama-3-70B-Instruct", "Gemma-7B"),
        ("CodeContests", "Llama-3-70B-Instruct", "Gemma-7B"),
        ("MiniF2F-MATH", "Llama-3-70B-Instruct", "Llama-3-8B-Instruct"),
    ]
    colors = ["#257de0", "#f47230", "#00b894"]
    styles = ["-", "--", ":"]
    ink, muted = "#191919", "#666666"
    marks = np.array([1, 3, 10, 30, 100, 300, 1000])
    grid = np.unique(np.geomspace(1, 1000, 40).astype(int))
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": muted})
    figure, axes = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, sharey="row")
    for column, (task, first, second) in enumerate(panels):
        pair = [data[task][first], data[task][second]]
        rng = np.random.default_rng(0)
        curves = defaultdict(list)
        for _ in range(DRAWS):
            seen = [draw(rng, k, PILOT) for k in pair]
            if min(k.sum() for k in seen) == 0:
                continue
            for law, label in (
                ("beta", "Beta"),
                ("able or never", "Able or never"),
                ("constant", "Constant chance"),
            ):
                fit = fit_skill(law, seen[0], PILOT)
                curves[0, label].append(fit.pass_chance(grid))
            skills = [fit_skill("beta", k, PILOT) for k in seen]
            team = [Model(s.params["alpha"], s.params["beta"]) for s in skills]
            rho, _ = fit_overlap(skills, seen, PILOT)
            for label, value in (
                ("Fitted overlap", rho),
                ("No overlap", 0),
                ("Full overlap", 1),
            ):
                curve = [fail_team(team, [n, n], value) for n in grid]
                curves[1, label].append(curve)
        for (row, label), values in curves.items():
            i = [name for r, name in curves if r == row].index(label)
            axes[row, column].plot(
                grid,
                np.median(values, axis=0),
                color=colors[i],
                linestyle=styles[i],
                linewidth=2,
                label=label,
            )
        shares = [[fail_share(k, ATTEMPTS, n) for n in marks] for k in pair]
        measured = [
            [1 - s.mean() for s in shares[0]],
            [(a * b).mean() for a, b in zip(*shares, strict=True)],
        ]
        for row in (0, 1):
            axes[row, column].plot(
                marks,
                measured[row],
                "o",
                color=ink,
                markeredgecolor="white",
                markersize=7,
                label="Measured",
            )
        axes[0, column].set_title(f"{task}\n{first}", fontsize=9)
        axes[1, column].set_title(f"{first} + {second}", fontsize=9)
        axes[1, column].set_xlabel("Attempts per model")
    for axis in axes.flat:
        axis.set_xscale("log")
        axis.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        axis.xaxis.set_minor_locator(plt.NullLocator())
        axis.set_ylim(0, 1.02)
        axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(colors=muted, length=0)
    axes[0, 0].set_ylabel("Chance that a model passes")
    axes[1, 0].set_ylabel("Chance that both models fail")
    figure.tight_layout(rect=(0, 0, 0.83, 1))
    for row in (0, 1):
        box = axes[row, 2].get_position()
        handles, labels = axes[row, 2].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="center left",
            frameon=False,
            bbox_to_anchor=(box.x1 + 0.01, (box.y0 + box.y1) / 2),
        )
    FIGURE.parent.mkdir(exist_ok=True)
    figure.savefig(FIGURE, dpi=160, facecolor="white")


def main():
    data = load(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA)
    skills = [(t, m, k) for t, models in data.items() for m, k in models.items()]
    pairs = [
        (t, names, [models[n] for n in names])
        for t, models in data.items()
        for names in combinations(sorted(models), 2)
    ]
    # Llama-3-70B-Instruct with Gemma-7B: the skills fitted on all attempts.
    names = ("Llama-3-70B-Instruct", "Gemma-7B")
    checks = [
        (
            rho,
            task,
            len(data[task][names[0]]),
            [
                tuple(fit_skill("beta", data[task][n], ATTEMPTS).params.values())
                for n in names
            ],
        )
        for task in ("MATH", "CodeContests")
        for rho in (0.7, 0.85, 0.95)
    ]
    with Pool(6) as pool:
        checked = pool.map_async(check_job, checks, chunksize=1)
        overlaps = pool.map_async(overlap_job, pairs, chunksize=1)
        fits = pool.map(skill_job, skills, chunksize=1)
        overlaps = [row for rows in overlaps.get() for row in rows]
        checked = checked.get()
    write(
        {
            "skill_fit": (
                "task, model, law, attempts, problems, draw, alpha, beta, p, able",
                [row for part, _ in fits for row in part],
            ),
            "skill_score": (
                "task, model, law, attempts, problems, draw, log_score_per_attempt, "
                "predicted_pass_1000, measured_pass_1000",
                [row for _, part in fits for row in part],
            ),
            "overlap_fit": ("task, model_a, model_b, kind, attempts, value", overlaps),
            "overlap_check": (
                "rho, task, problems, attempts, mean, low, high",
                [row for rows in checked for row in rows],
            ),
        }
    )
    plot(data)


if __name__ == "__main__":
    main()
