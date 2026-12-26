"""Draws the figures of docs/swe/results.md from the tables `swe_...` in
results/results.sqlite. Name figures to draw only these."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "results/results.sqlite"
FIGURES = ROOT / "docs/figures"
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
# One color for each director, in all figures.
STYLE = {
    "RL": ("RL policy", "#257de0", "o"),
    "heuristic": ("Best heuristic", "#f47230", "s"),
    "fixed": ("Best fixed workflow", "#00b894", "D"),
    "broadcast": ("Broadcast", "#8a8a8a", "v"),
}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
SIZES = (1, 3, 5, 10, 20)
JOBS = ("draft", "unit test", "integration test", "fix", "mocks")


def read(query, *values):
    with closing(sqlite3.connect(DATABASE)) as db:
        return db.execute(query, values).fetchall()


def gaps(name, other, measure="objective"):
    """{team: (difference, half interval)} on the same team, in points."""
    rows = read(
        """SELECT team, gap, error FROM swe_gaps WHERE director = ? AND other = ?
        AND team = other_team AND measure = ?""",
        *(name, other, measure),
    )
    return {team: (100 * gap, 100 * error) for team, gap, error in rows}


def tidy(axis, across="y"):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#c2c2c2")
    axis.tick_params(colors=SOFT, length=0, labelsize=9)
    axis.grid(axis=across, color=GRID, lw=0.8)
    axis.set_axisbelow(True)


def above(figure, axis):
    """One legend above all panels, so that it covers no line."""
    marks, names = axis.get_legend_handles_labels()
    how = dict(ncols=len(names), frameon=False, fontsize=9)
    figure.legend(marks, names, loc="outside upper left", **how)


def save(figure, name):
    figure.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(figure)


def scaling():
    """The objective and the score by team size, and the gain of RL."""
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    places = range(len(SIZES))
    for axis, column in zip(axes, ("objective", "score"), strict=False):
        for name, (label, color, marker) in STYLE.items():
            means = dict(
                read(f"SELECT team, {column} FROM swe_results WHERE director = ?", name)
            )
            line = [100 * means[str(n)] for n in SIZES]
            how = dict(color=color, marker=marker, lw=2, ms=6, label=label)
            axis.plot(places, line, markeredgecolor="white", **how)
        axis.set_title(f"{column.capitalize()}, points", fontsize=10, loc="left")
    for team, dash in (("strong 1", (6, 4)), ("strong 3", (2, 2))):
        ((score,),) = read(
            "SELECT score FROM swe_results WHERE team = ? AND director = 'heuristic'",
            team,
        )
        axes[1].axhline(100 * score, color=SOFT, lw=1.5, dashes=dash)
        text = f"{team[-1]} strong model{'s' * (team[-1] == '3')}: {100 * score:.0f}"
        axes[1].text(0, 100 * score + 0.4, text, color=SOFT, fontsize=8)
    for other in ("fixed", "heuristic"):
        found = gaps("RL", other)
        label, color, marker = STYLE[other]
        shift = -0.06 if other == "fixed" else 0.06
        axes[2].errorbar(
            [p + shift for p in places],
            [found[str(n)][0] for n in SIZES],
            [found[str(n)][1] for n in SIZES],
            **dict(color=color, marker=marker, lw=2, ms=6, markeredgecolor="white"),
            **dict(elinewidth=1.2, label=f"over the {label.lower()}"),
        )
    axes[2].axhline(0, color=SOFT, lw=1)
    axes[2].set_title("Gain of RL, points of the objective", fontsize=10, loc="left")
    for axis in axes:
        tidy(axis)
        axis.set_xticks(places, SIZES)
        axis.set_xlabel("Cheap workers $N$", fontsize=9, color=SOFT)
    axes[1].set_ylim(top=38)
    axes[2].set_ylim(top=8)
    axes[2].legend(frameon=False, fontsize=8, loc="upper left")
    above(figure, axes[0])
    save(figure, "swe-scaling.png")


WORLDS = (
    ("", "The world of the design, 2 seeds"),
    ("posts lose more", "Posts lose half of what they kept"),
    ("overload x3", "Overload by messages ×3"),
    ("copying x3", "Copied mistakes ×3"),
    ("channel /10", "Channel 10 times slower"),
    ("failures", "Workers fail during the project"),
    ("usual", "More training, same world"),
    ("no messages", "No messages"),
    ("no ripple", "No ripple to the children"),
    ("one draft", "Only one draft for each module"),
    ("free memory", "Contexts never get long"),
)


def worlds():
    """The gain of RL when one thing in the world changes, for N = 10."""
    figure, axes = plt.subplots(
        1, 2, figsize=(9, 4), sharey=True, sharex=True, layout="constrained"
    )
    for axis, other in zip(axes, ("fixed", "heuristic"), strict=True):
        found, (label, color, marker) = gaps("RL", other), STYLE[other]
        for place, (world, _) in enumerate(WORLDS):
            team = f"10/{world}" if world else "10"
            if team in found:
                value, error = found[team]
                how = dict(color=color, marker=marker, ms=7, markeredgecolor="white")
                axis.errorbar(value, place, xerr=error, elinewidth=1.5, **how)
        # Below the line, one policy has trained 150 more updates in each world.
        axis.axhline(5.5, color="#c2c2c2", lw=1)
        axis.axvline(0, color=SOFT, lw=1)
        axis.set_title(f"RL minus {label.lower()}", fontsize=10, loc="left")
        axis.set_xlabel("Points of the objective", fontsize=9, color=SOFT)
        tidy(axis, "x")
    axes[0].set_yticks(range(len(WORLDS)), [text for _, text in WORLDS])
    axes[0].invert_yaxis()
    save(figure, "swe-worlds.png")


def jobs():
    """Which tier gets which job, and where in the graph, for N = 10."""
    query = """SELECT director FROM swe_tuned WHERE team = '10' AND director IN
        ('greedy', 'adaptive') ORDER BY objective DESC LIMIT 1"""
    ((best,),) = read(query)
    names = {"RL": "seed 0", "heuristic": best, "fixed": "fixed"}
    figure, axes = plt.subplots(
        1, 3, figsize=(11, 3.4), sharey=True, layout="constrained"
    )
    for axis, name in zip(axes, names, strict=True):
        rows = read(
            """SELECT job, tier, SUM(jobs) FROM swe_jobs WHERE team = '10'
            AND director = ? GROUP BY job, tier""",
            names[name],
        )
        count = {(job, tier): value for job, tier, value in rows}
        table = [[count.get((job, tier), 0) for tier in (1, 2, 3, 4)] for job in JOBS]
        whole = [max(sum(row), 1e-9) for row in table]
        share = [
            [100 * v / total for v in row]
            for row, total in zip(table, whole, strict=True)
        ]
        image = axis.imshow(share, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
        for y, row in enumerate(share):
            for x, value in enumerate(row):
                ink = "white" if value > 45 else INK
                axis.text(
                    *(x, y, f"{value:.0f}%" if table[y][x] or sum(table[y]) else "–"),
                    **dict(ha="center", va="center", color=ink, fontsize=9),
                )
        axis.set_xticks(range(4), [f"Tier {t}" for t in (1, 2, 3, 4)])
        axis.set_title(STYLE[name][0], fontsize=10, loc="left")
        axis.spines[:].set_visible(False)
        axis.tick_params(colors=SOFT, length=0, labelsize=9)
    axes[0].set_yticks(range(len(JOBS)), [job.capitalize() for job in JOBS])
    bar = figure.colorbar(image, ax=axes, shrink=0.8)
    bar.set_label("Share of the jobs of this kind", fontsize=9, color=SOFT)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=SOFT, length=0, labelsize=8)
    save(figure, "swe-jobs.png")


RED_BLUE = LinearSegmentedColormap.from_list(
    "strong-team", ["#a82a2b", "#ec4647", "#efefef", "#338ced", "#0f4a96"]
)


def win_map():
    """Score of the RL team minus the strong model, by money and false alarms."""
    rows = read(
        """SELECT team, money_factor, alarms, score, money, minutes, score_error
        FROM swe_win_map WHERE director = 'RL'"""
    )
    factors, alarms = (sorted({row[i] for row in rows}) for i in (1, 2))
    figure, axes = plt.subplots(
        1, 3, figsize=(11, 3), sharey=True, layout="constrained"
    )
    for axis, team in zip(axes, ("3", "10", "20"), strict=True):
        cells = {(row[1], row[2]): row[3:] for row in rows if row[0] == team}
        score = [[100 * cells[f, a][0] for f in factors] for a in alarms]
        image = axis.imshow(score, cmap=RED_BLUE, vmin=-20, vmax=20, aspect="auto")
        for y, a in enumerate(alarms):
            for x, f in enumerate(factors):
                gap, money, minutes, error = cells[f, a]
                wins = gap - error > 0 and money <= 0 and minutes <= 0
                ink = "white" if abs(gap) > 0.08 else INK
                text = f"{100 * gap:+.0f}" + ("\nwins" if wins else "")
                how = dict(ha="center", va="center", color=ink, fontsize=9)
                axis.text(x, y, text, **how)
        axis.set_xticks(range(len(factors)), [f"×{f:g}" for f in factors])
        axis.set_yticks(range(len(alarms)), [f"{a:g}" for a in alarms])
        axis.set_xlabel("Money of the team", fontsize=9, color=SOFT)
        axis.set_title(f"$N$ = {team}", fontsize=10, loc="left")
        axis.spines[:].set_visible(False)
        axis.tick_params(colors=SOFT, length=0, labelsize=9)
    axes[0].set_ylabel("False alarms of each worker", fontsize=9, color=SOFT)
    bar = figure.colorbar(image, ax=axes, shrink=0.8, extend="both")
    bar.set_label("Score of the team minus\nthe strong model, points", fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=SOFT, length=0, labelsize=8)
    save(figure, "swe-win-map.png")


# Writing, testing, and the rest.
KINDS = {0: "Draft or fix", 4: "Draft or fix", 2: "Test", 3: "Test"}
KIND_COLORS = {"Draft or fix": "#257de0", "Test": "#f47230", "Other": "#c2c2c2"}


def timeline():
    """All jobs of one project with 10 workers."""
    figure, axes = plt.subplots(
        2, 1, figsize=(11, 5.6), sharex=True, layout="constrained"
    )
    for axis, name in zip(axes, ("RL", "fixed"), strict=True):
        rows = read(
            """SELECT begin, end, worker, job, module FROM swe_chart
            WHERE director = ? ORDER BY number""",
            "seed 0" if name == "RL" else name,
        )
        last = max([end or 0 for _, end, *_ in rows] + [row[0] for row in rows])
        integrated = {}  # modules by place, because near labels would overlap
        for begin, end, worker, job, module in rows:
            if job == 6:  # integrate
                axis.plot(begin, -0.9, marker="v", color=INK, ms=5, clip_on=False)
                integrated.setdefault(round(begin / last * 60), []).append(module + 1)
                continue
            color = KIND_COLORS[KINDS.get(job, "Other")]
            width = (end or last) - begin
            how = dict(height=0.72, color=color, edgecolor="white", linewidth=0.8)
            axis.barh(worker, width, left=begin, **how)
            if job in KINDS and width > last / 60:
                middle = begin + width / 2
                how = dict(ha="center", va="center", fontsize=7, color="white")
                axis.text(middle, worker, module + 1, **how)
        for place, modules in integrated.items():
            text = ", ".join(map(str, modules))
            how = dict(ha="center", fontsize=7, color=SOFT)
            axis.text(place * last / 60, -1.35, text, **how)
        axis.set_yticks([-0.9, *range(10)], ["Integrated", *range(1, 11)])
        axis.invert_yaxis()
        axis.set_ylabel("Worker", fontsize=9, color=SOFT)
        axis.set_title(STYLE[name][0], fontsize=10, loc="left")
        tidy(axis, "x")
    axes[1].set_xlabel("Minutes", fontsize=9, color=SOFT)
    marks = [plt.Rectangle((0, 0), 1, 1, color=c) for c in KIND_COLORS.values()]
    names = [*list(KIND_COLORS)[:2], "Compact or mocks"]
    figure.legend(
        *(marks, names),
        **dict(loc="outside upper right", ncols=3, frameon=False, fontsize=9),
    )
    save(figure, "swe-timeline.png")


def training():
    """The objective on the tuning projects during the training."""
    figure, axes = plt.subplots(
        1, 3, figsize=(10, 3.3), sharey=True, layout="constrained"
    )
    for axis, team in zip(axes, (3, 10, 20), strict=True):
        for policy in ("seed 0", "seed 1", "seed 0, no start"):
            rows = read(
                """SELECT step, value FROM swe_training WHERE policy = ?
                AND measure = ? ORDER BY step""",
                *(policy, f"objective {team}"),
            )
            if rows:
                own = "start" in policy
                color, label = (
                    ("#ec4647", "Without the start")
                    if own
                    else (
                        "#257de0",
                        "From the copied heuristic, 2 seeds"
                        if policy == "seed 0"
                        else None,
                    )
                )
                steps, values = zip(*rows, strict=True)
                values = [100 * v for v in values]
                axis.plot(steps, values, color=color, lw=2, label=label)
        for name in ("heuristic", "fixed"):
            query = """SELECT MAX(objective) FROM swe_tuned WHERE team = ?
                AND (director = 'fixed') = ? AND director != 'broadcast'"""
            ((value,),) = read(query, str(team), name == "fixed")
            label, color, _ = STYLE[name]
            dash = dict(lw=1.5, dashes=(6, 4))
            axis.axhline(100 * value, color=color, label=label, **dash)
        axis.set_title(f"$N$ = {team}", fontsize=10, loc="left")
        axis.set_xlabel("Updates of PPO", fontsize=9, color=SOFT)
        tidy(axis)
    axes[0].set_ylabel("Objective, points", fontsize=9, color=SOFT)
    above(figure, axes[0])
    save(figure, "swe-training.png")


PARTS = {f.__name__: f for f in (scaling, worlds, win_map, jobs, timeline, training)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", default=list(PARTS))
    for name in parser.parse_args().figures:
        PARTS[name]()


if __name__ == "__main__":
    main()
