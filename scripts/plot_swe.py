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
from matplotlib.patheffects import withStroke  # noqa: E402
from matplotlib.text import Text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "results/results.sqlite"
FIGURES = ROOT / "docs/figures"
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
# One color for each director, in all figures.
STYLE = {
    "rl": ("RL policy", "#257de0", "o"),
    "heuristic": ("Best heuristic", "#f47230", "s"),
    "fixed": ("Best fixed workflow", "#00b894", "D"),
}
# One color for each team, if the figure compares teams.
TEAMS = {
    "3": ("3 small models, RL", "#84b9f3", "o"),
    "10": ("10 small models, RL", "#257de0", "s"),
    "20": ("20 small models, RL", "#0e3d7e", "D"),
    "strong 1": ("One Fable", "#ec4647", "^"),
}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
SIZES = (1, 3, 5, 10, 20)
LIMITS, HOURS = (8, 20, 50, 150), (1, 5, 15)
CASES = ((8, 1), (50, 5), (50, 15))  # for the scaling and the training
CHECKS = ((8, 1), (50, 5))
DOLLAR = "\\$"  # two free dollar signs in a text start a formula
CASE = "limit_usd = ? AND hour = ?"


def read(query, *values):
    with closing(sqlite3.connect(DATABASE)) as db:
        rows = db.execute(query, values).fetchall()
    if not rows:
        raise ValueError(f"no rows for {values}: {query}")
    return rows


def one(query, *values):
    """The only row."""
    rows = read(query, *values)
    if len(rows) > 1:
        raise ValueError(f"{len(rows)} rows and not one for {values}: {query}")
    return rows[0]


def director(name, team, case):
    """The name in the tables. The tuning selects the best heuristic of a case."""
    if name != "heuristic":
        return name
    query = f"""SELECT director FROM swe_tuned WHERE team = ? AND {CASE}
        AND director IN ('greedy', 'adaptive') ORDER BY objective DESC LIMIT 1"""
    # Nothing is tuned for the failures, because no director knows of them.
    return one(query, team.removesuffix("/failures"), *case)[0]


def result(name, team, case):
    """The score, dollars, hours and objective. Points are from 0 to 100."""
    query = f"""SELECT score, dollars, hours, objective FROM swe_results
        WHERE director = ? AND team = ? AND {CASE}"""
    score, dollars, hours, value = one(query, director(name, team, case), team, *case)
    return dict(score=100 * score, dollars=dollars, hours=hours, objective=100 * value)


def fable(case):
    (name,) = one(f"SELECT director FROM swe_fable WHERE {CASE}", *case)
    return result(name, "strong 1", case)


def words(case):
    limit, hour = case
    return f"{DOLLAR}{limit:g}, {hour:g} point{'s' * (hour != 1)} for an hour"


def tidy(axis, across="y"):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#c2c2c2")
    axis.tick_params(colors=SOFT, length=0, labelsize=9)
    axis.grid(axis=across, color=GRID, lw=0.8)
    axis.set_axisbelow(True)


def ask(figure, question):
    figure.suptitle(question, x=0.005, ha="left", fontsize=12, color=INK)


def below(figure, marks, names):
    """One legend below all panels, so that it covers no line."""
    how = dict(ncols=len(names), frameon=False, fontsize=9)
    figure.legend(marks, names, loc="outside lower left", **how)


def save(figure, name):
    figure.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_near(axis, points):
    """Writes the text of each (x, y, text) at the nearest free place."""
    renderer, pixels = axis.figure.canvas.get_renderer(), axis.figure.dpi / 72
    taken = []
    for x, y, _ in points:
        x, y = axis.transData.transform((x, y))
        box = matplotlib.transforms.Bbox.from_bounds(x, y, 0, 0)
        taken.append(box.padded(5 * pixels))
    ways = ((0, 1), (0, -1), (1.4, 0), (-1.4, 0), (0.8, 0.8), (-0.8, 0.8))
    ways += ((0.8, -0.8), (-0.8, -0.8))
    places = [(r * a, r * b) for r in (12, 18, 25, 33, 42, 52) for a, b in ways]
    for x, y, text in points:
        for place in places:
            far = max(map(abs, place)) > 17
            note = axis.annotate(
                *(text, (x, y), place),
                **dict(textcoords="offset points", ha="center", va="center"),
                **dict(fontsize=7.5, color=INK, zorder=5),
                arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.6) if far else None,
                path_effects=[withStroke(linewidth=2, foreground="white")],
            )
            note.update_positions(renderer)
            box = Text.get_window_extent(note, renderer)  # without the arrow
            inside = axis.bbox.containsx(box.x0) and axis.bbox.containsx(box.x1)
            inside &= axis.bbox.containsy(box.y0) and axis.bbox.containsy(box.y1)
            if inside and not any(box.overlaps(other) for other in taken):
                taken.append(box.padded(2 * pixels))
                break
            note.remove()
        else:
            raise ValueError(f"no free place for the label {text!r}")


def frontier():
    """Score, dollars and hours of the teams with RL and of one Fable."""
    found = {}
    for hour in HOURS:
        for team in TEAMS:
            for limit in LIMITS:
                case = limit, hour
                values = fable(case) if "strong" in team else result("rl", team, case)
                found[team, case] = values["score"], values["dollars"], values["hours"]

    def beaten(point):
        return any(
            other != point
            and other[0] >= point[0]
            and all(a <= b for a, b in zip(other[1:], point[1:], strict=True))
            for other in found.values()
        )

    figure, axes = plt.subplots(
        1, 3, figsize=(12, 5), sharex=True, sharey=True, layout="constrained"
    )
    for axis, hour in zip(axes, HOURS, strict=True):
        for team, (label, color, marker) in TEAMS.items():
            line = [found[team, (limit, hour)] for limit in LIMITS]
            scores, dollars, _ = zip(*line, strict=True)
            axis.plot(dollars, scores, color=color, lw=1.5, alpha=0.5)
            for point in line:
                fill = "white" if beaten(point) else color
                how = dict(color=color, marker=marker, ms=7, markerfacecolor=fill)
                axis.plot(point[1], point[0], ls="", markeredgewidth=1.5, **how)
            axis.plot([], [], color=color, marker=marker, ms=7, lw=1.5, label=label)
        plural = "s" * (hour != 1)
        title = f"An hour costs {hour} point{plural}"
        axis.set_title(title, fontsize=10, loc="left")
        axis.set_xlabel("Dollars for a project", fontsize=9, color=SOFT)
        tidy(axis)
        axis.margins(0.12)
    axes[0].set_xscale("log")
    low, high = axes[0].get_xlim()
    ticks = [d for d in (1, 2, 5, 10, 20, 50, 100) if low < d < high]
    axes[0].set_xticks(ticks, [f"{DOLLAR}{d}" for d in ticks])
    axes[0].minorticks_off()
    axes[0].set_ylabel("Score, points", fontsize=9, color=SOFT)
    ask(figure, "Which team gives the most score for its dollars and hours?")
    marks, names = axes[0].get_legend_handles_labels()
    for fill, name in (
        (SOFT, "Filled: on the frontier of the three panels"),
        ("white", "Open: another point is better"),
    ):
        how = dict(ls="", marker="o", color=SOFT, markerfacecolor=fill, ms=7)
        marks.append(plt.Line2D([], [], **how))
        names.append(name)
    below(figure, marks, names)
    figure.canvas.draw()  # The labels need the final places of the panels.
    figure.set_layout_engine("none")
    for axis, hour in zip(axes, HOURS, strict=True):
        texts = []
        for team in TEAMS:
            own = []
            for limit in LIMITS:
                score, dollars, hours = found[team, (limit, hour)]
                text = f"{hours:.1f} h"
                # Points of one team at almost the same place share a label.
                if not any(
                    text == other and abs(score - s) < 1 and abs(dollars / d - 1) < 0.1
                    for d, s, other in own
                ):
                    own.append((dollars, score, text))
            texts += own
        write_near(axis, texts)
    save(figure, "swe-frontier.png")


def signed(value, unit="", digits=1):
    value = round(value, digits)
    return f"{'−' if value < 0 else '+'}{unit}{abs(value):.{digits}f}"


def win_map():
    """RL with small models minus one Fable, in each case."""
    colors = {
        "Small models have the higher score": "#9dc8f7",
        "No clear difference: the 95% interval contains 0": "#efefef",
        "Fable has the higher score": "#f6aaaa",
    }
    more, same, less = colors.values()
    figure, axes = plt.subplots(
        1, 3, figsize=(12, 4.6), sharey=True, layout="constrained"
    )
    query = f"""SELECT gap, error FROM swe_gaps WHERE director = 'rl' AND team = ?
        AND other = 'fable' AND {CASE} AND measure = ?"""
    for axis, team in zip(axes, ("3", "10", "20"), strict=True):
        for y, limit in enumerate(LIMITS):
            for x, hour in enumerate(HOURS):
                score, dollars, hours, objective = (
                    one(query, team, limit, hour, measure)
                    for measure in ("score", "dollars", "hours", "objective")
                )
                gap, error = 100 * score[0], 100 * score[1]
                color = same if abs(gap) <= error else more if gap > 0 else less
                axis.add_patch(
                    plt.Rectangle((x - 0.48, y - 0.47), 0.96, 0.94, fc=color)
                )
                how = dict(ha="center", va="center", color=INK)
                text = f"{signed(gap)} ± {error:.1f}"
                axis.text(x, y - 0.25, text, fontsize=10, weight="bold", **how)
                text = f"{signed(dollars[0], DOLLAR)}, {signed(hours[0], digits=2)} h"
                axis.text(x, y + 0.06, text, fontsize=8, **how)
                gap, error = 100 * objective[0], 100 * objective[1]
                text = f"net {signed(gap)} ± {error:.1f}"
                axis.text(x, y + 0.29, text, fontsize=8, **how)
        axis.set(xlim=(-0.5, 2.5), ylim=(3.5, -0.5))
        axis.set_xticks(range(3), HOURS)
        axis.set_yticks(range(4), [f"{DOLLAR}{limit}" for limit in LIMITS])
        axis.set_xlabel("Points for an hour", fontsize=9, color=SOFT)
        axis.set_title(f"{team} small models minus Fable", fontsize=10, loc="left")
        axis.spines[:].set_visible(False)
        axis.tick_params(colors=SOFT, length=0, labelsize=9)
    axes[0].set_ylabel("Money limit", fontsize=9, color=SOFT)
    ask(figure, "Where do small models with RL get a higher score than one Fable?")
    marks = [plt.Rectangle((0, 0), 1, 1, color=color) for color in colors.values()]
    marks.append(plt.Line2D([], [], ls=""))
    text = "Bold: score. Below: dollars, hours, net (objective)"
    below(figure, marks, [*colors, text])
    save(figure, "swe-win-map.png")


def scaling():
    """The objective and the score by team size."""
    figure, axes = plt.subplots(
        *(2, len(CASES)),
        **dict(figsize=(11, 6), sharex=True, sharey="row", layout="constrained"),
    )
    places = range(len(SIZES))
    for column, case in enumerate(CASES):
        lines = {name: [result(name, str(n), case) for n in SIZES] for name in STYLE}
        for axis, measure in zip(axes[:, column], ("objective", "score"), strict=True):
            for name, (label, color, marker) in STYLE.items():
                line = [values[measure] for values in lines[name]]
                how = dict(color=color, marker=marker, lw=2, ms=7, label=label)
                axis.plot(places, line, markeredgecolor="white", **how)
            level = fable(case)[measure]
            how = dict(color=SOFT, lw=1.5, dashes=(6, 4), zorder=1)
            axis.axhline(level, label="One Fable, its best director", **how)
            how = dict(textcoords="offset points", va="center", fontsize=8)
            place = dict(xy=(1, level), xycoords=("axes fraction", "data"))
            axis.annotate(f"{level:.1f}", xytext=(3, 0), color=SOFT, **place, **how)
            tidy(axis)
        axes[0, column].set_title(words(case), fontsize=10, loc="left")
        axes[1, column].set_xticks(places, SIZES)
        axes[1, column].set_xlabel("Small models $N$", fontsize=9, color=SOFT)
    axes[0, 0].set_ylabel("Objective, points", fontsize=9, color=SOFT)
    axes[1, 0].set_ylabel("Score, points", fontsize=9, color=SOFT)
    ask(figure, "Does a larger team help, and which director uses it best?")
    below(figure, *axes[0, 0].get_legend_handles_labels())
    save(figure, "swe-scaling.png")


# Names in the tables swe_jobs and swe_use, and their labels.
JOBS = {
    "draft": "Draft",
    "fix": "Fix",
    "unit test": "Unit test",
    "integration test": "Integration test",
    "mocks": "Mocks",
    "compact": "Compact",
}
TIERS = {0: "Best", 1: "Middle", 2: "Nano"}  # the small models
PLACES = {"hub": "Hub", "inner module": "Inner", "leaf": "Leaf"}  # a compact has "none"
WORK = {
    "jobs at the same time": "Jobs at the same time",
    "effective workers": "Effective number of workers",
}
# The objective of RL minus its objective with this change.
TAKEN = {
    "value of the other workers": "With only 3 of\nthe 10 workers",
    "value of the choice": "With a random\nfree worker",
}
USERS = {"rl": "rl", "heuristic": "best heuristic"}  # in swe_jobs and swe_use


def shares(axis, name, case):
    """The jobs of one kind by tier, and by place in the graph."""
    rows = read(
        f"""SELECT job, tier, place, jobs FROM swe_jobs
        WHERE director = ? AND team = '10' AND {CASE}""",
        *(USERS[name], *case),
    )
    unknown = {r[:3] for r in rows if r[0] not in JOBS or r[1] not in TIERS}
    unknown |= {r[:3] for r in rows if r[2] not in (*PLACES, "none")}
    if unknown:
        raise ValueError(f"unknown jobs, tiers or places in swe_jobs: {unknown}")
    for y, job in enumerate(JOBS):
        for start, column, kinds in ((0, 1, TIERS), (3.2, 2, PLACES)):
            counts = [
                sum(r[3] for r in rows if r[0] == job and r[column] == k) for k in kinds
            ]
            for x, count in enumerate(counts):
                share = count / sum(counts) if sum(counts) else 0
                box = (start + x - 0.48, y - 0.47), 0.96, 0.94
                axis.add_patch(plt.Rectangle(*box, fc=BLUES(share)))
                text = f"{100 * share:.0f}" if sum(counts) else "–"
                ink = "white" if share > 0.65 else INK
                how = dict(ha="center", va="center", color=ink, fontsize=8.5)
                axis.text(start + x, y, text, **how)
    axis.set(xlim=(-0.5, 5.7), ylim=(len(JOBS) - 0.5, -0.5))
    names = [*TIERS.values(), *PLACES.values()]
    axis.set_xticks([0, 1, 2, 3.2, 4.2, 5.2], names)
    axis.set_yticks(range(len(JOBS)), JOBS.values())
    axis.set_title(f"{STYLE[name][0]}\n{words(case)}", fontsize=9, loc="left")
    axis.spines[:].set_visible(False)
    axis.tick_params(colors=SOFT, length=0, labelsize=8)


def used(name, case, measure):
    query = f"""SELECT value, error FROM swe_use
        WHERE director = ? AND team = '10' AND {CASE} AND measure = ?"""
    return one(query, USERS[name], *case, measure)


def use():
    """Who does which job, how many work, and what the choice of workers is worth."""
    figure = plt.figure(figsize=(12, 7), layout="constrained")
    top, bottom = figure.subfigures(2, 1, height_ratios=(1.1, 1), hspace=0.05)
    axes = top.subplots(1, 4, sharey=True)
    kinds = [(name, case) for case in CHECKS for name in ("rl", "heuristic")]
    for axis, (name, case) in zip(axes, kinds, strict=True):
        shares(axis, name, case)
    text = "Percent of the jobs of a kind: tier of the worker, and place of the module"
    top.supxlabel(text, fontsize=9, color=SOFT)

    axes = bottom.subplots(1, 3)
    cases = [words(case).replace(", ", "\n") for case in CHECKS]
    for axis, (measure, title) in zip(axes, WORK.items(), strict=False):
        for shift, name in ((-0.13, "rl"), (0.13, "heuristic")):
            label, color, _ = STYLE[name]
            for x, case in enumerate(CHECKS):
                value, error = used(name, case, measure)
                how = dict(ecolor=INK, error_kw=dict(lw=1), color=color, label=label)
                axis.bar(x + shift, value, 0.24, yerr=error, **how)
                how = dict(ha="center", va="bottom", fontsize=8, color=INK)
                axis.text(x + shift, value + error + 0.15, f"{value:.1f}", **how)
        axis.set_xticks(range(2), cases)
        axis.set_xlim(-0.6, 1.6)
        axis.set_ylim(0, 11)
        axis.set_title(f"{title}, of 10", fontsize=10, loc="left")
    axis = axes[2]
    for shift, case, marker in ((-0.12, CHECKS[0], "o"), (0.12, CHECKS[1], "D")):
        values, errors = zip(*(used("rl", case, m) for m in TAKEN), strict=True)
        x = [place + shift for place in range(len(TAKEN))]
        fill = STYLE["rl"][1] if marker == "o" else "white"
        how = dict(color=STYLE["rl"][1], marker=marker, ms=8, markerfacecolor=fill)
        points = [100 * v for v in values], [100 * e for e in errors]
        axis.errorbar(x, *points, ls="", elinewidth=1.5, label=words(case), **how)
    axis.axhline(0, color=SOFT, lw=1)
    axis.set_xticks(range(len(TAKEN)), TAKEN.values())
    axis.set_xlim(-0.6, 1.6)
    axis.set_title("Points of the objective that RL loses", fontsize=10, loc="left")
    for axis in axes:
        tidy(axis)
    ask(figure, "How does RL use ten workers, compared with the best heuristic?")
    marks, names = axes[0].get_legend_handles_labels()
    more = axes[2].get_legend_handles_labels()
    below(bottom, [*marks[::2], *more[0]], [*names[::2], *more[1]])
    save(figure, "swe-use.png")


WORLDS = {
    "": "The usual world",
    "/channel /10": "Channel 10 times slower",
    "/posts lose more": "Posts lose more details",
    "/no messages": "No messages",
    "/free memory": "Contexts never get long",
    "/failures": "Workers fail after 30 minutes",
}


def checks():
    """What each change of the world costs, and what is left of the gain of RL."""
    figure, axes = plt.subplots(
        2, 2, figsize=(11, 5.6), sharey=True, sharex="col", layout="constrained"
    )
    query = f"""SELECT gap, error FROM swe_gaps WHERE director = 'rl' AND team = ?
        AND other_team = team AND other = 'best heuristic' AND {CASE}
        AND measure = 'objective'"""
    for (left, right), case in zip(axes, CHECKS, strict=True):
        for place, world in enumerate(WORLDS):
            team = f"10{world}"
            for shift, name in ((-0.13, "rl"), (0.13, "heuristic")):
                label, color, marker = STYLE[name]
                usual = result(name, "10", case)["objective"]
                change = result(name, team, case)["objective"] - usual
                how = dict(marker=marker, ms=7, markeredgecolor="white", color=color)
                left.plot([0, change], [place + shift] * 2, color=color, lw=1.5)
                left.plot(change, place + shift, ls="", label=label, **how)
            gap, error = (100 * v for v in one(query, team, *case))
            how = dict(color=INK, marker="o", ms=7, markeredgecolor="white")
            right.errorbar(gap, place, xerr=error, elinewidth=1.5, **how)
        how = dict(fontsize=10, loc="left")
        left.set_title(f"Change from the usual world: {words(case)}", **how)
        right.set_title(f"RL minus best heuristic: {words(case)}", **how)
        for axis in (left, right):
            axis.axvline(0, color=SOFT, lw=1)
            tidy(axis, "x")
    axes[0, 0].set_yticks(range(len(WORLDS)), WORLDS.values())
    axes[0, 0].invert_yaxis()
    for axis in axes[1]:
        axis.set_xlabel("Points of the objective", fontsize=9, color=SOFT)
    ask(figure, "Does RL keep its gain when the world changes?")
    marks, names = axes[0, 0].get_legend_handles_labels()
    below(figure, marks[:2], names[:2])
    save(figure, "swe-checks.png")


# Writing, testing, and the rest.
KINDS = {
    "draft": "Draft or fix",
    "fix": "Draft or fix",
    "unit test": "Test",
    "integration test": "Test",
}
KIND_COLORS = {"Draft or fix": "#257de0", "Test": "#f47230", "Other": "#c2c2c2"}


def timeline():
    """All jobs of one project."""
    limit, hour, _ = one("SELECT DISTINCT limit_usd, hour, project FROM swe_chart")
    (strong,) = one("SELECT DISTINCT director FROM swe_chart WHERE team = 'strong 1'")
    charts = {
        "10 small models, RL": ("10", "rl 0"),
        "10 small models, best fixed workflow": ("10", "fixed"),
        "One Fable": ("strong 1", strong),
    }
    query = """SELECT begin, end, worker, job, module FROM swe_chart
        WHERE team = ? AND director = ? ORDER BY number"""
    charts = {title: read(query, *who) for title, who in charts.items()}
    # A job that still runs at the end has no end.
    ends = [max(max(r[0], r[1] or 0) for r in rows) for rows in charts.values()]
    step, high = max(ends) / 64, 3  # the width of a number, and rows of numbers
    figure, axes = plt.subplots(
        *(3, 1),
        **dict(figsize=(12, 9), sharex=True, layout="constrained"),
        gridspec_kw=dict(height_ratios=(10 + high, 10 + high, 1 + high)),
    )
    for axis, (who, rows), last in zip(axes, charts.items(), ends, strict=True):
        written = {}  # the numbers at each place above the first worker
        for begin, end, worker, job, module in rows:
            how = dict(ha="center", va="center", fontsize=7)
            if job == "integrate":
                axis.plot(begin, -0.7, marker="v", color=INK, ms=4)
                place = round(begin / step)
                while written.get(place, 0) == high:
                    place -= 1
                y = -1.35 - 0.75 * written.get(place, 0)
                written[place] = written.get(place, 0) + 1
                axis.text(place * step, y, module + 1, color=INK, **how)
                continue
            width = (last if end is None else end) - begin
            color = KIND_COLORS[KINDS.get(job, "Other")]
            bar = dict(height=0.72, color=color, edgecolor="white", linewidth=0.8)
            axis.barh(worker, width, left=begin, **bar)
            if job in KINDS and width > step:
                middle = begin + width / 2
                axis.text(middle, worker, module + 1, color="white", **how)
        workers = 1 if who == "One Fable" else 10
        axis.set_yticks([-1.3, *range(workers)], ["Integrated", *range(1, workers + 1)])
        axis.set_ylim(workers - 0.4, -1 - 0.75 * high)
        axis.set_ylabel("Worker", fontsize=9, color=SOFT)
        axis.set_title(f"{who}: {last:.1f} hours", fontsize=10, loc="left")
        tidy(axis, "x")
    axes[-1].set_xlabel("Hours", fontsize=9, color=SOFT)
    case = words((limit, hour))
    ask(figure, f"How do ten small models and one Fable build one project? ({case})")
    marks = [plt.Rectangle((0, 0), 1, 1, color=c) for c in KIND_COLORS.values()]
    marks.append(plt.Line2D([], [], ls=""))
    names = [*list(KIND_COLORS)[:2], "Compact or mocks", "Numbers: the module"]
    below(figure, marks, names)
    save(figure, "swe-timeline.png")


def training():
    """The objective on the tuning projects during the training."""
    teams = {
        "3": "$N$ = 3",
        "10": "$N$ = 10",
        "20": "$N$ = 20",
        "strong 1": "One Fable",
    }
    figure, axes = plt.subplots(
        *(len(CASES), len(teams)),
        **dict(figsize=(12, 7), sharex=True, sharey="row", layout="constrained"),
    )
    query = "SELECT step, value FROM swe_training WHERE policy = ? AND measure = ?"
    for row, case in zip(axes, CASES, strict=True):
        for axis, team in zip(row, teams, strict=True):
            name = f"{team} ${case[0]} {case[1]}"
            for policy, color in (("0", "#0e3d7e"), ("1", "#519ced")):
                rows = read(f"{query} ORDER BY step", policy, f"objective {name}")
                steps, values = zip(*rows, strict=True)
                values = [100 * v for v in values]
                label = f"RL policy, seed {policy}"
                axis.plot(steps, values, color=color, lw=2, label=label)
            # Both seeds have the same teacher.
            rows = read(query, "0", f"teacher objective {name}")
            how = dict(color=STYLE["heuristic"][1], lw=1.5, dashes=(6, 4))
            axis.axhline(100 * rows[0][1], label="Teacher: the best heuristic", **how)
            tidy(axis)
        row[0].set_ylabel(f"{words(case)}\nObjective, points", fontsize=9, color=SOFT)
    for axis, title in zip(axes[0], teams.values(), strict=True):
        axis.set_title(title, fontsize=10, loc="left")
    for axis in axes[-1]:
        axis.set_xlabel("Updates of PPO", fontsize=9, color=SOFT)
    ask(figure, "Does the training make the policy better than its teacher?")
    below(figure, *axes[0, 0].get_legend_handles_labels())
    save(figure, "swe-training.png")


PARTS = {
    f.__name__: f for f in (frontier, win_map, scaling, use, checks, timeline, training)
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", default=list(PARTS))
    for name in parser.parse_args().figures:
        PARTS[name]()


if __name__ == "__main__":
    main()
