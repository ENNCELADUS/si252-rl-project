"""The tuning and the tables of scripts/simulate_swe.py, on a few small projects."""

import importlib.util
import json
import sqlite3
import sys
from contextlib import closing
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cheap_teams.swe_dag import (
    COMPACT,
    DELIVER,
    DRAFT,
    ITEM,
    RIGHT,
    SIMPLE,
    SPEED,
    UNIT,
    WAIT,
    keep,
    play,
    tables,
    who,
)
from cheap_teams.swe_directors import GRID
from cheap_teams.swe_ppo import make
from cheap_teams.swe_scenes import projects

PATH = Path(__file__).parents[1] / "scripts/simulate_swe.py"
# Low limits keep the projects short. The price of an hour is far apart.
CASES = ((2, 100), (3, 0.1))
ROUNDS = ((16, 8), (4, 16))
COLUMNS = ("director", "team", "limit_usd", "hour", "setting", "objective", "idle")


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("simulate_swe", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "DATABASE", tmp_path / "results.sqlite")
    monkeypatch.setattr(module, "DEVICE", "cpu")
    return module


def rows(script, query):
    with closing(sqlite3.connect(script.DATABASE)) as db:
        return db.execute(query).fetchall()


def write(script, objectives, team, case, setting=None):
    """Stores a tuned row for each director in `objectives`."""
    text = json.dumps(setting)
    new = [(name, team, *case, text, value, 0) for name, value in objectives.items()]
    script.store("swe_tuned", COLUMNS, new, 4)


def middle(name):
    return {key: values[len(values) // 2] for key, values in GRID[name].items()}


def run_main(script, monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["simulate_swe.py", *arguments])
    script.main()


@pytest.mark.parametrize("name", ["fixed", "adaptive"])
def test_a_case_does_not_depend_on_the_other_cases(script, name):
    both = script.tune(name, "3", CASES, ROUNDS)
    assert list(both) == list(CASES)
    assert both[CASES[0]][0] != both[CASES[1]][0]
    assert script.tune(name, "3", CASES[1:], ROUNDS) == {CASES[1]: both[CASES[1]]}
    for setting, _, idle in both.values():
        # The values of the grid, and not their nearest 32-bit numbers.
        assert all(value in GRID[name][key] for key, value in setting.items())
        assert 0 <= idle <= 1


def test_the_informed_heuristic_has_its_own_tuning(script):
    (known,), (usual,) = (
        script.tune(name, "3", CASES[1:], ROUNDS).values()
        for name in ("informed", "adaptive")
    )
    assert known[0].keys() == usual[0].keys() and known[1] != usual[1]


def test_each_case_gets_its_row(script, monkeypatch):
    monkeypatch.setattr(script, "CASES", CASES)
    monkeypatch.setattr(script, "tune", partial(script.tune, rounds=ROUNDS))
    options = dict(teams=["1"], directors=["greedy"])
    options = SimpleNamespace(**options, limits=(2, 3), hours=(100, 0.1))
    script.tune_all(options)
    stored = rows(script, "SELECT * FROM swe_tuned ORDER BY limit_usd")
    assert [row[:4] for row in stored] == [("greedy", "1", *case) for case in CASES]
    for case, row in zip(CASES, stored, strict=True):
        setting, objective, idle = script.tune("greedy", "1", [case])[case]
        assert (json.loads(row[4]), *row[5:]) == (setting, objective, idle)
        loaded = script.load("greedy", "1", case)
        assert {k: v.tolist() for k, v in loaded.items()} == {
            key: pytest.approx([value]) for key, value in setting.items()
        }


def test_the_command_line_selects_the_cases(script, monkeypatch):
    def tune(name, team, cases):
        return {case: ({}, 0.1, 0.0) for case in cases}

    monkeypatch.setattr(script, "tune", tune)
    teams = "--teams", "strong 1", "10", "10/channel /10"
    for _ in range(2):  # the second run replaces the rows
        run_main(script, monkeypatch, "tune", *teams, "--limits", "8", "20")
    count = "SELECT team, limit_usd, hour, COUNT(*) FROM swe_tuned GROUP BY 1, 2, 3"
    small = len(script.DIRECTORS)
    # A plain small team also has the informed heuristic.
    expected = [("10", b, h, small + 1) for b in (8, 20) for h in (1, 5, 15)]
    expected += [("10/channel /10", 8, 1, small)]
    expected += [("strong 1", b, h, small - 1) for b in (8, 20) for h in (1, 5, 15)]
    assert rows(script, count) == expected
    broadcast = (
        "SELECT * FROM swe_tuned WHERE team LIKE 's%' AND director = 'broadcast'"
    )
    assert rows(script, broadcast) == []


def test_a_stopped_tuning_keeps_the_finished_cases(script, monkeypatch):
    def tune(name, team, cases):
        if (20, 1) in cases:
            raise KeyboardInterrupt
        return {case: ({}, 0.1, 0.0) for case in cases}

    monkeypatch.setattr(script, "tune", tune)
    with pytest.raises(KeyboardInterrupt):
        run_main(script, monkeypatch, "tune", "--teams", "3")
    assert len(rows(script, "SELECT * FROM swe_tuned")) == 3


def test_the_best_heuristic_and_reference_come_from_the_table(script):
    write(script, dict(fixed=0.3, greedy=0.1, adaptive=0.2), "strong 1", (8, 1))
    write(script, dict(fixed=0.1, greedy=0.3, adaptive=0.2), "strong 1", (8, 5))
    write(script, dict(fixed=0.9, greedy=0.1, adaptive=0.2), "10", (8, 1))
    assert script.reference((8, 1)) == "fixed"
    assert script.reference((8, 5)) == "greedy"
    assert script.heuristic("strong 1", (8, 1)) == "adaptive"
    assert script.heuristic("strong 1", (8, 5)) == "greedy"
    assert script.heuristic("10", (8, 1)) == "adaptive"


def test_a_missing_row_is_named(script):
    write(script, dict(adaptive=0.2), "10", (8, 1))
    with pytest.raises(ValueError, match=r"greedy.*10.*\$8.*1"):
        script.heuristic("10", (8, 1))  # does not take the only one that is there
    with pytest.raises(ValueError, match=r"adaptive.*10.*\$50.*5"):
        script.load("adaptive", "10", (50, 5))


def test_an_edge_counts_only_if_both_sets_show_a_gain(script, monkeypatch, capsys):
    top = GRID["adaptive"]["stop"][-1], GRID["adaptive"]["jobs"][-1]
    setting = {**middle("adaptive"), "stop": top[0], "jobs": top[1], "retry": 0.8}
    write(script, dict(adaptive=0.2), "10", (8, 1), middle("adaptive"))
    write(script, dict(adaptive=0.2), "10", (8, 5), setting)
    played = []

    def run(name, table, project, team, seed, world):
        """`stop` helps on both sets, `jobs` hurts on the second, `retry` on both."""
        sign = -1 if played else 1
        played.append((len(table["stop"]), project.money.sum().item()))
        gain = 0.1 * (table["stop"] > top[0]) + 0.1 * sign * (table["jobs"] > top[1])
        noise = 0.01 * torch.randn(len(gain), len(project.money))
        objective = gain[:, None] - 0.1 * (table["retry"] > 0.9)[:, None] + noise
        return script.Result(*[objective] * len(script.Result._fields))

    monkeypatch.setattr(script, "run", run)
    how = "--teams", "10", "--directors", "adaptive", "--limits", "8"
    run_main(script, monkeypatch, "edges", *how, "--hours", "1", "5")
    # The second set is only for the steps that helped on the first one.
    assert [count for count, _ in played] == [4, 3]
    stored = rows(
        script, "SELECT hour, setting, value, step, gain, error FROM swe_edges"
    )
    keys = [row[1] for row in stored]
    assert sorted(keys) == ["jobs", "jobs", "retry", "stop", "stop"]
    assert {row[0] for row in stored} == {5}
    for _, key, value, step, gain, error in stored:
        assert step > value and 0 < error < 0.01
        assert gain == pytest.approx({"retry": -0.1}.get(key, gain), abs=0.01)
    *_, found, total = capsys.readouterr().out.splitlines()
    assert "stop" in found and "$8" in found and total.startswith("1 of 3 ")


def test_a_step_past_an_edge_is_played(script, monkeypatch):
    monkeypatch.setattr(script, "EDGE_PROJECTS", 16)
    write(script, dict(greedy=0.2), "3", (8, 5), {**middle("greedy"), "hours": 0.25})
    how = ["edges", *"--teams 3 --directors greedy --limits 8 --hours 5".split()]
    run_main(script, monkeypatch, *how)
    (row, *_) = rows(script, "SELECT setting, value, step, gain, error FROM swe_edges")
    assert row[:3] == ("hours", 0.25, 0.1) and row[3] != 0 and row[4] > 0
    # A new tuning that is not at an edge leaves no old row.
    write(script, dict(greedy=0.2), "3", (8, 5), middle("greedy"))
    run_main(script, monkeypatch, *how)
    assert rows(script, "SELECT * FROM swe_edges") == []


def test_each_case_can_take_the_setting_of_another_limit(script, monkeypatch):
    """With $8, the setting that starts no job is worse than the one of $20."""
    monkeypatch.setattr(script, "ROUNDS", ((2, 16),))
    good = {**middle("greedy"), "stop": 0.0}
    nothing = {**good, "stop": 1e6}
    for case, setting in (((8, 1), nothing), ((20, 1), good), ((20, 5), nothing)):
        write(script, dict(greedy=0.0), "3", case, setting)
    how = "share --teams 3 --directors greedy --limits 8 20 --hours 1".split()
    run_main(script, monkeypatch, *how)
    found = {case: script.tuned("greedy", "3", case) for case in ((8, 1), (20, 1))}
    assert [setting for setting, _ in found.values()] == [good, good]
    assert all(objective > 0 for _, objective in found.values())
    assert script.tuned("greedy", "3", (20, 5)) == (nothing, 0.0)  # another hour


def test_the_room_compares_with_the_fixed_workflow(script, monkeypatch, capsys):
    cases = ((0.5, 100), (1, 0.1))
    monkeypatch.setattr(script, "CASES", cases)
    monkeypatch.setattr(script, "PROJECTS", 16)
    for case in cases:
        for name in script.tuned_directors("10"):
            write(script, {name: 0.1}, "10", case, middle(script.grid_of(name)))
    script.room(SimpleNamespace(teams=["10"], limits=(0.5, 1), hours=(100, 0.1)))
    stored = rows(
        script,
        "SELECT director, limit_usd, dollars, objective, over_fixed, error"
        " FROM swe_room",
    )
    assert len(stored) == 2 * (len(script.DIRECTORS) + 1)  # and the informed one
    fixed = {limit: value for name, limit, _, value, *_ in stored if name == "fixed"}
    for name, limit, money, objective, gap, error in stored:
        assert money <= limit + 1e-4
        assert gap == pytest.approx(objective - fixed[limit], abs=1e-6)
        assert error == 0 if name == "fixed" else error >= 0
    means = capsys.readouterr().out.splitlines()[-2:]
    for name, line in zip(("adaptive", "informed"), means, strict=True):
        gaps = [100 * row[4] for row in stored if row[0] == name]
        assert name in line and f"{sum(gaps) / 2:.2f} ±" in line


def orders(*steps):
    """A policy that gives these items to worker 0, one after the other."""
    left = list(steps)

    def policy(view):
        item = torch.full_like(view.live[:, 0], ITEM[left.pop(0)])
        return item, torch.zeros_like(item)

    return policy


def watch(script, team, policy, runs=32, case=(1, 1)):
    habits = script.Habits(1, runs, int(team))
    play(
        *projects(script.seeded(0), runs, team, *case),
        policy,
        script.seeded(1),
        look=habits,
    )
    return habits


SHARES = ("jobs at the same time", "share of busy minutes", "effective workers")


def test_one_worker_counts_as_one(script):
    habits = watch(script, "1", orders((DRAFT, 0, 0), (WAIT, 0, 0), (DELIVER, 0, 0)))
    for name in SHARES:
        assert habits.measures()[name].tolist() == pytest.approx([1.0] * 32)


def test_a_team_that_shares_the_work_counts_as_many(script):
    def policy(view):
        free = view.job[:, :3] < 0
        worker = free.float().argmax(dim=1)
        # Worker i drafts module i. The first result ends the project.
        item = torch.where(free.any(dim=1), worker, ITEM[WAIT, 0, 0])
        ended = view.done_jobs.sum(dim=(1, 2)) > 0
        return item.masked_fill(ended, ITEM[DELIVER, 0, 0]), worker

    measures = watch(script, "10", policy).measures()
    assert measures["jobs at the same time"].tolist() == pytest.approx([3.0] * 32)
    assert measures["share of busy minutes"].tolist() == pytest.approx([0.3] * 32)
    assert measures["effective workers"].tolist() == pytest.approx([3.0] * 32)


def test_a_project_that_delivers_at_once_has_shares_of_0(script):
    measures = watch(script, "10", orders((DELIVER, 0, 0))).measures()
    assert all((measures[name] == 0).all() for name in SHARES)


def test_a_compact_has_no_place(script):
    steps = (DRAFT, 1, 0), (WAIT, 0, 0), (COMPACT, 0, 0), (DELIVER, 0, 0)
    jobs = watch(script, "1", orders(*steps)).jobs
    none = script.PLACES.index("none")
    assert jobs[:, COMPACT, none].sum() == 32 and jobs[:, COMPACT, :none].sum() == 0
    assert jobs[:, DRAFT].sum() == 32 and jobs.sum() == 64


class Chooser:
    """Drafts, and tests as much as possible: 20 jobs, 3 at the same time, so that there
    are free workers. A random one does each job, or the `best` tester of its tier."""

    def __init__(self, team, best):
        self.team, self.best = team, best
        self.rng = torch.Generator().manual_seed(2)

    def keep(self, rows):
        self.team = keep(self.team, rows)

    def __call__(self, view):
        t = tables(view.money.device)
        luck = torch.rand(view.items.shape, generator=self.rng)
        wish = luck + 1.0 * (t.job == UNIT) - 1.0 * (t.job == WAIT)
        useful = view.items & ((t.job == DRAFT) | (t.job == UNIT) | (t.job == WAIT))
        item = wish.masked_fill(~useful, -9).argmax(dim=1)
        full = (view.job >= 0).sum(dim=1) >= 3
        item = item.masked_fill(full, ITEM[WAIT, 0, 0])
        ended = view.done_jobs.sum(dim=(1, 2)) >= 20
        item = item.masked_fill(ended, ITEM[DELIVER, 0, 0])
        can = who(view, item)
        worker = (torch.rand(can.shape, generator=self.rng) + can).argmax(dim=1)
        find = self.team.find
        good = find[..., SIMPLE : SPEED + 1].mean(dim=2) - find[..., RIGHT]
        can &= view.tier == view.tier.gather(1, worker[:, None])
        first = good.masked_fill(~can, -torch.inf).argmax(dim=1)
        return item, torch.where(can.any(dim=1) & self.best, first, worker)


@pytest.mark.parametrize("best", [False, True])
def test_a_random_tester_has_quality_0(script, best):
    team = projects(script.seeded(0), 256, "10", 3, 1)[1]
    habits = watch(script, "10", Chooser(team, best), 256, (3, 1))
    for third in ("testers, first third", "testers, last third"):
        values = habits.measures()[third]
        values = values[~values.isnan()]
        mean, error = script.interval(values)
        assert len(values) > 100 and error < 0.03
        assert mean > 3 * error if best else abs(mean) < 1.5 * error


def write_heat(script, values):
    """`values` has the objective of all policies for each team, case and heat."""
    rows = [
        (str(seed), team, *case, heat, values(team, case, heat))
        for seed in script.SEEDS
        for team in script.TRAINED
        for case in script.CASES
        for heat in script.HEATS
    ]
    columns = ("policy", *COLUMNS[1:4], "heat", "objective")
    script.store("swe_heat", columns, rows, 5)


def test_the_tuning_projects_choose_the_heat_and_fable(script):
    def values(team, case, heat):
        return (0.5 if case == (8, 1) else 0.1) - 0.2 * heat

    write_heat(script, values)
    assert script.best_heat() == 0
    for case in ((8, 1), (8, 5)):
        write(script, dict(fixed=0.3, greedy=0.4, adaptive=0.2), "strong 1", case)
    assert script.fable((8, 1)) == ("rl", pytest.approx(0.5))
    assert script.fable((8, 5)) == ("greedy", 0.4)


def test_the_heat_needs_all_teams_and_cases(script, monkeypatch):
    write_heat(script, lambda team, case, heat: 0.1)
    monkeypatch.setattr(script, "TRAINED", (*script.TRAINED, "7"))
    with pytest.raises(ValueError, match="heat"):
        script.best_heat()


@pytest.fixture
def small(script, monkeypatch, tmp_path):
    """The script with few and cheap projects, and settings for all directors."""
    small = dict(LIMITS=(0.2, 0.4), HOURS=(5, 15), CHECKS=((0.2, 5), (0.4, 5)))
    small |= dict(TRAINED=("3", "10", "20", "strong 1"), PROJECTS=8, PLAYS=2)
    small |= dict(SCENES=("10/no messages", "10/failures"), CHECKED=4, COPIES=2)
    small |= dict(RUNS=tmp_path / "runs", CASES=tuple(product((0.2, 0.4), (5, 15))))
    small |= dict(make=partial(make, width=8, layers=1), ROUNDS=((4, 8),))
    for name, value in small.items():
        monkeypatch.setattr(script, name, value)
    for team in (*script.TRAINED, "10/no messages"):
        for case in script.CASES:
            for i, name in enumerate(script.directors(team)):
                setting = middle(name) | ({"stop": 0.0} if "stop" in GRID[name] else {})
                value = 0.1 + 0.01 * ((i + case[1]) % 4)
                write(script, {name: value}, team, case, setting)
    return script


TRAIN = "train", "--updates", "2", "--runs", "8", "--steps", "4"


def test_all_parts_from_the_training_to_the_chart(small, monkeypatch):
    for seed in ("0", "1"):
        run_main(small, monkeypatch, *TRAIN, "--seed", seed)
    teams = "--teams", *small.TRAINED
    run_main(small, monkeypatch, "heat", "compare", "gaps", "checks", "use", *teams)
    run_main(small, monkeypatch, "chart")

    seen = {row[0] for row in rows(small, "SELECT measure FROM swe_training")}
    assert {"idle 20 $0.4 15", "teacher hours strong 1 $0.2 5", "seconds"} <= seen
    policies = rows(small, "SELECT DISTINCT policy FROM swe_training")
    assert policies == [("0",), ("1",)]

    where = "director, team, limit_usd, hour"
    table = rows(
        small, f"SELECT {where}, score, dollars, hours, objective FROM swe_results"
    )
    # 5 and 7 directors with the mean of the seeds, and 2 cases of each check.
    assert len(table) == 4 * (3 * 7 + 6) + 2 * 2 * 7
    results = {row[:4]: row[4:] for row in table}
    chosen = {tuple(row[:2]): row[2] for row in rows(small, "SELECT * FROM swe_fable")}
    assert set(chosen) == set(small.CASES)

    def result(name, team, case):
        own = "10" if team == "10/failures" else team
        if name == "best heuristic":
            name = small.heuristic(own, case)
        if name == "best baseline":
            objective = {n: small.tuned(n, own, case)[1] for n in small.directors(own)}
            name = max(objective, key=objective.get)
        if name == "fable":
            name = chosen[case]
        return results[name, team, *case]

    gaps = rows(small, "SELECT * FROM swe_gaps")
    names = "score", "dollars", "hours", "objective"
    for name, team, limit, hour, other, there, other_hour, measure, gap, error in gaps:
        every = small.CHECKS if "/" in team else small.CASES
        limits = [limit] if limit != "all" else sorted({case[0] for case in every})
        pairs = [(b, hour, other_hour) for b in limits]
        if hour == "all":
            pairs = [(b, h, h) for b, h in every]
        expected = [
            result(name, team, (b, h))[names.index(measure)]
            - result(other, there, (b, k))[names.index(measure)]
            for b, h, k in pairs
        ]
        assert gap == pytest.approx(sum(expected) / len(expected), abs=1e-5)
        assert error >= 0
    kinds = {(row[0], row[1], row[4], row[5], row[6]) for row in gaps}
    assert {
        ("rl 1", "strong 1", "best heuristic", "strong 1", "all"),
        ("rl", "10", "rl", "3", 5),
        ("best baseline", "20", "fable", "strong 1", 15),
        ("fixed", "10/failures", "fixed", "10", 5),
        ("rl 0", "10/no messages", "best heuristic", "10/no messages", 5),
    } <= kinds
    speeds = "SELECT limit_usd FROM swe_gaps WHERE hour != other_hour AND team = '3'"
    assert {row[0] for row in rows(small, speeds)} == {0.2, 0.4, "all"}

    assert (
        rows(small, "SELECT * FROM swe_use WHERE value IS NULL OR error IS NULL") == []
    )
    jobs = rows(small, "SELECT DISTINCT director, team FROM swe_jobs")
    assert len(jobs) == 4 and {team for _, team in jobs} == {"10"}
    places = rows(small, "SELECT DISTINCT place FROM swe_jobs WHERE job = 'compact'")
    assert places == [("none",)]
    values = {row[0] for row in rows(small, "SELECT measure FROM swe_use")}
    assert {"value of the choice", "value of the other workers", *SHARES} <= values
    assert {"cut with three workers", "cut with a random worker"} <= values
    seen = {row[0] for row in rows(small, "SELECT measure FROM swe_training")}
    assert any(measure.startswith("cut 10 ") for measure in seen)

    bars = rows(small, "SELECT * FROM swe_chart WHERE director = 'fixed'")
    assert bars and len({row[5] for row in bars}) == 1  # one project
    for *_, begin, end, worker, job, _ in bars:
        assert 0 <= begin <= end and (worker is None) == (job == "integrate")


def test_a_training_that_learns_to_do_nothing_stops(small, monkeypatch):
    monkeypatch.setattr(small, "Settings", partial(small.Settings, only_critic=0))

    def nothing(net, team, cases, count, heat=1.0):
        return torch.ones(len(small.MEANS), len(cases), count)  # idle is 1

    monkeypatch.setattr(small, "on_tuning", nothing)
    small.policy_path(0).write_bytes(b"of an earlier training")
    with pytest.raises(RuntimeError, match=r"without a job.*team 3.*\$0.2"):
        run_main(small, monkeypatch, *TRAIN)
    assert rows(small, "SELECT * FROM swe_training WHERE step = 2")  # to find the cause
    assert not small.policy_path(0).exists()  # nothing later can use a bad policy
