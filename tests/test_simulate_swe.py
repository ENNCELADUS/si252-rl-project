"""The tuning and the tables of scripts/simulate_swe.py, on a few small projects."""

import importlib.util
import json
import sqlite3
import sys
from contextlib import closing
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from cheap_teams.swe_directors import GRID, at_edge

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
    expected = [("10", b, h, small) for b in (8, 20) for h in (1, 5, 15)]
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


def test_edges_prints_the_settings_that_can_move(script, monkeypatch, capsys):
    top = GRID["adaptive"]["stop"][-1]
    setting = {**middle("adaptive"), "stop": top}
    assert at_edge("adaptive", setting) == ["stop"]
    write(script, dict(adaptive=0.2), "10", (8, 1), middle("adaptive"))
    write(script, dict(adaptive=0.2), "10", (8, 5), setting)
    how = "--teams", "10", "--directors", "adaptive", "--limits", "8"
    run_main(script, monkeypatch, "edges", *how, "--hours", "1", "5")
    *found, total = capsys.readouterr().out.splitlines()
    assert len(found) == 1 and total.startswith("1 ")
    for part in ("10", "adaptive", "$8", " 5 ", f"stop = {top}"):
        assert part in found[0]


def test_the_room_compares_with_the_fixed_workflow(script, monkeypatch, capsys):
    cases = ((0.5, 100), (1, 0.1))
    monkeypatch.setattr(script, "CASES", cases)
    monkeypatch.setattr(script, "PROJECTS", 16)
    for case in cases:
        for name in script.DIRECTORS:
            write(script, {name: 0.1}, "10", case, middle(name))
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
