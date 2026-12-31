"""The money cap, complete blocks and scoring of scripts/run_test.py, without calls."""

import importlib.util
from pathlib import Path

import pytest

from cheap_teams.lead import allowed

PATH = Path(__file__).parents[1] / "scripts/run_test.py"
PROGRAM = {"author": "lead", "source": "code"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_test", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "DATABASE", tmp_path / "results.sqlite")
    monkeypatch.setattr(module, "load", lambda problem: None)
    return module


def fake_run(ends, money=0.1):
    """Each run takes the next end. "crash" stops the runner in the middle."""

    class Run:
        def __init__(self, *args, **director):
            pass

        def go(self):
            end = ends.pop(0)
            if end == "crash":
                raise KeyError("crash")
            result = {"end": end, "error": None, "money": money, "wasted": 0.0}
            result |= {"minutes": 1.0, "calls": [], "events": []}
            return result | {"programs": [dict(PROGRAM)]}

    return Run


def test_a_crash_counts_its_highest_price_and_the_cap_holds(script, monkeypatch):
    monkeypatch.setattr(script.team, "Run", fake_run(["crash", "submitted"]))
    with pytest.raises(KeyError):
        script.play("one", "p", "solo", 0)
    assert script.spent() == script.team.MONEY
    monkeypatch.setattr(script, "CAP", 1.05)
    script.play("one", "p", "solo", 0)
    with pytest.raises(SystemExit, match="before the cap"):
        script.play("one", "p", "solo", 0)


def test_failed_runs_are_repeated_and_an_incomplete_block_stops(script, monkeypatch):
    jobs = [("p", "solo", 1)]
    monkeypatch.setattr(script.team, "Run", fake_run(["failed", "submitted"]))
    script.play_all("block 1", jobs)
    script.play_all("block 1", jobs)  # nothing is left, so there is no new run
    monkeypatch.setattr(script.team, "Run", fake_run(["failed"] * 3))
    with pytest.raises(SystemExit, match="not complete"):
        script.play_all("block 2", jobs)


def test_gpt_runs_only_once_for_each_problem(script, monkeypatch):
    """Its calls are expensive, so a failed run is not repeated either."""
    names, played = [f"p{n}" for n in range(20)], []
    monkeypatch.setattr(script, "problems", lambda role: names)
    monkeypatch.setattr("sys.argv", ["run_test.py", "blocks"])

    def play(phase, problem, side, repeat):
        end = "failed" if (problem, side) == ("p0", "gpt") else "submitted"
        with script.connect() as database:
            database.execute(
                "INSERT INTO run VALUES(NULL,?,?,?,?,'',?,NULL,0.1,0,1,NULL)",
                (phase, problem, side, repeat, end),
            )
        played.append((problem, side))

    monkeypatch.setattr(script, "play", play)
    script.main()
    script.main()  # a new start does not repeat it
    for side in script.MAIN_SIDES:
        runs = 1 if side == "gpt" else script.BLOCKS
        assert all(played.count((name, side)) == runs for name in names)


def test_each_side_gets_its_director(script, monkeypatch, tmp_path):
    """The stored rule and the routine must know the actions of the real runner."""
    real, runs = script.team.Run, {}

    class Run(fake_run(["submitted"] * len(script.SIDES))):
        def __init__(self, problem, side, logs, **director):
            runs[side] = director

    monkeypatch.setattr(script.team, "Run", Run)
    for side in script.SIDES:
        script.play("one", "p", side, 0)
    assert runs["gpt"] == runs["solo"] == {}
    for side in ("fixed", "lead", "rl"):
        run = real(None, side, tmp_path / side, **runs[side])
        view = run.view()
        for director in (run.controller, run.rule):
            assert allowed(view)[0, director(view)[0]]
    assert runs["fixed"]["controller"] == runs["lead"]["controller"]
    assert runs["rl"]["controller"] == runs["rl"]["rule"]


def test_only_finished_runs_get_a_score(script, monkeypatch, tmp_path):
    monkeypatch.setattr(script.team, "Run", fake_run(["failed", "submitted"]))
    script.play("one", "p", "solo", 0)
    script.play("one", "p", "solo", 0)
    (tmp_path / "p").mkdir()
    (tmp_path / "p/problem.json").touch()
    monkeypatch.setattr(script.scorer, "PROBLEMS", tmp_path)
    monkeypatch.setattr(script.scorer, "score", lambda problem, source: 40.0)
    monkeypatch.setattr("sys.argv", ["run_test.py", "score"])
    script.main()
    rows = script.connect().execute("SELECT end, score FROM run").fetchall()
    assert rows == [("failed", None), ("submitted", 40.0)]


def test_the_pilot_of_software_tasks_stops_before_its_own_cap(
    script, monkeypatch, tmp_path
):
    """Its runs can cost four times more, and all sides play once on each task."""
    played = []

    class Run(fake_run(["submitted"] * 20, money=0.6)):
        scale = script.deepswe.Run.scale

        def __init__(self, task, side, logs, **director):
            played.append((task, side))

    monkeypatch.setattr(script.deepswe, "Run", Run)
    monkeypatch.setattr(script.deepswe, "load", lambda name: name)
    (tmp_path / "data").mkdir()
    rows = "".join(f"t{n},pilot,go\n" for n in range(4)) + "m,main,go\n"
    (tmp_path / "data/deepswe_tasks.csv").write_text("task,role,language\n" + rows)
    (tmp_path / "results").symlink_to(script.ROOT / "results")
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["run_test.py", "deepswe", "--role", "pilot"])
    with pytest.raises(SystemExit, match="cap of deepswe pilot"):
        script.main()
    assert script.spent("deepswe pilot") <= 10 and len(set(played)) == len(played)
    assert played[-1][1] == "pro" and ("m", "solo") not in played
    monkeypatch.setitem(script.DEEPSWE_CAPS, "pilot", 20.0)
    script.main()  # goes on where it stopped
    sides = ("solo", "pro", "gpt", "rl")
    assert sorted(played) == sorted((f"t{n}", s) for n in range(4) for s in sides)
    # Another role plays one of these tasks again, with one side.
    options = ["--role", "wave 2", "--side", "rl", "--problem", "t1"]
    monkeypatch.setattr("sys.argv", ["run_test.py", "deepswe", *options])
    script.main()
    query = "SELECT problem, side FROM run WHERE phase = 'deepswe wave 2'"
    assert script.connect().execute(query).fetchall() == [("t1", "rl")]
