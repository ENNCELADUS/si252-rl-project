"""The money cap, complete blocks and scoring of scripts/run_test.py, without calls."""

import importlib.util
from pathlib import Path

import pytest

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
        def __init__(self, *args):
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
        script.play("one", "p", "team", 0)
    assert script.spent() == script.team.MONEY
    monkeypatch.setattr(script, "CAP", 1.05)
    script.play("one", "p", "team", 0)
    with pytest.raises(SystemExit, match="before the cap"):
        script.play("one", "p", "team", 0)


def test_failed_runs_are_repeated_and_an_incomplete_block_stops(script, monkeypatch):
    jobs = [("p", "team", 1)]
    monkeypatch.setattr(script.team, "Run", fake_run(["failed", "submitted"]))
    script.play_all("block 1", jobs)
    script.play_all("block 1", jobs)  # nothing is left, so there is no new run
    monkeypatch.setattr(script.team, "Run", fake_run(["failed"] * 3))
    with pytest.raises(SystemExit, match="not complete"):
        script.play_all("block 2", jobs)


def test_only_finished_runs_get_a_score(script, monkeypatch, tmp_path):
    monkeypatch.setattr(script.team, "Run", fake_run(["failed", "submitted"]))
    script.play("one", "p", "team", 0)
    script.play("one", "p", "team", 0)
    (tmp_path / "p").mkdir()
    (tmp_path / "p/problem.json").touch()
    monkeypatch.setattr(script.scorer, "PROBLEMS", tmp_path)
    monkeypatch.setattr(script.scorer, "score", lambda problem, source: 40.0)
    monkeypatch.setattr("sys.argv", ["run_test.py", "score"])
    script.main()
    rows = script.connect().execute("SELECT end, score FROM run").fetchall()
    assert rows == [("failed", None), ("submitted", 40.0)]
