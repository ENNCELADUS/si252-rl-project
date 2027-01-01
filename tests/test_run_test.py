"""The storage, the units and the score of scripts/run_test.py, without calls."""

import importlib.util
import json
from pathlib import Path

import pytest

from cheap_teams.team import FABLE, FLASH, HY4, MIMO

PATH = Path(__file__).parents[1] / "scripts/run_test.py"


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_test", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "DATABASE", tmp_path / "results.sqlite")
    return module


def fake(*ends, events=(), sources=("one", "two")):
    """Each run takes the next end. "crash" stops the program in the middle."""
    ends = [*ends]

    class Run:
        def __init__(self, logs):
            pass

        def go(self):
            end = ends.pop(0)
            if end == "crash":
                raise KeyError("crash")
            programs = [{"author": "a", "minute": 1, "source": s} for s in sources]
            result = {"end": end, "error": None, "money": 0.1, "wasted": 0.0}
            result |= {"minutes": 2.0, "calls": [], "programs": programs}
            return result | {"events": [dict(event) for event in events]}

    return Run


def test_a_crash_counts_its_highest_price(script):
    with pytest.raises(KeyError):
        script.store("pilot", "t", "rl", 0, 1.5, fake("crash"))
    script.store("pilot", "t", "rl", 0, 1.5, fake("submitted"))
    rows = script.query("SELECT end, money + wasted, most FROM run")
    assert rows == [("failed", 1.5, 1.5), ("submitted", 0.1, 1.5)]


def test_failed_runs_are_repeated(script):
    def start(run):
        return lambda *job: script.store(*job, 1, run)

    jobs = [("t", "rl", 0)]
    script.play_all("pilot", jobs, start(fake("failed", "submitted")), 1)
    script.play_all("pilot", jobs, start(fake()), 1)  # nothing is left
    with pytest.raises(SystemExit, match="not complete"):
        script.play_all("main", jobs, start(fake(*["failed"] * 3)), 1)


def test_the_units_come_from_the_calibration(script):
    def job(model, dollars, tokens, name="draft", ok=True):
        event = {"minute": 1, "kind": "job", "job": name, "model": model}
        return event | {"dollars": dollars, "tokens": tokens, "ok": ok}

    with pytest.raises(SystemExit, match="no drafts"):
        script.scale_of("pilot")
    events = [job(FLASH, 0.02, 40_000), job(FLASH, 0.04, 60_000)]
    events += [job(MIMO, 0.01, 60_000), job(HY4, 0.005, 80_000), job(FABLE, 0.6, 10)]
    events += [job(FLASH, 9, 9, ok=False), job(FLASH, 9, 9, "fix")]
    script.store("calibrate", "t", "small", 0, 1, fake("submitted", events=events))
    with script.connect() as database:  # MiMo cost two times its present price
        row = (1, "x", MIMO, 10**6, 0, 0, 0, 0, 1, "stop", 0.14, 0)
        database.execute(f"INSERT INTO call VALUES({','.join('?' * 12)})", row)
    script.store("pilot", "t", "rl", 0, 1, fake("submitted"))
    events = [job(FLASH, 9, 9)]  # too late for the pilot
    script.store("calibrate", "u", "small", 0, 1, fake("submitted", events=events))
    scale = script.scale_of("pilot")
    assert scale.dollar == pytest.approx(0.03 / 0.108)
    assert scale.token == pytest.approx(0.3)
    prices = {FLASH: 0.12, MIMO: 0.02, HY4: 0.02, FABLE: 2.4}
    assert scale.drafts == pytest.approx(prices)


def test_each_side_has_the_same_limit_and_the_plan_counts(script, monkeypatch):
    modules = [
        {"name": f"m{n}", "files": [f"{n}.py"], "task": "t", "interface": "i"}
        | {"parents": [], "difficulty": "easy"}
        for n in range(8)
    ]
    text = json.dumps({"modules": modules})
    with pytest.raises(SystemExit, match="no plan"):
        script.plan_of("t")
    script.store("plan", "t", "flash", 0, 1, fake("submitted", sources=("old", text)))
    drafts = {FLASH: 0.12, MIMO: 0.04, HY4: 0.02}
    scale = script.swe_real.Scale(0.2, 0.2, drafts)
    monkeypatch.setattr(script, "scale_of", lambda phase: scale)
    monkeypatch.setattr(script.deepswe, "load", lambda name: None)
    made = {}

    def keep(phase, task, side, repeat, most, make):
        made[side] = make(script.DATABASE.parent / side)
        return str(most)

    monkeypatch.setattr(script, "store", keep)
    assert {script.play("pilot", "t", side, 0) for side in script.SIDES} == {"1.6"}
    assert made["fable"].money == made["flash"].money == pytest.approx(1.6)
    for side in ("rl", "greedy"):
        world = made[side].world
        assert made[side].money == pytest.approx(1.5) and world.guard == 178
        assert float(world.money) == pytest.approx(7.5)
        item = made[side].director(world.view())[0]
        assert bool(world.items()[0, item])


def test_only_finished_runs_of_the_test_get_a_score(script, monkeypatch):
    for end, phase in (("failed", "pilot"), ("submitted", "pilot"), ("limit", "plan")):
        script.store(phase, "t", "rl", 0, 1, fake(end))
    script.store("pilot", "t", "flash", 0, 1, fake("limit", sources=()))

    def score(task, source):
        good = source == "two"
        return {"reward": int(good), "f2p": 1.0 if good else 0.5, "p2p": 1.0}

    monkeypatch.setattr(script.deepswe, "score", score)
    script.score(2)
    rows = script.query("SELECT end, solved, f2p FROM run ORDER BY id")
    assert rows == [
        ("failed", None, None),
        ("submitted", 1, 1),
        ("limit", None, None),
        ("limit", 0, 0),
    ]
    rows = script.query("SELECT number, f2p FROM program WHERE run = 2")
    assert rows == [(1, 0.5), (2, 1.0)]
