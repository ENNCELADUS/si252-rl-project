"""The storage, the units and the score of scripts/run_test.py, without calls."""

import importlib.util
import json
from pathlib import Path

import pytest
from test_swe_real import Crew, world

from cheap_teams.swe_dag import DRAFT, UNIT
from cheap_teams.team import FLASH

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


def test_gpt_plays_a_task_only_once(script, monkeypatch):
    def start(*job):
        return script.store(*job, 1, fake("failed"))

    script.play_all("main", [("t", "gpt", 0)], start, 1)
    script.play_all("main", [("t", "gpt", 0)], start, 1)
    assert len(script.query("SELECT id FROM run")) == 1
    asked = []
    monkeypatch.setattr(script, "play_all", lambda phase, jobs, *_: asked.extend(jobs))
    monkeypatch.setattr(script, "tasks_of", lambda role: ["t"])
    command = ["x", "play", "--role", "main", "--repeats", "3"]
    monkeypatch.setattr(script.argparse._sys, "argv", command)
    fits = []  # the real one changes the simulator of the whole process
    monkeypatch.setattr(script.swe_pilot, "fit", lambda: fits.append(True))
    script.main()
    assert fits == [True]
    sides = [side for _, side, _ in asked]
    assert sides.count("gpt") == 1 and sides.count("rl") == sides.count("flash") == 3


def test_the_units_come_from_the_calibration(script):
    def job(dollars, tokens, name="draft", ok=True, model=FLASH):
        event = {"minute": 1, "kind": "job", "job": name, "model": model}
        return event | {"dollars": dollars, "tokens": tokens, "ok": ok}

    script.store("pilot", "t", "rl", 0, 1, fake("failed"))  # it changes nothing
    with pytest.raises(SystemExit, match="no drafts"):
        script.scale_of("pilot")
    events = [job(0.02, 40_000), job(0.04, 80_000), job(9, 9, model="old")]
    events += [job(9, 9, ok=False), job(9, 9, "fix")]
    script.store("calibrate", "t", "team", 0, 1, fake("submitted", events=events))
    script.store("pilot", "t", "rl", 0, 1, fake("submitted"))
    events = [job(9, 9)]  # too late for the pilot
    script.store("calibrate", "u", "team", 0, 1, fake("submitted", events=events))
    scale = script.scale_of("pilot")
    assert scale == pytest.approx((0.03 / 0.108, 0.3, 0.12))


def test_each_side_has_the_same_limit_and_the_plan_counts(script, monkeypatch):
    modules = [
        {"name": f"m{n}", "files": [f"{n}.py"], "task": "t", "interface": "i"}
        | {"parents": [], "difficulty": "easy"}
        for n in range(8)
    ]
    text = json.dumps({"modules": modules})
    with pytest.raises(SystemExit, match="no plan"):
        script.plan_of("t")
    script.store("plan", "t", "flash", 0, 1, fake("submitted"))
    script.store("plan", "t", "flash", 1, 1, fake("submitted", sources=("old", text)))
    scale = script.swe_real.Scale(0.2, 0.2, 0.12)
    monkeypatch.setattr(script, "scale_of", lambda phase: scale)
    monkeypatch.setattr(script.deepswe, "load", lambda name: None)
    made = {}

    def keep(phase, task, side, repeat, most, make):
        made[side] = make(script.DATABASE.parent / side)
        return str(most)

    monkeypatch.setattr(script, "store", keep)
    assert {
        script.play("pilot", "t", side, 0) for side in (*script.SIDES, "fixed")
    } == {"1.6"}
    assert made["gpt"].money == made["flash"].money == pytest.approx(1.6)
    for side in script.TEAMS:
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
    script.score(2, only_final=True)
    rows = script.query("SELECT number, f2p FROM program WHERE run = 2")
    assert rows == [(1, None), (2, 1.0)]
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


def test_the_workflow_finishes_each_module(script):
    crew = Crew("draft", *["no_bug", "draft"] * 20)
    w, director = world(crew, workers=3), script.director_of("fixed", 0)
    while not bool(w.done):
        w.step(*director(w.view()))
    assert not bool(w.cut) and len(crew.shared[-1]) == 8
    assert sorted(job for _, job, *_ in crew.jobs) == [DRAFT] * 8 + [UNIT] * 8
