"""The real world without models: a crew that answers at once."""

import json

import pytest
import torch

from cheap_teams import swe_real
from cheap_teams.swe_dag import (
    BUG,
    CLEAN,
    COMPACT,
    DELIVER,
    DRAFT,
    FIX,
    FRESH,
    FULL,
    INTEGRATE,
    ITEM,
    JOIN,
    MESSAGE,
    PREPARE,
    UNIT,
    WAIT,
    tables,
)
from cheap_teams.swe_directors import DIRECTORS
from cheap_teams.swe_ppo import Learned, load
from cheap_teams.swe_real import Done, RealWorld, Scale, project_of, read_plan, team_of

ROOT = swe_real.Path(__file__).resolve().parents[1]
SCALE = Scale(dollar=0.2, token=0.1, draft=0.12)


def row(name, *parents, files=None, difficulty="easy"):
    files = [f"{name}.py"] if files is None else files
    texts = {"task": "Do it.", "interface": "f()"}
    return (
        {"name": name, "files": files, "parents": [*parents]}
        | texts
        | {"difficulty": difficulty}
    )


def rows():
    last = [row(f"m{n}", "base", difficulty="hard") for n in range(6)]
    return [row("top", "m0", "m1"), *last, row("base")]


def plan_of(modules):
    return read_plan(json.dumps({"modules": modules}))


def test_a_plan_is_sorted_by_its_layers():
    plan = plan_of(rows())
    assert [plan[0].name, plan[-1].name] == ["base", "top"]
    assert [plan[u].name for u in plan[-1].parents] == ["m0", "m1"]
    assert plan[1].hard == 2


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda p: p[1].update(files=["base.py"]), "belongs to"),
        (lambda p: p[-1].update(parents=["top"]), "cycle"),
        (lambda p: p[0].update(parents=["m0", "m1", "m2", "m3"]), "more than 3"),
        (lambda p: p[0].update(parents=["other"]), "wrong parents"),
        (lambda p: p[0].update(files=["/app/x.py"]), "not a path"),
        (lambda p: p[0].update(files=["x/../base.py"]), "not a path"),
        (lambda p: p[0].update(files="ab"), "not a list"),
        (lambda p: p[0].update(task=None), "not a text"),
        (lambda p: p[0].update(files=[]), "needs files"),
        (lambda p: p[0].update(name="m0"), "same name"),
        (lambda p: p[0].pop("interface"), "wrong form"),
        (lambda p: p.pop(), "not 8 to 16"),
    ],
)
def test_a_wrong_plan_gets_a_message(change, message):
    modules = rows()
    change(modules)
    with pytest.raises(ValueError, match=message):
        plan_of(modules)


class Crew:
    """Each job ends one minute after the last one, with the next of `results`."""

    dollars = [0.01]

    def __init__(self, *results):
        self.results, self.jobs, self.shared, self.clock = [*results], [], [], 0.0
        self.waiting = []

    def order(self, worker, job, module, *state):
        self.jobs.append((worker, job, module, *state))
        self.waiting.append(worker)

    def next(self, guard):
        if not self.waiting:
            return None
        self.clock += 1
        result = self.results.pop(0) if self.results else "ok"
        post = {"verdict": result, "summary": "s", "text": "t"}
        cost = self.dollars[min(len(self.jobs), len(self.dollars)) - 1]
        return Done(self.waiting.pop(0), self.clock, result, post, cost, 50_000)

    def integrated(self, module, shared):
        self.shared.append(dict(shared))


def world(crew, money=8.0, workers=10):
    team = team_of(workers, SCALE)
    return RealWorld(project_of(plan_of(rows()), money, 5.0), team, crew, SCALE)


def order(world, job, module=0, slot=0, worker=0, message=(None, None)):
    item = torch.tensor([ITEM[job, module, slot]])
    assert bool(world.items()[0, item])
    chosen = torch.tensor([MESSAGE[message]])
    world.step(item, torch.tensor([worker]), chosen)


def test_a_module_goes_through_all_jobs():
    crew = Crew("draft 1", "bug", "draft 2", "check", "no_bug", "notes")
    w = world(crew)
    order(w, DRAFT)
    assert float(w.money) == pytest.approx(8 - 0.12 * 0.9)
    order(w, WAIT)
    # The real price: 0.01 dollars are 0.05 dollars of the simulation.
    assert float(w.money) == pytest.approx(7.95)
    assert float(w.context[0, 0]) == FRESH + 5000
    assert float(w.now) == 1 and w.patches == {(0, 0): "draft 1"}
    order(w, INTEGRATE)
    assert crew.shared == [{0: "draft 1"}]
    order(w, JOIN, worker=3)
    order(w, WAIT)
    view = w.view()
    assert int(view.verdicts[0, 0, 0, 3, BUG]) == 1
    order(w, FIX, message=(FULL, "newest 1"))
    _, job, _, others, mine, rest, posts, level, _ = crew.jobs[-1]
    assert (job, others, mine, rest, level) == (FIX, {}, "draft 1", [], FULL)
    assert posts[3]["verdict"] == "bug"
    order(w, WAIT)
    # The new version is a candidate. The shared project still has the old one.
    assert w.patches[0, 0] == "draft 2" and w.shared[0] == "draft 1" and not w.posts
    assert not bool(w.same[0, 0])
    order(w, PREPARE, worker=4)
    order(w, WAIT)
    order(w, UNIT, worker=5)
    assert crew.jobs[-1][-1] == "check"
    order(w, WAIT)
    assert int(w.view().verdicts[0, 0, 0, 5, CLEAN]) == 1
    order(w, COMPACT)
    order(w, WAIT)
    assert float(w.context[0, 0]) == FRESH or not bool(w.known[0, 0].any())
    order(w, DELIVER)
    assert bool(w.done) and not bool(w.cut)


def test_a_job_without_a_result_and_a_new_parent():
    crew = Crew(None, "child", "parent", None)
    w = world(crew)
    order(w, DRAFT, 1)
    order(w, WAIT)
    assert not bool(w.view().exists.any()) and int(w.failed_jobs[0, 0, DRAFT]) == 1
    order(w, DRAFT, 1)
    order(w, WAIT)
    order(w, DRAFT, 0, worker=1)
    order(w, WAIT)
    order(w, INTEGRATE, 0)
    assert bool(w.view().stale[0, 1, 0])
    order(w, UNIT, 1, worker=2)
    assert crew.jobs[-1][3] == {0: "parent"} and crew.jobs[-1][4] == "child"
    order(w, WAIT)
    assert not w.posts and int(w.failed_jobs[0, 2, UNIT]) == 1


def test_a_job_that_costs_more_than_expected_is_paid(monkeypatch):
    """The second job gives its rest back, but the debt of the first one stays."""
    crew = Crew()
    w = world(crew, 0.22)
    order(w, DRAFT, 0)
    order(w, DRAFT, 1, worker=1)
    for real in (0.04, 0.004):  # 0.20 and 0.02 dollars of the simulation
        crew.dollars = [real]
        order(w, WAIT)
        assert float(w.view().money) >= 0
    assert float(w.view().money) == pytest.approx(0, abs=1e-6)


def test_an_old_verdict_is_lost_and_the_guard_ends_the_run():
    crew = Crew("one", "two", "bug")
    w = world(crew)
    order(w, DRAFT)
    order(w, WAIT)
    order(w, INTEGRATE)
    order(w, DRAFT, 1, worker=1)
    order(w, UNIT, 0, worker=2)
    crew.waiting.remove(2)
    w.stale[0, 0, 0] = True  # only so that a fix is possible
    order(w, FIX, worker=0)
    crew.waiting = [1, 0, 2]
    crew.results = ["child", "two", "bug"]
    for _ in range(3):
        order(w, WAIT)
    assert not w.posts and int(w.view().verdicts.sum()) == 0
    order(w, DRAFT, 2)
    crew.waiting = []
    order(w, WAIT)
    assert bool(w.cut) and float(w.now) == swe_real.MINUTES


@pytest.mark.parametrize("tests", [True, False])
def test_the_script_measures_each_job(tests):
    crew = Crew(*["draft"] * 8, *["bug", "no_bug"] * 8)
    w, director = world(crew), swe_real.Script(tests)
    for _ in range(200):
        if bool(w.done):
            break
        w.step(*director(w.view()))
    assert bool(w.done)
    jobs = [job for _, job, *_ in crew.jobs]
    counts = [jobs.count(job) for job in (DRAFT, UNIT, JOIN, FIX)]
    assert counts == ([8, 8, 8, 4] if tests else [8, 0, 0, 0])


@pytest.mark.parametrize("seed", [0, 1, None])
def test_the_directors_of_the_simulation_finish_a_real_project(seed):
    if seed is None:
        names = ("tries", "bonus", "hold", "gate", "path", "scarce", "parallel", "stop")
        names += ("patience", "jobs", "retry", "hours", "spend", "finish")
        values = (0.0, 0.75, 0.0, 1e4, 0.0, 0.1, 2.0, 0.3, 0.0, 1.0, 0.8, 0.5, 1.0, 0.0)
        setting = zip(names, values, strict=True)
        director = DIRECTORS["greedy"]({k: torch.tensor([v]) for k, v in setting})
    else:
        net = load(ROOT / f"results/swe_policy_seed_{seed}.pt", torch.device("cpu"))
        director = Learned(net, seed=0)
    crew = Crew(*["no_bug"] * 2000)
    w, t = world(crew), tables(torch.device("cpu"))
    for _ in range(3000):
        if bool(w.done):
            break
        chosen = director(w.view())
        assert bool(w.items()[0, chosen[0]]), t.job[chosen[0]]
        w.step(*chosen)
    assert bool(w.done) and crew.shared


def test_the_script_measures_modules_of_the_whole_plan():
    crew = Crew(*["draft"] * 3)
    w, director = world(crew, workers=3), swe_real.Script(False)
    while not bool(w.done):
        w.step(*director(w.view()))
    # Worker, job and module of each order. The plan has 8 modules.
    assert [(job[0], job[2]) for job in crew.jobs] == [(0, 1), (1, 4), (2, 6)]
