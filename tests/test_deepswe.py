"""Real containers of one software task, and a whole team with a fake provider."""

import json
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from test_sandbox import works
from test_team import bash, last_text, post, tool
from test_team import provider as provider  # a fixture

from cheap_teams import deepswe, swe_real, team
from cheap_teams.swe_dag import (
    COMPACT,
    DELIVER,
    DRAFT,
    FIX,
    FULL,
    INTEGRATE,
    ITEM,
    JOIN,
    MESSAGE,
    PREPARE,
    UNIT,
    WAIT,
)
from cheap_teams.team import FLASH

TASK = "helm-array-merge-strategies"
QUICK = "dynamodb-toolbox-lazy-recursive-schemas"  # its tests take seconds


def ready() -> bool:
    if not (works() and shutil.which("pi") and shutil.which("docker")):
        return False
    if not (deepswe.TASKS / TASK).is_dir():
        return False
    command = ["docker", "image", "inspect", deepswe.load(TASK).image]
    return subprocess.run(command, capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not ready(), reason="needs pi, Docker and the task")


@pytest.fixture
def box():
    box = deepswe.Workspace(deepswe.load(TASK))
    yield box
    box.close()


def test_commands_have_limits(box):
    assert box.run("exit 3", 5).startswith("[exit code 3]")
    assert box.run("echo a; sleep 9", 1).startswith("[stopped after 1 seconds]\na")
    text = box.run("yes | head -c 50000; echo end", 20)
    assert len(text) < deepswe.OUTPUT + 100 and text.endswith("end\n")
    assert "exit code 0" not in box.run("curl -sm 3 https://1.1.1.1", 9)


def test_patches_of_modules_fit_together(box):
    box.run("echo one > a.txt; echo two >> README.md; git add -A", 9)
    box.run("git -c user.name=a -c user.email=a commit -qm x; echo 3 > 'b c.txt'", 9)
    now = box.snapshot()
    assert box.changed(box.original, now) == ["README.md", "a.txt", "b c.txt"]
    one, two = box.patch(["a.txt"], now), box.patch(["README.md", "b c.txt"], now)
    assert "+one" in one and "README" not in one
    other = deepswe.Workspace(box.task, [one, two])
    try:
        assert other.changed(now, other.begins) == []
        assert other.same()
        other.run("echo new > test.txt", 9)
        assert other.same()  # new files are allowed
        other.run("echo bad > README.md", 9)
        assert not other.same()
        other.reset()
        assert other.same() and "+one" in other.patch(["a.txt"], other.snapshot())
    finally:
        other.close()


def test_a_bad_change_gets_a_message(box):
    box.run("head -c 3000000 /dev/zero | tr '\\0' a > big.txt", 20)
    with pytest.raises(ValueError, match="too large"):
        box.patch(["big.txt"], box.snapshot())
    box.run("rm big.txt; printf '\\xff\\n' > odd.txt", 9)
    with pytest.raises(ValueError, match="not UTF-8"):
        box.patch(["odd.txt"], box.snapshot())


def test_the_official_score(monkeypatch):
    solution = (deepswe.TASKS / QUICK / "solution/solution.patch").read_text()
    with ThreadPoolExecutor() as pool:
        right, empty = pool.map(lambda p: deepswe.score(QUICK, p), (solution, ""))
    assert (right["reward"], empty["reward"]) == (1, 0)
    # A program that never ends gets no points.
    monkeypatch.setattr(deepswe, "SCORE_SECONDS", 1)
    result = deepswe.score(QUICK, "")
    assert (result["reward"], result["stopped"]) == (0, 1)


def test_the_gate_lets_only_some_commands_run():
    gate = deepswe.Gate(most=2, free_mb=0)
    assert gate.enter() < 0.1 and gate.enter() < 0.1
    waited = []
    thread = threading.Thread(target=lambda: waited.append(gate.enter()))
    thread.start()
    thread.join(0.3)
    assert not waited
    gate.leave()
    thread.join(5)
    assert waited[0] >= 0.25


# A whole team


def module(n, *parents):
    return {
        "name": f"m{n}",
        "files": [f"m{n}.txt"],
        "task": f"Write m{n}.",
        "interface": f"The file m{n}.txt.",
        "parents": [f"m{p}" for p in parents],
        "difficulty": "easy",
    }


PLAN = {"modules": [module(0), *(module(n, 0) for n in range(1, 8))]}


def test_a_model_writes_the_plan(provider, tmp_path):
    script, seen = provider
    bad = json.dumps({"modules": PLAN["modules"][:3]})
    make = "cat > /work/plan.json <<'E'\n{}\nE"
    script[FLASH] = [tool("save"), bash(make.format(bad)), tool("save")]
    script[FLASH] += [bash(make.format(json.dumps(PLAN))), tool("save"), post()]
    run = swe_real.Planning(deepswe.load(TASK), "flash", FLASH, tmp_path / "log", 1.0)
    result = run.go()
    assert (result["end"], result["error"]) == ("submitted", None)
    assert len(swe_real.read_plan(result["programs"][-1]["source"])) == 8
    assert "no file" in last_text(seen[1][2]) and "3 modules" in last_text(seen[3][2])


NOTHING = (*torch.zeros((2, 1)).long(), None)
SCALE = swe_real.Scale(0.1, 0.1, 0.12)


def director(*orders):
    """One job at a time, so that the answers of the provider have a fixed order."""
    left = [*orders, (DELIVER, 0, 0, None)]

    def choose(view):
        if (view.job[0] >= 0).any():
            return torch.tensor([ITEM[WAIT, 0, 0]]), *NOTHING
        job, m, worker, message = left.pop(0)
        item, message = ITEM[job, m, 0], MESSAGE[message or (None, None)]
        assert view.items[0, item], (job, m)
        item, message = torch.tensor([item]), torch.tensor([message])
        return item, torch.tensor([worker]), message, None

    return choose


def crew(tmp_path, choose, **extra):
    plan = swe_real.read_plan(json.dumps(PLAN))
    args = (deepswe.load(TASK), "x", tmp_path / "log", 0.8, plan, choose, SCALE)
    return swe_real.Crew(*args, **extra)


def test_a_team_with_all_jobs(provider, tmp_path):
    script, seen = provider
    save = tool("save")
    bug = post("bug", input="cat m0.txt", expected="two", actual="one")
    script[FLASH] = [
        bash("echo one > m0.txt; echo x > forgotten.txt; echo y > m1.txt"),
        save,  # refused, because m1.txt belongs to another module
        bash("rm m1.txt"),
        [save, post()],
        # the tests of worker 2
        bash("echo 'echo ok' > /work/check.sh"),
        [save, post()],
        bash("bash /team/check.sh; echo bad > m0.txt"),
        bug,  # refused, because it changed the project
        post("bug"),  # refused, because it has no proof
        bug,
        # the integration test of worker 1
        bash("cat m0.txt"),
        post("no_bug"),
        # worker 0 again
        bash("cat m0.txt; echo two > m0.txt"),
        [save, post()],
        post(text="Build it with make."),
        [bash("cat m0.txt forgotten.txt; echo three > m3.txt"), save, post()],
    ]
    team = crew(
        tmp_path,
        director(
            (DRAFT, 0, 0, None),
            (PREPARE, 0, 2, None),
            (UNIT, 0, 2, None),
            (INTEGRATE, 0, 0, None),
            (JOIN, 0, 1, None),
            (FIX, 0, 0, (FULL, "all")),
            (INTEGRATE, 0, 0, None),
            (COMPACT, 0, 0, None),
            (DRAFT, 3, 0, None),
            (INTEGRATE, 3, 0, None),
        ),
        paid=0.1,
    )
    result = team.go()
    assert (result["end"], result["error"]) == ("submitted", None)
    last = result["programs"][-1]["source"]
    added = re.findall(r"^\+(\w+)$", last, re.M)
    assert sorted(added) == ["three", "two", "x"]
    assert team.claimed == {"forgotten.txt": 0}
    jobs = [e for e in result["events"] if e["kind"] == "job"]
    assert [j["job"] for j in jobs] == ["draft", "prepare", "unit test"] + [
        "integration test",
        "fix",
        "compact",
        "draft",
    ]
    assert all(j["ok"] and not j["error"] for j in jobs)
    assert jobs[2]["verdict"] == "bug" and jobs[3]["verdict"] == "no_bug"
    flash = [body for *_, body in seen]
    assert "belong to other modules: m1.txt (m1)" in last_text(flash[2])
    first = last_text(flash[0])
    assert "## m7" in first and "turns]" in last_text(flash[1])
    fix = last_text(flash[12])
    assert "expected:\\ntwo" in fix and "My idea." in fix and "## m7" not in fix
    assert "one" in last_text(flash[13])
    # After the compact, a new history starts with the plan and the notes.
    again = flash[15]["messages"]
    assert len(again) == 2 and "Build it with make." in last_text(flash[15])
    assert "## m7" in last_text(flash[15])
    assert "ok" in last_text(flash[7]) and "changed files" in last_text(flash[8])
    assert "bug needs" in last_text(flash[9])
    assert "one" in last_text(flash[11])
    spent = sum(call["cost"] for call in result["calls"])
    assert result["money"] == pytest.approx(spent)
    # The director sees the real price in its own units.
    left = float(team.world.money)
    assert left == pytest.approx((0.7 - spent) / 0.1, rel=1e-4)


def test_an_unfinished_job_is_lost_at_the_end(provider, tmp_path):
    script, _ = provider
    script[FLASH] = [bash("sleep 60")]

    def choose(view):
        job = DELIVER if (view.job[0] >= 0).any() else DRAFT
        return torch.tensor([ITEM[job, 0, 0]]), *NOTHING

    result = crew(tmp_path, choose).go()
    assert result["end"] == "submitted" and not result["programs"]
    assert result["minutes"] < 0.9


@pytest.mark.parametrize("error", [401, 503])
def test_a_wrong_key_or_a_dead_service_stops_the_team(
    provider, tmp_path, monkeypatch, error
):
    monkeypatch.setattr(team, "RETRY", {"maxRetries": 0})
    script, _ = provider
    script[FLASH] = [error]
    result = crew(tmp_path, swe_real.Script(False), models=(FLASH,)).go()
    assert result["end"] == "failed" and str(error) in result["error"]
