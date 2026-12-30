"""Runs on a real software task, with real containers and a fake provider."""

import json
import shutil
import subprocess

import pytest
from test_sandbox import works
from test_team import ESTIMATES, events, last_text, plan, post, tool
from test_team import provider as provider  # a fixture

from cheap_teams import deepswe, team
from cheap_teams.lead import FULL, PREPARE, REST, TEST, WRITE

TASK = "wasmi-trap-coredumps"


def ready() -> bool:
    if not (works() and shutil.which("pi") and shutil.which("docker")):
        return False
    if not (deepswe.TASKS / TASK).is_dir():
        return False
    command = ["docker", "image", "inspect", deepswe.load(TASK).image]
    return subprocess.run(command, capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not ready(), reason="needs pi, Docker and the task")


def bash(command):
    return tool("bash", command=command)


SAVE = tool("save", file="project")
MAKE = bash("echo one > new.txt && echo two >> README.md")


@pytest.fixture
def box():
    box = deepswe.Container(deepswe.load(TASK).image)
    yield box
    box.close()


def start(tmp_path, side="solo", *steps):
    task, extra = deepswe.load(TASK), {}
    if side in team.TEAMS:
        extra = {"controller": plan(*steps), "estimates": ESTIMATES}
    return deepswe.Run(task, side, tmp_path / side, **extra).go()


@pytest.fixture
def made(monkeypatch):
    """The containers of a test. After it, none of them runs."""
    names = []

    class Container(deepswe.Container):
        def __init__(self, image):
            super().__init__(image)
            names.append(self.id)

    monkeypatch.setattr(deepswe, "Container", Container)
    yield names
    command = ["docker", "ps", "--quiet", "--no-trunc"]
    listing = subprocess.run(command, capture_output=True, text=True).stdout
    assert names and not set(names) & set(listing.split())


def test_a_model_alone_saves_a_patch_of_all_changes(provider, tmp_path, made):
    script, seen = provider
    commit = "git checkout -qb x && git add -A && git -c user.name=a -c user.email=a"
    for side, model in team.ALONE.items():
        script[model] = [MAKE, bash(f"{commit} commit -qm x; echo 3 > late.txt")]
        script[model] += [SAVE, post()]
        result = start(tmp_path, side)
        assert (result["end"], result["error"]) == ("submitted", None)
        body = seen[-1][2]
        assert "provider" in body or model != team.LEAD_MODEL
        if model == team.PRO:
            assert body["reasoning_effort"] == "high" and "provider" not in body
        patch = result["programs"][-1]["source"]
        # With a commit or without one, and only the files that the model changed.
        files = ["README.md", "late.txt", "new.txt"]
        assert [x.split(" b/")[1] for x in patch.split("\n") if "diff --" in x] == files
    for _, _, body in seen:
        names = sorted(t.get("function", t)["name"] for t in body["tools"])
        assert names == ["bash", "post", "save"]


def test_a_team_with_all_jobs(provider, tmp_path, made):
    script, seen = provider
    fix = bash("echo fixed > new.txt")
    script[team.LEAD_MODEL] = [MAKE, SAVE, post(), fix, SAVE, post()]
    look = bash("cat /team/check.sh /team/map.md new.txt; git show --stat HEAD")
    bug = post("bug", input="cat new.txt", expected="fixed", actual="one")
    script[team.KIMI] = [
        [bash("echo 'echo ok' > /work/check.sh"), tool("save", file="check.sh")],
        post(),
        look,
        bug,
        post("no_bug"),
    ]
    script[team.WORKERS["gemma"]] = [
        bash("echo list > /work/checklist.md; echo places > /work/map.md"),
        [tool("save", file="/work/checklist.md"), tool("save", file="map.md")],
        post(),
        bash("echo bad > README.md"),
        post("no_bug"),  # refused, because it changed the project
        post("no_bug"),
        post("no_bug"),
    ]
    steps = [(WRITE, PREPARE, PREPARE), (REST, TEST, TEST), (FULL, REST, REST)]
    result = start(tmp_path, "rl", *steps, (REST, TEST, TEST))
    assert (result["end"], result["error"]) == ("submitted", None)
    assert ["+one" in p["source"] for p in result["programs"]] == [True, False]
    jobs = events(result, "job")
    assert [j["post"]["verdict"] for j in jobs[3:5]] == ["no_bug", "bug"]
    assert "changed files" in jobs[3]["refused"]
    state = [e["state"] for e in events(result, "decision")]
    assert state[1]["slow"] and state[1]["inputs"]
    assert state[2]["bug"] == [0, 0, 1] and state[2]["no_bug"] == [0, 1, 0]
    # The rule sees the share that is left, in the units of the olympiad runs.
    calls = 80 - len(seen) / 8
    assert state[-1]["calls_left"] == pytest.approx(calls)
    kimi = [b for _, _, b in seen if b["model"] == team.KIMI]
    assert all(b["chat_template_kwargs"] == {"thinking": True} for b in kimi)
    assert not any("reasoning" in b or "provider" in b for b in kimi)
    shown = last_text(kimi[3])
    assert all(x in shown for x in ("echo ok", "places", "one", "README.md"))


def test_the_limits_are_larger_than_in_an_olympiad_run(tmp_path):
    run = deepswe.Run(deepswe.load(TASK), "solo", tmp_path / "x")
    assert (run.money, run.minutes, run.turns) == (2.0, 180, 640)


def test_commands_have_limits(box):
    assert box.run("exit 3", 5).startswith("[exit code 3]")
    assert box.run("echo a; sleep 9", 1).startswith("[stopped after 1 seconds]\na")
    text = box.run("yes | head -c 50000; echo end", 20)
    assert len(text) < deepswe.OUTPUT + 100 and text.endswith("end\n")
    assert "exit code 0" not in box.run("curl -sm 3 https://1.1.1.1", 9)


def test_mistakes_when_saving_get_a_message(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [
        SAVE,
        tool("save", file="none.md"),
        [bash("head -c 3000000 /dev/zero | tr '\\0' a > big.txt"), SAVE],
        [bash("rm big.txt; printf '\\xff\\n' > odd.txt"), SAVE],
        [bash("rm odd.txt; echo 1 > good.txt"), SAVE, post()],
    ]
    result = start(tmp_path)
    assert result["end"] == "submitted" and len(result["programs"]) == 1
    texts = [json.dumps(body["messages"][-1]) for _, _, body in seen]
    for text, part in zip(
        texts[1:], ("no change", "no file", "too large", "not UTF-8"), strict=True
    ):
        assert part in text


def test_the_official_score():
    solution = (deepswe.TASKS / TASK / "solution/solution.patch").read_text()
    assert deepswe.score(TASK, solution)["reward"] == 1
    assert deepswe.score(TASK, "")["reward"] == 0


def test_a_program_that_never_ends_gets_no_points(monkeypatch):
    monkeypatch.setattr(deepswe, "SCORE_SECONDS", 1)
    result = deepswe.score(TASK, "")
    assert (result["reward"], result["stopped"]) == (0, 1)
