"""The runner of team.py for the software tasks of DeepSWE 1.1, and the official score.

Each agent has its own container without network, from the image of the task. The
project is in /app. A saved program is a patch: all changes since the start.
"""

import json
import os
import re
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path
from typing import NamedTuple

import numpy as np

from cheap_teams import arena, team
from cheap_teams.lead import FULL, GEMMA, LEAD, QWEN, READ, SHORT, TEST, WRITE

TASKS = Path(__file__).resolve().parents[2] / "data/deepswe/tasks"
MEMORY, CPUS = "4g", "2"  # of each container, for the agents and for the score
SECONDS, OUTPUT = 180, 10_000  # limits of one command
SCORE_SECONDS = 1800  # the official limit
PATCH_BYTES = 2_000_000
# The state of /app as a Git tree, without a change of the index of the agent.
SNAPSHOT = """cd /app && export GIT_INDEX_FILE=$(mktemp -u) && git read-tree {base} \
&& git add -A && git write-tree && rm -f $GIT_INDEX_FILE"""
# All changes as a patch. Some images have files that differ from the commit. They are
# not changes of the agent, so the patch has only files that changed since the start.
PATCH = """set -o pipefail; cd /app && export GIT_LITERAL_PATHSPECS=1 \
&& git diff --name-only --no-renames -z {start} {now} | xargs -0 -r \
git diff --binary --no-renames --no-ext-diff --no-color {base} {now} --"""

RULES = """\
You change one open-source software project. The task says what your change must do. \
The result is judged later with hidden tests. They check the behavior that the task \
describes, and that the old behavior still works. The result counts only if all of \
them pass. Nobody ever sees that result before the end. Nobody tests the project for \
you. A good test runs the old tests of the parts that change, and checks each \
requirement of the task with new tests, also the special cases. If a test fails, \
decide from the task if the test or the project is wrong.

The project is in /app, a Git repository. /work is a folder for your own files. Work \
with bash, as root, in a container without internet. Each command starts in /app and \
stops after 180 seconds. Only 10,000 characters of its output are shown, so read \
long files in parts. Change files with commands, for example with a short Python \
script. Do several things in one command, to save turns.

save stores your work. With the name project, it stores all your changes in /app, \
also new files, with or without a commit. So keep build products and temporary files \
out of /app. With another name, it stores that file from /work. save does not test \
anything. The result that is judged is the last project that was saved. post ends \
your work.

The number of your turns, the money and the time are limited. If one answer gets too \
long, it is cut off, and your thoughts in it are lost.
"""
SOLO_RULES = """
You work alone. Save the project when a first version works, and again after each \
improvement. post submits the last saved project and ends everything. In post, set \
verdict to none. You have at most {turns} turns.
"""
TEAM_RULES = """
You work in a team of three language models. You get one job at a time. Do only this \
job, and end it with post. In post, summary is one or two sentences, and text has \
the details that help the others. Set verdict only in a test job: bug, if you ran \
something that shows that the project does not do what the task says, or that old \
behavior is broken. Then fill the fields: input is the commands or the test code, \
expected is the right result, and actual is the result that you got. Explain in text \
why the expected result follows from the task. Use no_bug if you tested it well and \
found nothing, and none if you could not test it or are not sure.
"""
JOBS = {
    WRITE: """\
Do the whole task in /app, and save it as project. Save when a first version works, \
and again after each improvement. Explain your change in the text of post.""",
    SHORT: """\
A test found a bug in the current project. The posts of the workers are below, and \
your own are above. Check the report, because it can be wrong. Repair the project in \
/app, and save it as project. If you are sure that the report is wrong, save the \
same project again.""",
    TEST: """\
Try to find a bug in the current project. The changes of the team are the last \
commit in /app, so git show HEAD prints them. Never change or repair an existing \
file. You can add new test files. Check each requirement of the task, and run the \
old tests of the parts that changed. Use the other files of the team, if there are \
any, but they can be wrong. Post your verdict.""",
}
JOBS |= {FULL: JOBS[SHORT], READ: JOBS[TEST]}
WORKERS = {"gemma": team.WORKERS["gemma"], "kimi": team.KIMI}
KINDS = {GEMMA: ("checklist.md", "map.md"), QWEN: ("check.sh",)}
PREPARATION = {
    QWEN: """\
Write /work/check.sh: a shell script that tests the project in /app against the \
task. It writes its own test files, runs them, removes them, and prints ok or FAIL \
for each requirement. Another model writes the change at the same time, so /app does \
not have it yet. Use only names and behavior that the task fixes. Run the script on \
the present project, and check that each new requirement fails for the right reason. \
Save it as check.sh.""",
    GEMMA: """\
Write two files. /work/checklist.md has each requirement of the task as one short \
line that somebody can test, with the special cases that are easy to miss. \
/work/map.md has the files and functions of the project that matter for the task, \
and the commands that build it and run its old tests. Run these commands before you \
write them down. Save both as checklist.md and map.md.""",
}
SAVE = team._tool(
    "save",
    "Store your work: project for all changes in /app, or a file in /work.",
    file=team.TEXT,
)


# Dollars for one job: write, fix, prepare, test. The jobs of the pilot give the values,
# with the tokens of Qwen at the price of Kimi. The workers never write or fix.
JOB_COSTS = [[0.055, 0.022, 0.022, 0.022], [0.028] * 4, [0.26] * 4]


class Task(NamedTuple):
    id: str
    statement: str
    image: str
    base: str  # the commit where the project starts


def load(name: str) -> Task:
    if not re.fullmatch(r"[a-z0-9-]+", name) or not (TASKS / name).is_dir():
        raise SystemExit(f"unknown task {name!r}")
    data = tomllib.loads((TASKS / name / "task.toml").read_text())
    text = (TASKS / name / "instruction.md").read_text()
    image, base = data["environment"]["docker_image"], data["metadata"]
    return Task(name, text, image, base["base_commit_hash"])


class Container:
    """A container without network. It stops with `close`."""

    def __init__(self, image: str):
        command = ["docker", "run", "--detach", "--rm", "--init", "--network", "none"]
        command += ["--memory", MEMORY, "--memory-swap", MEMORY, "--cpus", CPUS]
        command += ["--pids-limit", "4096", "--security-opt", "no-new-privileges"]
        command += ["--pull", "never", "--entrypoint", "sleep", image, "infinity"]
        done = subprocess.run(command, capture_output=True, text=True, timeout=120)
        if done.returncode:
            raise team.Failed(f"no container: {done.stderr[-500:]}")
        self.id = done.stdout.strip()

    def shell(self, script: str, *args: str, data: bytes = b"") -> bytes:
        """A command of the runner. It must succeed."""
        command = ["docker", "exec", "--interactive", self.id, "bash", "-c", script]
        done = subprocess.run(
            [*command, "-", *args], input=data, capture_output=True, timeout=300
        )
        if done.returncode:
            text = done.stderr.decode(errors="replace")[-500:]
            raise ValueError(f"the command did not work: {text}")
        return done.stdout

    def run(self, command: str, seconds: float) -> str:
        """A command of a model. Returns the exit state and the shortened output."""
        # head limits the disk use of an endless output. -k stops what ignores TERM.
        script = 'cd /app; timeout -k 2 "$1" bash -c "$2" 2>&1 < /dev/null '
        script += "| head -c 20000000; exit ${PIPESTATUS[0]}"
        line = ["docker", "exec", self.id, "bash", "-c", script, "-"]
        line += [f"{seconds:.1f}", command]
        begin = time.monotonic()
        with tempfile.TemporaryFile() as file:
            try:
                code = subprocess.run(
                    line,
                    stdin=subprocess.DEVNULL,
                    stdout=file,
                    stderr=subprocess.STDOUT,
                    timeout=seconds + 10,
                ).returncode
            except subprocess.TimeoutExpired:  # a background process keeps the pipe
                code = 124
            size = file.seek(0, os.SEEK_END)
            file.seek(0)
            data = file.read(OUTPUT if size <= OUTPUT else OUTPUT // 2)
            if size > OUTPUT:
                file.seek(size - OUTPUT // 2)
                data += b"\n[... cut ...]\n" + file.read()
        state = f"exit code {code}"
        if time.monotonic() - begin >= seconds:
            state = f"stopped after {seconds:.0f} seconds"
        elif code == 137:
            state += f", killed, maybe for more than {MEMORY} of memory"
        return f"[{state}]\n{data.decode(errors='replace')}"

    def close(self) -> None:
        subprocess.run(["docker", "rm", "--force", self.id], capture_output=True)


class Agent(team.Agent):
    """A model with its own container instead of a folder."""

    def __init__(self, run, name, member, model, rules):
        super().__init__(run, name, member, model, rules)
        self.box = Container(run.problem.image)
        self.box.shell("mkdir -p /work")
        self.begins = self.snapshot()

    def snapshot(self) -> str:
        script = SNAPSHOT.format(base=self.run.problem.base)
        return self.box.shell(script).decode().strip()

    def patch(self) -> str:
        names = {"start": self.begins, "now": self.snapshot()}
        script = PATCH.format(base=self.run.problem.base, **names)
        # A patch can have bytes that are not UTF-8, and SQLite stores text.
        return self.box.shell(script).decode("utf-8", "surrogateescape")

    def has(self, name: str) -> bool:
        return b"yes" in self.box.shell('[ -f "/work/$1" ] && echo yes || true', name)

    def read(self, name: str) -> tuple[str, str]:
        name = name.removeprefix("/work/")
        if name.strip("/") in (self.run.main, "app"):
            text = self.patch()
            if not text:
                raise ValueError("not saved: there is no change in /app")
            if len(text) > PATCH_BYTES:
                message = "not saved: the change is too large. Remove build products"
                raise ValueError(message + " and temporary files from /app")
            try:
                text.encode()
            except UnicodeEncodeError:
                message = "not saved: a changed file has bytes that are not UTF-8"
                raise ValueError(message) from None
            return self.run.main, text
        if not self.has(name):
            raise ValueError(f"there is no file {name!r} in /work")
        return name, self.box.shell('cat "/work/$1"', name).decode(errors="replace")

    def clean(self) -> None:
        self.box.close()
        super().clean()


class Run(team.Run):
    agent = Agent
    rules, team_rules, jobs, preparation = RULES, TEAM_RULES, JOBS, PREPARATION
    tools = [team.BASH, SAVE, team.POST]
    workers, kinds = WORKERS, KINDS
    about = {
        "check.sh": "tests the requirements, start it with bash /team/check.sh",
        "checklist.md": "the requirements, to test one by one",
        "map.md": "the files that matter, and the commands to build and to test",
    }
    main, tested, fallback = "project", "the project in /app", None
    context = 256_000  # the shortest one, of Gemma
    options = ("--no-builtin-tools",)  # they would use the computer, not the container
    scale = (4, 3, 8)  # $2, 180 minutes as in the benchmark, 640 calls

    @property
    def solo_rules(self) -> str:
        return SOLO_RULES.format(turns=self.turns)

    def _bash(self, agent: Agent, args: dict) -> dict:
        seconds = max(min(SECONDS, self.time_left()), 0.1)
        return {"ok": True, "text": agent.box.run(args["command"], seconds)}

    def _share(self, agent: Agent, job: str) -> list[str]:
        agent.box.shell("rm -rf /team && mkdir /team")
        for file, source in self.kits.items():
            agent.box.shell('cat > "/team/$1"', file, data=source.encode())
        if agent.member != LEAD:  # the lead has its own changes in /app
            apply(agent.box, self.programs[-1]["source"])
            script = "cd /app && git add -A && git -c user.name=team -c "
            script += "user.email=team@local commit -q --no-verify --allow-empty "
            script += "-m 'The change of the team' && git rev-parse HEAD"
            agent.commit = agent.box.shell(script).decode().strip()
        return [f"/team/{file}" for file in self.kits]

    def _same_program(self, agent: Agent) -> None:
        if agent.member == LEAD:
            return
        script = 'cd /app && git diff --quiet "$1" && echo same || true'
        if b"same" not in agent.box.shell(script, agent.commit):
            agent.box.shell('cd /app && git reset -q --hard "$1"', agent.commit)
            text = "you changed files of the project. They are again as the team made "
            raise ValueError(text + "them. Test the project as it is, or use none")

    def step(self, jobs: tuple) -> None:
        super().step(jobs)
        for agent in self.agents.values():
            if agent.member != LEAD:  # each job of a worker has a new container
                agent.box.close()


def estimates() -> team.Estimates:
    """What a job uses, in the units of lead.py."""
    use = arena.typical_use() | {"cost": np.array(JOB_COSTS) / Run.scale[0]}
    return team.Estimates(**use)


def apply(box: Container, patch: str) -> None:
    script = "cd /app && git apply --whitespace=nowarn -"
    box.shell(script, data=patch.encode())


def score(name: str, patch: str) -> dict:
    """The official result: reward is 1 only if all hidden tests pass, and partial is
    the share of tests that pass. It runs in a new container."""
    task = load(name)
    box = Container(task.image)
    try:
        box.shell("mkdir -p /tests /logs/verifier /logs/artifacts")
        for file in ("test.sh", "test.patch", "grader.py", "config.json"):
            data = (TASKS / name / "tests" / file).read_bytes()
            box.shell('cat > "/tests/$1"', file, data=data)
        box.shell("cat > /logs/artifacts/model.patch", data=patch.encode())
        start = time.monotonic()
        text = box.run("bash /tests/test.sh > /logs/out.txt 2>&1", SCORE_SECONDS)
        if text.startswith("[stopped"):  # for example an endless loop in the program
            return {"reward": 0, "stopped": 1, "minutes": SCORE_SECONDS / 60}
        try:
            result = json.loads(box.shell("cat /logs/verifier/reward.json"))
        except ValueError:
            tail = box.shell("tail -c 1500 /logs/out.txt").decode(errors="replace")
            raise RuntimeError(f"{name}: no score. {text} {tail}") from None
        return result | {"minutes": (time.monotonic() - start) / 60}
    finally:
        box.close()
