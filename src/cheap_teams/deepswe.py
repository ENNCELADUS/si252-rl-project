"""The software tasks of DeepSWE 1.1: their containers, patches and official score.

Each job has its own container without network, from the image of the task. The project
is in /app. All work is stored as patches against the commit where the task starts.
"""

import json
import os
import re
import subprocess
import tempfile
import threading
import time
import tomllib
from pathlib import Path
from typing import NamedTuple

TASKS = Path(__file__).resolve().parents[2] / "data/deepswe/tasks"
MEMORY, CPUS = "4g", "2"  # of each container. One reference solution needs 3.5 GB.
# The gate for the commands of all containers. Most need less than 1.5 GB.
COMMANDS, FREE_MB = 8, 5_000
SECONDS, OUTPUT = 180, 10_000  # limits of one command
SCORE_SECONDS = 1800  # the official limit
PATCH_BYTES = 2_000_000
# The state of /app as a Git tree, without a change of the index of the agent.
SNAPSHOT = """cd /app && export GIT_INDEX_FILE=$(mktemp -u) && git read-tree {base} \
&& git add -A && git write-tree && rm -f $GIT_INDEX_FILE"""
# Files that differ between two trees.
CHANGED = """cd /app && git diff --name-only --no-renames -z "$1" "$2" """
# The patch of some files. Their names come from the input, each with a 0 at its end.
PATCH = """set -o pipefail; cd /app && export GIT_LITERAL_PATHSPECS=1 \
&& xargs -0 -r git diff --binary --no-renames --no-ext-diff --no-color "$1" "$2" --"""
# As the official test does, each file first goes back to the commit. Some images have
# files that differ from it.
APPLY = """cd /app && cat > /tmp/change && git apply --numstat -z /tmp/change |
while IFS= read -r -d '' line; do git checkout -q {base} -- "${{line#*$'\\t'*$'\\t'}}" \
2>/dev/null; done; git apply --whitespace=nowarn /tmp/change && rm /tmp/change"""


class Failed(RuntimeError):
    """A provider or program error. The run does not count and must be repeated."""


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


class Gate:
    """Commands of all containers start only if few others run and memory is free."""

    def __init__(self, most: int = COMMANDS, free_mb: int = FREE_MB):
        self.most, self.free_mb = most, free_mb
        self.running, self.turn = 0, threading.Condition()

    def _open(self) -> bool:
        if self.running == 0:
            return True  # else a full computer would stop all runs for ever
        text = Path("/proc/meminfo").read_text()
        free = int(re.search(r"MemAvailable:\s+(\d+)", text)[1]) / 1024
        return self.running < self.most and free > self.free_mb

    def enter(self) -> float:
        """Waits for a place. Returns the seconds of the wait."""
        begin = time.monotonic()
        with self.turn:
            while not self._open():
                self.turn.wait(0.5)
            self.running += 1
        return time.monotonic() - begin

    def leave(self) -> None:
        with self.turn:
            self.running -= 1
            self.turn.notify()


GATE = Gate()


class Container:
    """A container without network. It stops with `close`."""

    def __init__(self, image: str):
        self.waited = 0.0  # seconds that its commands waited at the gate
        command = ["docker", "run", "--detach", "--rm", "--init", "--network", "none"]
        command += ["--memory", MEMORY, "--memory-swap", MEMORY, "--cpus", CPUS]
        command += ["--pids-limit", "4096", "--security-opt", "no-new-privileges"]
        command += ["--pull", "never", "--entrypoint", "sleep", image, "infinity"]
        done = subprocess.run(command, capture_output=True, text=True, timeout=120)
        if done.returncode:
            raise Failed(f"no container: {done.stderr[-500:]}")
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
        self.waited += GATE.enter()
        try:
            return self._run(command, seconds)
        finally:
            GATE.leave()

    def _run(self, command: str, seconds: float) -> str:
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


class Workspace(Container):
    """The project of a task, with the changes that are there at the start of a job."""

    def __init__(self, task: Task, patches=()):
        super().__init__(task.image)
        self.task = task
        try:
            self.shell("mkdir -p /work /team")
            self.original = self.snapshot()
            for patch in patches:
                self.shell(APPLY.format(base=task.base), data=patch.encode())
            script = "cd /app && git add -A && git -c user.name=team -c "
            script += "user.email=team@local commit -q --no-verify --allow-empty "
            script += "-m 'The change of the team' && git rev-parse HEAD"
            self.begins = self.snapshot()
            self.commit = self.shell(script).decode().strip() if patches else None
        except ValueError as error:
            self.close()
            raise Failed(str(error)) from None

    def snapshot(self) -> str:
        script = SNAPSHOT.format(base=self.task.base)
        return self.shell(script).decode().strip()

    def changed(self, start: str, now: str) -> list[str]:
        names = self.shell(CHANGED, start, now).decode("utf-8", "surrogateescape")
        return [name for name in names.split("\0") if name]

    def patch(self, files, now: str) -> str:
        """The change of these files since the commit of the task."""
        names = "".join(f"{name}\0" for name in files)
        data = names.encode("utf-8", "surrogateescape")
        text = self.shell(PATCH, self.task.base, now, data=data)
        if len(text) > PATCH_BYTES:
            raise ValueError(
                "not saved: the change is too large. Remove build products and "
                "temporary files from /app"
            )
        try:
            return text.decode()
        except UnicodeDecodeError:
            message = "not saved: a changed file has bytes that are not UTF-8"
            raise ValueError(message) from None

    def same(self) -> bool:
        """Is the project still as at the start of the job, without new files?"""
        script = 'cd /app && git diff --quiet "$1" && echo same || true'
        return b"same" in self.shell(script, self.commit)

    def reset(self) -> None:
        self.shell('cd /app && git reset -q --hard "$1"', self.commit)

    def put(self, name: str, text: str) -> None:
        self.shell('cat > "/team/$1"', name, data=text.encode())

    def get(self, name: str) -> str:
        """A file of /work."""
        name = name.removeprefix("/work/")
        script = '[ -f "/work/$1" ] && cat "/work/$1" || exit 7'
        try:
            return self.shell(script, name).decode(errors="replace")
        except ValueError:
            raise ValueError(f"there is no file {name!r} in /work") from None


def score(name: str, patch: str) -> dict:
    """The official result: reward is 1 only if all hidden tests pass. f2p is the share
    of the new tests that pass, and p2p the share of the old ones. It runs in a new
    container."""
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
            minutes = SCORE_SECONDS / 60
            return {"reward": 0, "f2p": 0, "p2p": 0, "stopped": 1, "minutes": minutes}
        try:
            result = json.loads(box.shell("cat /logs/verifier/reward.json"))
        except ValueError:
            tail = box.shell("tail -c 1500 /logs/out.txt").decode(errors="replace")
            raise RuntimeError(f"{name}: no score. {text} {tail}") from None
        return result | {"minutes": (time.monotonic() - start) / 60}
    finally:
        box.close()
