"""The world of the SWE simulation with real models on a real software project.

`RealWorld` is the simulator of swe_dag.py with one run. The rules, the view and the
orders are the same code, so each director of the simulation can direct it. Only three
things are real: what a job gives, how long it takes and what it costs. docs/swe/real.md
describes it.
"""

import json
import queue
import re
import threading
import time
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import torch

from cheap_teams import sandbox
from cheap_teams.deepswe import Failed, Task, Workspace
from cheap_teams.swe_dag import (
    BIT,
    BUG,
    CLEAN,
    COMPACT,
    DELIVER,
    DRAFT,
    EMPTY,
    FIX,
    FRESH,
    FULL,
    INTEGRATE,
    ITEM,
    JOIN,
    LENGTH,
    MESSAGE,
    NONE,
    PREPARE,
    RANGES,
    RIGHT,
    STRONG,
    SUMMARY,
    UNIT,
    WAIT,
    M,
    Project,
    Team,
    World,
    chosen_posts,
    tables,
)
from cheap_teams.team import FABLE, FLASH, HY4, MIMO, MINUTES, PLACE, Agent, Run

LEAST, MOST = 8, M  # modules of a plan
LAYERS, PARENTS = 6, 3
HARD = ("easy", "medium", "hard")
NAMES = ("draft", "prepare", "integration test", "unit test", "fix", "compact")
# Of each job: calls, and minutes for a draft. The others have their LENGTH of it.
CALLS, DRAFT_MINUTES = (60, 30, 30, 30, 40, 2), 24
# Tier, family and public score of a model, as in the simulation: the middle of the
# range of its tier, as log odds against the best small model.
KIND = {FLASH: (0, 0, 0.0), MIMO: (1, 1, -0.55), HY4: (2, 2, -0.92)}
KIND |= {FABLE: (STRONG, 3, 0.0)}
# The same tiers in the same places as the ten workers of the simulation.
TEN = (FLASH, FLASH, MIMO, MIMO, HY4, FLASH, MIMO, MIMO, HY4, HY4)


class Scale(NamedTuple):
    """Real values in the units of the simulation."""

    dollar: float  # real dollars for a dollar of the simulation
    token: float  # tokens of the simulation for a real token in a context
    drafts: dict  # dollars of the simulation for a draft of each model


class Module(NamedTuple):
    name: str
    files: tuple[str, ...]
    task: str
    interface: str
    parents: tuple[int, ...]  # places in the plan, always earlier ones
    hard: int


# The plan

PLANNER_RULES = f"""{PLACE}
You do not change the project. You only write the plan for a team, as one JSON file in \
/work. save checks the file plan.json and stores it. If it has mistakes, the message \
names them: repair them and save again. post ends your work, with verdict none.
"""
PLAN = f"""\
Split this task into modules for a team of ten programmers who work at the same time. \
First read the parts of the project that the task touches. Find every file that must \
change, also exports, types, generated lists, command line options and the places that \
call the changed code. Then write /work/plan.json:

{{"modules": [{{"name": "short-name", "files": ["path/in/app.ext"], "task": "...", \
"interface": "...", "parents": ["name of a module"], "difficulty": "easy"}}]}}

- {LEAST} to {MOST} modules, and 10 to {MOST} if the work allows it. Together they do \
the whole task. A missing part makes the result worth nothing.
- files: every file that the module creates or changes, with the path from /app. Each \
file belongs to one module only. If several parts need changes in one file, they are \
one module, or the new code moves to new files. Do not list test files.
- task: what this module must do, with all requirements of the task that it covers, in \
the exact words of the task where a name, a message or a format matters. A programmer \
who reads only this module and the task must know what to do.
- interface: the exact names, signatures, types and behavior that the other modules \
can use. Other programmers write against it before the code exists, so it must be \
complete and must fit the language and the style of the project.
- parents: at most {PARENTS} modules whose code this module uses directly. No cycles, \
and at most {LAYERS} layers.
- difficulty: easy, medium or hard.
"""


def _text(value) -> str:
    if not isinstance(value, str) or "\0" in value:
        raise TypeError(f"{value!r} is not a text")
    return value.strip()


def _list(value) -> list:
    if not isinstance(value, list):
        raise TypeError(f"{value!r} is not a list")
    return value


def read_plan(text: str) -> list[Module]:
    """The modules in the order of their layers. The message names all mistakes."""
    try:
        rows = json.loads(text)["modules"]
        rows = [
            {
                **{key: _text(row[key]) for key in ("name", "task", "interface")},
                "files": [str(PurePosixPath(_text(f))) for f in _list(row["files"])],
                "parents": [_text(p) for p in _list(row["parents"])],
                "hard": HARD.index(row["difficulty"]),
            }
            for row in rows
        ]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"plan.json has a wrong form: {error!r}") from None
    wrong, owner = [], {}
    if not LEAST <= len(rows) <= MOST:
        wrong.append(f"it has {len(rows)} modules, not {LEAST} to {MOST}")
    by_name = {row["name"]: row for row in rows}
    if len(by_name) < len(rows):
        wrong.append("two modules have the same name")
    for row in rows:
        name = row["name"]
        if not (row["files"] and row["task"] and row["interface"]):
            wrong.append(f"{name} needs files, a task and an interface")
        for file in row["files"]:
            if file.startswith("/") or ".." in file.split("/") or file == ".":
                wrong.append(f"{name}: {file} is not a path from /app")
            if owner.setdefault(file, name) != name:
                wrong.append(f"{file} belongs to {owner[file]} and to {name}")
        unknown = {*row["parents"]} - {*by_name} | {*row["parents"]} & {name}
        if unknown:
            wrong.append(f"{name} has wrong parents: {', '.join(sorted(unknown))}")
        if len(row["parents"]) > PARENTS:
            wrong.append(f"{name} has more than {PARENTS} parents")
    layers = {}
    while not wrong and len(layers) < len(rows):
        new = {
            row["name"]: 1 + max((layers[p] for p in row["parents"]), default=-1)
            for row in rows
            if row["name"] not in layers and {*row["parents"]} <= {*layers}
        }
        if not new:
            wrong.append("the parents have a cycle")
        layers |= new
    if layers and max(layers.values()) >= LAYERS:
        wrong.append(f"it has more than {LAYERS} layers")
    if wrong:
        raise ValueError("the plan is not stored: " + "; ".join(wrong))
    rows.sort(key=lambda row: layers[row["name"]])
    place = {row["name"]: index for index, row in enumerate(rows)}
    return [
        Module(
            row["name"],
            tuple(dict.fromkeys(row["files"])),
            row["task"],
            row["interface"],
            tuple(sorted({place[p] for p in row["parents"]})),
            row["hard"],
        )
        for row in rows
    ]


class Planning(Run):
    """One model writes the plan. It is made once, and all teams get the same one."""

    def play(self) -> str:
        agent = self.agent("planner", self.model, PLANNER_RULES)
        agent.box = Workspace(self.task)
        agent.begin("plan", None)
        agent.work(f"{self.task.statement}\n\n# Your work\n\n{PLAN}")
        if not self.programs:
            raise Failed("there is no plan")
        return "submitted" if self.submitted else "limit"

    def _save(self, agent: Agent, args: dict) -> dict:
        text = agent.box.get("plan.json")
        read_plan(text)
        self.in_time(agent)
        self.program("planner", text)
        return {"ok": True, "text": "The plan is stored."}


# The state, in the tables of the simulation


def _middle(name):
    low, high = torch.tensor(RANGES[name]).float().unbind(-1)
    return ((low + high) / 2)[None]


def project_of(plan: list[Module], money: float, hour: float) -> Project:
    """All modules have the same value: the official result needs all of them."""
    count = len(plan)
    real = torch.arange(M)[None] < count
    parents = torch.zeros((1, M, M), dtype=torch.bool)
    layer = torch.zeros((1, M), dtype=torch.long)
    for v, module in enumerate(plan):
        for u in module.parents:
            parents[0, v, u] = True
            layer[0, v] = max(layer[0, v], layer[0, u] + 1)
    ancestors = parents.clone()
    for _ in range(3):
        ancestors |= (ancestors.float() @ ancestors.float()) > 0
    hard = torch.zeros((1, M), dtype=torch.long)
    hard[0, :count] = torch.tensor([module.hard for module in plan])
    hidden = {name: _middle(name) for name in Project._fields if name in RANGES}
    # No random damage: a real parent breaks its children by itself.
    hidden |= {"hour": torch.tensor([float(hour)]), "ripple": torch.zeros(1)}
    hidden |= {"rate": torch.tensor([float(RANGES["rate"][1])])}
    return Project(
        real=real,
        parents=parents,
        ancestors=ancestors,
        layer=layer,
        value=real / count,
        guess=hard,
        money=torch.tensor([float(money)]),
        hard=hard,
        kinds=torch.full((1, 5), 0.2),
        strong_price=_middle("strong price"),
        **hidden,
    )


def team_of(models, scale: Scale) -> Team:
    """The public values of the workers. Nobody knows the hidden ones."""
    count = len(models)
    tier, family, rating = zip(*(KIND[model] for model in models), strict=True)
    return Team(
        tier=torch.tensor([tier]),
        family=torch.tensor([family]),
        price=torch.tensor([[float(scale.drafts[model]) for model in models]]),
        rating=torch.tensor([rating]),
        skill=torch.full((1, count, 3), 0.5),
        find=torch.full((1, count, 6), 0.5),
        silent=torch.zeros((1, count)),
        speed=torch.ones((1, count)),
        spread=torch.ones((1, count)),
    )


class Done(NamedTuple):
    """What a job of a worker gave."""

    worker: int
    minute: float
    result: str | None  # a patch, a verdict, a file or a summary. None: no result
    post: dict | None
    dollars: float
    tokens: int  # in the history of the worker now


class RealWorld(World):
    """The simulator with real jobs. `crew` does them, see `Crew`."""

    def __init__(
        self, project: Project, team: Team, crew, scale: Scale, minutes=MINUTES
    ):
        super().__init__(project, team, torch.Generator().manual_seed(0))
        if self.runs != 1:
            raise ValueError("a real world has one project")
        self.crew, self.scale, self.guard = crew, scale, minutes
        self.expected = [0.0] * self.workers
        self.patches: dict[tuple[int, int], str] = {}  # of each candidate
        self.posts: dict[tuple[int, int, int], dict] = {}  # also the worker
        self.shared: dict[int, str] = {}  # the patch of each integrated module
        self.checks: dict[int, str] = {}  # the prepared script of a module

    def view(self):
        """A job can cost more than expected, but nobody has less than no money."""
        view = super().view()
        return view._replace(money=view.money.clamp(min=0))

    def _begin(self, r, job, module, slot, worker, message, trust):
        """The simulator pays, and keeps its tables. Then the real job starts."""
        t, w = tables(self.device), int(worker)
        before = float(self.money)
        seen = torch.where(job == JOIN, self.live[r, module], slot)
        time_of = self.post_time[r, module, seen]
        chosen = chosen_posts(time_of, trust, t.which[message])[0]
        super()._begin(r, job, module, slot, worker, message, trust)
        self.expected[w] = before - float(self.money)
        self.end[0, w] = torch.inf
        self.channel[:] = self.now  # a real post needs no time
        m, k, _ = self.at[0, w].tolist()
        job, level = int(job), int(t.level[message])
        posts = {}
        if level >= BIT and job in (JOIN, UNIT, FIX):
            posts = {a: self.posts[m, k, a] for a in chosen.nonzero()[:, 0].tolist()}
        others = {v: patch for v, patch in self.shared.items() if v != m}
        mine = self.patches[m, k] if job in (UNIT, FIX) else None
        mine = self.shared[m] if job == JOIN else mine
        rest = [
            patch
            for (v, slot), patch in sorted(self.patches.items())
            if v == m and slot != k and job == FIX
        ]
        self.crew.order(w, job, m, others, mine, rest, posts, level, self.checks.get(m))

    def _compact(self, r, worker):
        before, w = float(self.money), int(worker)
        super()._compact(r, worker)
        self.expected[w] = before - float(self.money)
        self.end[0, w] = torch.inf
        self.crew.order(w, COMPACT, None)

    def _integrate(self, r, module, slot):
        super()._integrate(r, module, slot)
        m = int(module)
        self.shared[m] = self.patches[m, int(slot)]
        self.crew.integrated(m, self.shared)

    def _advance(self, r):
        """Waits for the next job that ends, or for the guard."""
        done = self.crew.next(self.guard)
        if done is None:
            return super()._advance(r)
        w, ok = done.worker, done.result is not None
        job, (m, k, version) = int(self.job[0, w]), self.at[0, w].tolist()
        outcome = {DRAFT: RIGHT, FIX: RIGHT}.get(job, CLEAN)  # nobody knows if right
        if job in (UNIT, JOIN):
            outcome = BUG if done.result == "bug" else CLEAN
        nothing = EMPTY if job in (DRAFT, FIX) else NONE
        self.outcome[0, w] = outcome if ok else nothing
        self.end[0, w] = max(done.minute, float(self.now))
        self.money += self.expected[w] - done.dollars / self.scale.dollar
        self.context[0, w] = FRESH + done.tokens * self.scale.token
        if ok and job in (DRAFT, FIX):
            self.patches[m, k] = done.result
            for post in [key for key in self.posts if key[:2] == (m, k)]:
                del self.posts[post]
        if ok and job == PREPARE:
            self.checks[m] = done.result
        if ok and job in (UNIT, JOIN) and version == int(self.version[0, m, k]):
            self.posts[m, k, w] = done.post
        super()._advance(r)


# The jobs

TEAM_RULES = f"""{PLACE}
You work in a team of {{count}} language models. The plan splits the task into \
modules, and each file belongs to one module. You get one job at a time, for one \
module. Do only this job, and end it with post. Each job starts in a new container: \
/app then has the shared project of the team, and your own files of earlier jobs are \
gone.

In post, summary is one or two sentences, and text has the details that help the \
others. Set verdict only in a test job: bug, if you ran something that shows that this \
module does not do what the task and the plan say, or that it breaks old behavior. \
Then fill the fields: input is the commands or the test code, expected is the right \
result, and actual is the result that you got. Explain in text why the expected result \
follows from the task. Use no_bug if you tested the module well and found nothing, and \
none if you could not test it or are not sure.

The number of your turns and the time are limited. If one answer gets too long, it is \
cut off, and your thoughts in it are lost.
"""
WRITING = """\
save stores your changes in the files of this module. If you need a file that no \
module has, you can change it too, and it then belongs to this module. You cannot \
change files of other modules: if one of them is wrong, say so in post. Keep build \
products and temporary files out of /app. Save when a first version works, and again \
after each improvement."""
JOB = {
    DRAFT: f"""\
Write this module, complete and right. Keep exactly to its interface, because others \
use it. Use the interfaces of modules that are not there yet as the plan gives them. \
{WRITING}""",
    FIX: f"""\
Repair this module. Its present version is in /app. Test reports can be wrong, so \
check each one. Other modules can have changed since this version was written: check \
that it still fits them. If the version is right, save it without a change. \
{WRITING}""",
    UNIT: """\
Try to find a bug in this module. Its version is in /app, in the last commit, together \
with the shared modules. Test what the task and the plan say about this module. If a \
module that it needs is not there yet, that is not a bug of this module. Never change \
or repair a file of the project. You can add new test files. Post your verdict.""",
    JOIN: """\
Test this module together with all modules that it needs. They are all in /app. Run \
the behavior of the task that goes through this module from start to end, and the old \
tests of the parts that changed. Never change or repair a file of the project. You can \
add new test files. Post your verdict about this module.""",
    PREPARE: """\
Write /work/check.sh: a shell script that tests this module in /app. Others run it \
later with bash /team/check.sh, when the module is written. It writes its own test \
files, and stand-ins for the modules that this module needs and that are not there, \
made exactly after their interfaces in the plan. It runs the tests, removes its files, \
and prints ok or FAIL for each requirement. Use only names and behavior that the task \
or the plan fixes. save stores this file.""",
}
COMPACTING = """\
Your history gets too long, so it will be deleted. Use post now, with verdict none. In \
text, write what you must still know for later jobs in this project: how to build and \
to test it, its rules and its traps. Leave out what the plan says."""


def describe(plan: list[Module], m: int) -> str:
    module = plan[m]
    needs = ", ".join(plan[u].name for u in module.parents) or "no other module"
    return (
        f"## {module.name}\nFiles: {', '.join(module.files)}\nNeeds: {needs}\n"
        f"Task: {module.task}\nInterface: {module.interface}"
    )


def show(post: dict, level: int) -> str:
    """A post at a level of the simulation: a bit, a summary or the full text."""
    lines = [f"Verdict: {post['verdict']}"]
    if level >= SUMMARY:
        lines.append(post["summary"])
    if level > SUMMARY:
        keys = ("input", "expected", "actual")
        lines += [f"{key}:\n{post[key]}" for key in keys if post.get(key)]
        lines.append(post["text"])
    return "\n".join(lines)


class Script:
    """A fixed order of jobs, to measure them: each worker writes one module. With
    `tests`, others test it alone and integrated, and repair it if they found a bug."""

    def __init__(self, tests: bool):
        self.tests, self.orders = tests, None

    def __call__(self, view):
        if self.orders is None:
            self.orders = self._orders()
            next(self.orders)
        job, m, worker, message = self.orders.send(view)
        item = torch.tensor([ITEM[job, m, 0]])
        return item, torch.tensor([worker]), torch.tensor([MESSAGE[message]]), None

    def _orders(self):
        view = yield
        count, plain = view.price.shape[1], (None, None)
        modules = range(min(count, int(view.real.sum())))

        def bugs(m):
            return bool(view.verdicts[0, m, 0, :, BUG].sum())

        rounds = [(DRAFT, plain)]
        if self.tests:
            rounds += [(UNIT, plain), (INTEGRATE, plain), (JOIN, plain)]
            rounds += [(FIX, (FULL, "newest 1"))]
        for number, (job, message) in enumerate(rounds):
            for m in modules:
                if not view.items[0, ITEM[job, m, 0]] or (job == FIX and not bugs(m)):
                    continue
                view = yield job, m, (m + number) % count, message
            while (view.job[0] >= 0).any():
                view = yield WAIT, 0, 0, plain
        yield DELIVER, 0, 0, plain


class Crew(Run):
    """Ten workers, a plan and a director. Each worker is one agent with its history."""

    def __init__(
        self,
        task: Task,
        side: str,
        logs: Path,
        money: float,
        plan: list[Module],
        director,
        scale: Scale,
        models=TEN,
        paid: float = 0.0,
        minutes: float = 0.0,
        hour: float = 5.0,
    ):
        """`paid` and `minutes` are the cost and the time of the plan. They count."""
        super().__init__(task, side, "", logs, money - paid)
        self.minutes = MINUTES - minutes
        self.plan, self.director, self.models = plan, director, models
        self.owner = {file: m for m, module in enumerate(plan) for file in module.files}
        self.claimed: dict[str, int] = {}  # files that the plan forgot
        self.finished: queue.Queue[Done] = queue.Queue()
        self.threads = []
        project = project_of(plan, self.money / scale.dollar, hour)
        team = team_of(models, scale)
        self.world = RealWorld(project, team, self, scale, self.minutes)

    def lost(self, agent: Agent, error: str) -> None:
        """Only this job has no result, as in the simulation."""
        self.log("lost", agent=agent.name, error=error)

    def left(self, agent: Agent) -> str:
        return f"\n[left: {agent.limit - agent.calls} turns]"

    def last_turns(self, agent: Agent) -> tuple[list[str], str]:
        if agent.job in (DRAFT, FIX, PREPARE):
            return ["save", "post"], "Your last turns: use save and post now."
        text = "Your last turns: use post now. Use bug only for something that you ran."
        return ["post"], text

    # The jobs of the workers

    def order(self, w, job, m, *state) -> None:
        thread = threading.Thread(target=self._work, args=(w, job, m, *state))
        self.threads.append(thread)
        thread.start()

    def _work(self, w, job, m, *state) -> None:
        agent, begin = self.crew[w], self.minute()
        minutes = DRAFT_MINUTES * LENGTH[job]
        agent.begin(job, CALLS[job], minutes)
        agent.module, agent.saved, error, waited = m, None, None, 0.0
        try:
            prompt = COMPACTING
            if job != COMPACT:
                prompt = self._prepare(agent, job, m, *state)
            agent.work(prompt)
        except (Failed, ValueError, OSError) as problem:
            error = str(problem)
            if re.match(r"40[123]\b", agent.error or ""):  # the key or the credit
                self.failure = self.failure or problem
        except Exception as problem:  # a fault of this program must end the run
            self.failure = self.failure or problem
        self.settle(agent, None)
        if agent.box:
            waited = agent.box.waited
            agent.box.close()
            agent.box = None
        post, result = agent.post, None
        if job in (DRAFT, FIX, PREPARE):
            result = agent.saved
        elif job == COMPACT and post:
            result = post["text"]
            agent.forget()
            agent.memory = result
        elif post and post["verdict"] != "none":
            result = post["verdict"]
        done = Done(w, self.minute(), result, post, agent.cost, agent.known[1])
        self.log(
            "job",
            job=NAMES[job],
            worker=w,
            model=agent.model,
            module=None if m is None else self.plan[m].name,
            minutes=done.minute - begin,
            waited=waited,
            dollars=done.dollars,
            calls=agent.calls,
            tokens=done.tokens,
            ok=result is not None,
            verdict=post and post["verdict"],
            post=post,
            refused=agent.refused,
            stopped=agent.stopped,
            error=error,
        )
        self.finished.put(done)

    def _prepare(self, agent, job, m, others, mine, rest, posts, level, checks) -> str:
        """The container of a job, and its prompt."""
        patches = [*others.values(), *([mine] if mine else [])]
        box = agent.box = Workspace(self.task, patches)
        box.start = box.begins
        lines = []
        if not agent.started:
            modules = "\n\n".join(describe(self.plan, v) for v in range(len(self.plan)))
            lines += [self.task.statement, f"# The plan\n\n{modules}", "# Your work"]
            if agent.memory:
                lines.append(f"Your notes from earlier jobs:\n{agent.memory}")
        module = self.plan[m]
        lines.append(f"Your job: {NAMES[job]} of {module.name}. You have at most ")
        lines[-1] += f"{agent.limit} turns."
        lines.append(JOB[job])
        there = ", ".join(self.plan[v].name for v in sorted(others)) or "none"
        lines.append(f"Other modules that are in /app now: {there}.")
        if checks and job != PREPARE:
            box.put("check.sh", checks)
            lines.append(
                "A test script for this module is ready: bash /team/check.sh. It can "
                "have mistakes."
            )
        for number, patch in enumerate(rest, 1):
            box.put(f"other-{number}.patch", patch)
            lines.append(
                f"/team/other-{number}.patch is another version of this module. Take "
                "what is better there."
            )
        if posts:
            lines.append("Test reports about this version:")
            lines += [show(post, level) for post in posts.values()]
        return "\n\n".join(lines)

    def _save(self, agent: Agent, args: dict) -> dict:
        box, m = agent.box, agent.module
        if agent.job == PREPARE:
            text = box.get("check.sh")
            self.in_time(agent)
            agent.saved = text
            return {"ok": True, "text": "Saved check.sh."}
        if agent.job not in (DRAFT, FIX):
            raise ValueError("this job saves nothing, use post")
        now = box.snapshot()
        changed = box.changed(box.start, now)
        with self.lock:  # two workers can want the same new file
            others = [f for f in changed if self.owner.get(f, m) != m]
            if others:
                names = ", ".join(
                    f"{f} ({self.plan[self.owner[f]].name})" for f in others[:9]
                )
                raise ValueError(
                    f"not saved: these files belong to other modules: {names}. Put "
                    "them back with git checkout HEAD -- FILE, or remove new ones"
                )
            new = [f for f in changed if f not in self.owner]
            owned = box.changed(box.original, now)
            owned = [f for f in owned if f in new or self.owner.get(f) == m]
            if not owned:
                text = "not saved: there is no change in the files of the module"
                raise ValueError(text)
            patch = box.patch(owned, now)
            self.in_time(agent)
            agent.saved = patch
            self.owner |= dict.fromkeys(new, m)
            self.claimed |= dict.fromkeys(new, m)
        return {"ok": True, "text": f"Saved {len(owned)} files of the module."}

    def _post(self, agent: Agent, args: dict) -> dict:
        if agent.job in (UNIT, JOIN) and args["verdict"] != "none":
            empty = [
                key
                for key in ("input", "expected", "actual")
                if args["verdict"] == "bug" and not args.get(key, "").strip()
            ]
            if empty:
                text = f"a bug needs {' and '.join(empty)}. Fill them, or use none"
                raise ValueError(text)
            if not agent.box.same():
                agent.box.reset()
                raise ValueError(
                    "you changed files of the project. They are again as the team "
                    "made them. Test the project as it is, or use none"
                )
        if agent.job in (DRAFT, FIX, PREPARE) and not (agent.saved or agent.last):
            raise ValueError("you saved nothing yet, use save first")
        self.in_time(agent)
        agent.post = self.short(args)
        return {"ok": True, "text": "sent", "end": True}

    # What the world needs

    def next(self, guard: float) -> Done | None:
        """The next job that ends, or None after `guard` minutes."""
        while not self.failure:
            left = 60 * (guard - self.minute())
            if left <= 0:
                return None
            try:
                return self.finished.get(timeout=min(left, 5))
            except queue.Empty:
                pass
        raise Failed(f"a job stopped the run: {self.failure!r}")

    def integrated(self, m: int, shared: dict[int, str]) -> None:
        whole = "".join(shared[v] for v in sorted(shared))
        self.program(self.plan[m].name, whole)

    def play(self) -> str:
        rules = TEAM_RULES.format(count=len(self.models))
        self.crew = []
        for w, model in enumerate(self.models):
            name = re.sub(r"\W+", "-", model.split("/")[1].split("-v")[0])
            self.crew.append(self.agent(f"{w}-{name}", model, rules))
            self.crew[w].memory = ""
        try:
            self._direct()
        finally:
            self.submitted = True
            self._stop()
        return "limit" if bool(self.world.cut) else "submitted"

    def _direct(self) -> None:
        t, world = tables(self.world.device), self.world
        while not bool(world.done):
            view = world.view()
            item, worker, message, trust = self.director(view)
            job, m, k = int(t.job[item]), int(t.module[item]), int(t.slot[item])
            if job != WAIT:
                named = {"worker": int(worker), "message": int(message)}
                if job in (*range(COMPACT), INTEGRATE):
                    named |= {"module": self.plan[m].name, "slot": k}
                name = NAMES[job] if job <= COMPACT else None
                self.log(
                    "order",
                    job=name or ("integrate" if job == INTEGRATE else "deliver"),
                    money=float(world.money),
                    clock=float(world.now),
                    busy=int((world.job >= 0).sum()),
                    right=self._beliefs(),
                    **named,
                )
            world.step(item, worker, message, trust)

    def _beliefs(self) -> list[float] | None:
        """What the director believes about each integrated module."""
        belief = getattr(self.director, "belief", None)
        if belief is None:
            return None
        return [round(x, 2) for x in belief.module_right()[0].tolist()][
            : len(self.plan)
        ]

    def _stop(self) -> None:
        """The jobs that still run are lost."""
        while any(thread.is_alive() for thread in self.threads):
            for agent in self.crew:
                if agent.process and agent.process.poll() is None:
                    sandbox.stop(agent.process)
                if box := agent.box:
                    box.close()  # also ends its command
            time.sleep(0.2)
