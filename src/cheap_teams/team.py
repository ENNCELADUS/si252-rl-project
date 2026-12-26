"""One run on one problem: one model alone, or three models that a controller directs.

pi runs each agent. This module owns the rest: the limits, the jobs, the shared files,
the posts and the log. It never compiles, runs or compares a program, and no agent sees
the official score. The actions and their rules come from lead.py, as in the simulator.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple

import numpy as np

from cheap_teams import sandbox
from cheap_teams.lead import (
    ACTIONS,
    CALLS,
    CAPS,
    FULL,
    GEMMA,
    KIND,
    LEAD,
    MINUTES,
    MONEY,
    PREPARE,
    QWEN,
    READ,
    REST,
    SHORT,
    STOP,
    TEST,
    WRITE,
    WRITES,
    View,
    allowed,
)

GPT = "gpt-6.1-sol"
LEAD_MODEL = "deepseek/deepseek-v4.1-flash-1017"
WORKERS = {"gemma": "google/gemma-4-26b-a4b-it", "qwen": "qwen/qwen3.7-flash"}
MEMBERS = ("lead", *WORKERS)  # the order of the models in lead.py
ALONE, TEAMS = ("gpt", "solo"), ("fixed", "lead", "rl")  # the sides
# One fixed provider for each model, because precision and price differ between them.
PROVIDERS = {
    LEAD_MODEL: "deepinfra/fp8",
    WORKERS["gemma"]: "nextbit/fp4",
    WORKERS["qwen"]: "alibaba",
}
# Dollars for 1M tokens: input, cached input, cache write, output.
PRICES = {
    GPT: (2.0, 0.10, 2.50, 10.0),
    LEAD_MODEL: (0.098, 0.0029, 0.098, 0.294),
    WORKERS["gemma"]: (0.075, 0.0375, 0.075, 0.225),
    WORKERS["qwen"]: (0.03, 0.006, 0.03, 0.13),
}
QWEN_LONG = (0.10, 0.10, 0.10, 0.40)  # for a prompt of more than 32K tokens
# Waits up to about 8 minutes in total, because the network can drop for minutes.
RETRY = {"maxRetries": 12, "maxAgentDelayMs": 60_000}
# These calls did not start, so they cost nothing and pi can try them again. The first
# number is the HTTP status of a refused call.
NOT_SENT = re.compile(
    r"before secure TLS connection|ENOTFOUND|ECONNREFUSED|EAI_AGAIN|^[45]\d\d\b"
)
ANSWER_TOKENS, WORKER_TOKENS = 64_000, 32_000
QWEN_THOUGHTS = 16_000  # a budget; Gemma has none, and both have no effort levels
EXTRA_TOKENS = 400  # for the text that pi_extension.ts adds after it reports the size
RESERVED = (2, 1, 2, 1)  # last calls of each kind of work that can only save and post
SUMMARY, TEXT_LENGTH, PROOF = 300, 6_000, 2_000
KITS = {GEMMA: ("small.py", "large.py"), QWEN: ("slow.cpp",)}  # prepared files

RULES = """You work on one hard competitive programming problem in C++17. The final \
program is judged later with hidden official tests, with points for each subtask. \
Nobody ever sees that score before the end, as in an exam. Nobody tests a program for \
you. A good test uses the examples, many small cases against a slow and simple \
solution, and large cases for the time limit. Check that your inputs are valid. If two \
programs disagree, find the right answer from the statement, because each of them can \
be wrong.

You work in your own folder, without internet. Use write, edit, read and bash. bash \
has g++ and python3. Use relative paths. Each command stops after 30 seconds, and long \
output is cut. Do several things in one command, to save turns.

save stores a file. It does not compile or test it. The program that is judged is the \
last version of main.cpp that was saved. post ends your work.

The number of your turns, the money and the time are limited. If one answer gets too \
long, it is cut off, and your thoughts in it are lost.
"""
SOLO_RULES = f"""
You work alone. Save a simple version early, and then improve it. post submits \
main.cpp and ends everything. In post, set verdict to none. You have at most {CALLS} \
turns.
"""
TEAM_RULES = """
You work in a team of three language models. You get one job at a time. Do only this \
job, and end it with post. In post, summary is one or two sentences, and text has the \
details that help the others. Set verdict only in a test job: bug, if you have a \
concrete input for which the program is wrong, too slow, or crashes. Then fill the \
fields input, expected and actual, and explain in text why the expected output is \
right. Use no_bug if you tested it well and found nothing, and none if you could not \
test it or are not sure.
"""
JOBS = {
    WRITE: """Write a new and complete solution that is right and fast enough for \
full points. Save it as main.cpp. Save a simple version early, and then improve it. \
Explain your idea in the text of post.""",
    SHORT: """A test found a bug in the current program. The posts of the workers are \
below, and your own are above. Check the report, because it can be wrong. Repair the \
program or write a better one, and save it as main.cpp. If you are sure that the \
report is wrong, save the same program again.""",
    TEST: """Try to find a bug in the current program, team/main.cpp. Compile it as it \
is. Never change, repair or replace it, and give your own files other names. Use the \
other files of the team, if there are any, but they can be wrong. Post your verdict.""",
}
JOBS |= {FULL: JOBS[SHORT], READ: JOBS[TEST]}
PREPARATION = {
    QWEN: """Write slow.cpp: a simple program that is surely right for small inputs. \
Its speed does not matter. The team will compare other programs with it. Write it \
first, then check it with all examples, and save it.""",
    GEMMA: """Write two Python programs. Each gets a seed as its only argument, and \
prints one valid input of this problem. small.py prints small inputs with many special \
cases. large.py prints inputs near the limits. Write them first, then run both with \
some seeds and check that the inputs are valid. Save both.""",
}
OWN_FILES = """
If you find a mistake in your own file {names} during this job, repair it and save it \
again."""
DIRECT = """You are also the director of the team. Select the next step by its number. \
The jobs of one step run at the same time. gemma and qwen are cheap workers. prepare \
makes files for later tests: qwen writes a slow and simple program, gemma writes input \
generators. "test and read" means that the tester first reads all posts about the \
program. submit ends the work with the current program."""

TEXT = {"type": "string"}


def _tool(name, description, optional=(), **properties):
    required = [key for key in properties if key not in optional]
    schema = {"type": "object", "properties": properties, "required": required}
    return {"name": name, "description": description, "parameters": schema}


BASH = _tool("bash", "Run a shell command in your folder.", command=TEXT)
SAVE = _tool("save", "Store a file from your folder.", file=TEXT)
POST = _tool(
    "post",
    "End your work, and send the result.",
    optional=("input", "expected", "actual"),
    verdict={"type": "string", "enum": ["bug", "no_bug", "none"]},
    summary=TEXT | {"description": f"at most {SUMMARY} characters"},
    text=TEXT | {"description": f"at most {TEXT_LENGTH} characters"},
    input=TEXT
    | {
        "description": "for a bug: the input that fails, or how to make it if it has "
        f"more than {PROOF} characters"
    },
    expected=TEXT | {"description": "for a bug: the right output"},
    actual=TEXT | {"description": "for a bug: what the program does"},
)
TOOLS = [BASH, SAVE, POST]  # the same for every agent on every side
NUMBER = {"type": "integer", "description": "the number of the step in the list"}
CHOOSE = _tool("direct", "Select the next step of the team.", number=NUMBER)


class Problem(NamedTuple):
    id: str
    statement: str
    memory_mb: int


class Estimates(NamedTuple):
    """What one job uses on average. The controllers see it, as in the simulator."""

    cost: np.ndarray  # [model, kind]: dollars
    read: np.ndarray  # [model, level]: dollars for one post
    minutes: np.ndarray  # [model, kind]
    calls: np.ndarray  # [model, kind]


def price(model: str, usage: dict) -> float:
    prompt = usage["input"] + usage["cacheRead"] + usage["cacheWrite"]
    long = model == WORKERS["qwen"] and prompt > 32_000
    rates = QWEN_LONG if long else PRICES[model]
    parts = (usage["input"], usage["cacheRead"], usage["cacheWrite"], usage["output"])
    return sum(n * rate for n, rate in zip(parts, rates, strict=True)) / 1e6


class Failed(RuntimeError):
    """A provider or program error. The run does not count and must be repeated."""


class Agent:
    """One model with its own folder and history. Each `talk` is one pi process."""

    def __init__(self, run: "Run", name: str, member: int, model: str, rules: str):
        self.run, self.name, self.member, self.model = run, name, member, model
        self.root = Path(tempfile.mkdtemp(prefix="agent-")).resolve()
        self.folder = self.root / "work"
        self.folder.mkdir()
        self.reserved, self.error = 0.0, None
        # Bytes of the prompt without the answers: now, and in the last finished call.
        # `known` also has the tokens of that call, with its answer.
        self.size, self.known = 0, (0, 0)
        self.started = False
        self.directs = member == LEAD and run.side == "lead"
        self.begin(REST, 0, 0)
        settings = {
            "compaction": {"enabled": False},
            "retry": RETRY,
            # OpenRouter sends signs of life. GPT can think for minutes in silence.
            "httpIdleTimeoutMs": 600_000 if model == GPT else 120_000,
        }
        (self.root / "sessions").mkdir()
        (self.root / "settings.json").write_text(json.dumps(settings))
        (self.root / "rules.md").write_text(rules)
        shutil.copy(Path(__file__).with_name("pi_extension.ts"), self.root)

    def begin(self, job: str, calls: int, reserve: int) -> None:
        """Start a job with its own call limit."""
        self.job, self.limit, self.reserve = job, calls, reserve
        self.calls, self.post, self.choice, self.text = 0, None, None, ""
        self.saved = self.stopped = self.cut_off = self.last = False
        self.refused = None  # why its last post was not accepted
        self.files: dict[str, str] = {}  # prepared files that it saved in this job

    def _write_spec(self) -> None:
        run, model, gpt = self.run, self.model, self.model == GPT
        openrouter = {"only": [PROVIDERS.get(model)], "allow_fallbacks": False}
        spec = {
            "url": f"http://127.0.0.1:{run.server.server_port}/{self.name}/",
            "baseUrl": run.base_url(model),
            "route": "/response" if gpt else "/chat/completions",
            # Without the tier, a provider can use its cheaper and less reliable one.
            "extra": {} if gpt else {"provider": openrouter, "service_tier": "default"},
            # A session of pi keeps its first tools. So the director always has all of
            # them, and `allow` hides those that its job does not use.
            "tools": TOOLS + [CHOOSE] * self.directs,
            "model": {
                "id": model,
                "name": model,
                "api": "openai-responses" if gpt else "openai-completions",
                "reasoning": True,
                "input": ["text"],
                "contextWindow": 128_000,
                "maxTokens": ANSWER_TOKENS,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "compat": {
                    "supportsDeveloperRole": False,
                    "maxTokensField": "max_tokens",
                }
                | ({} if gpt else {"thinkingFormat": "openrouter"}),
            },
        }
        (self.root / "spec.json").write_text(json.dumps(spec))

    def talk(self, prompt: str) -> None:
        """Run pi until the agent ends its turn. It keeps the history of the agent."""
        self._write_spec()
        pi = Path(shutil.which("pi")).resolve()  # <package>/dist/bundle/cli.js
        command = [
            str(pi),
            "--mode",
            "json",
            "--offline",
            "--no-extensions",
            "--no-mcp",
        ]
        command += ["--extension", str(self.root / "pi_extension.ts")]
        command += ["--no-skills", "--no-prompt-templates", "--no-themes"]
        command += ["--no-context-files", "--no-approve"]
        command += ["--system-prompt", str(self.root / "rules.md")]
        command += ["--session-dir", str(self.root / "sessions")]
        command += ["--provider", "team", "--model", self.model, "--thinking", "high"]
        command += ["--continue"] * self.started + ["--", prompt]
        self.started = True
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "PI_CODING_AGENT_DIR": str(self.root),
            "TEAM_SPEC": str(self.root / "spec.json"),
            "TEAM_API_KEY": self.run.key(self.model),
        }
        log = self.root / "pi.log"
        with log.open("ab") as output:
            process = subprocess.Popen(
                sandbox.wrap(command, self.root, True, [pi.parents[2]]),
                cwd=self.folder,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,  # the session file has the same content
                stderr=output,
                start_new_session=True,
            )
            try:
                process.wait(max(self.run.time_left(), 0.1))
            except subprocess.TimeoutExpired:
                self.stopped = True
            finally:
                sandbox.stop(process)
        # pi also ends with code 0 after a provider error.
        if self.error or (process.returncode and not self.stopped):
            tail = log.read_text(errors="replace")[-500:]
            raise Failed(f"{self.name}: {self.error or tail}")

    def work(self, prompt: str) -> None:
        """Talk until the agent posts or chooses, or its limit is reached."""
        self.talk(prompt)
        for _ in range(CALLS):  # each talk uses a call, so the limits end this
            if self.post or self.choice is not None or self.stopped or self.run.over():
                return
            text = "Your work is not finished. Go on, or use post."
            if self.cut_off:
                text = "Your answer was too long and was cut off. Your thoughts in it "
                text += "are lost. Think less. "
                if self.job in (TEST, READ):
                    text += "Run one concrete test of team/main.cpp now."
                elif self.job == PREPARE:
                    text += f"Write {' and '.join(KITS[self.member])} now."
                else:
                    text += "Save a simple version first."
            self.talk(text)

    def path(self, name: str) -> Path:
        """A file that the agent names, only if it is inside its folder."""
        path = (self.folder / name).resolve()
        if not path.is_relative_to(self.folder) or not path.is_file():
            raise ValueError(f"there is no file {name!r} in your folder")
        return path

    def clean(self) -> None:
        """Release a failed or stopped call, and keep the session for the log."""
        self.run.settle(self, None)
        target = self.run.logs / self.name
        shutil.copytree(self.root / "sessions", target, dirs_exist_ok=True)
        shutil.rmtree(self.root, ignore_errors=True)


class Run:
    """The state of one run. `side` is one of ALONE or TEAMS.

    `controller` maps a `View` to an index of ACTIONS. It directs the sides "fixed" and
    "rl", and helps the side "lead" after two invalid answers. `rule` is only for the
    log: what would the RL rule do?
    """

    def __init__(
        self, problem, side, logs: Path, controller=None, estimates=None, rule=None
    ):
        if side not in ALONE + TEAMS:
            raise ValueError(f"unknown side {side!r}")
        if side in TEAMS and (controller is None or estimates is None):
            raise ValueError("a team needs a controller and estimates")
        self.problem, self.side = problem, side
        self.controller, self.estimates, self.rule = controller, estimates, rule
        self.logs, self.lock = logs, threading.RLock()
        logs.mkdir(parents=True)
        self.start = time.monotonic()
        self.spent = self.wasted = 0.0
        self.used = 0  # calls of all agents
        self.calls, self.events, self.programs = [], [], []
        self.submitted, self.failure = False, None
        self.agents: dict[str, Agent] = {}
        self.kits: dict[str, str] = {}  # prepared files: name -> source
        self.posts = []  # (name, member, post) about the current program
        self.unread = []  # posts of workers that the lead has not seen as the director
        self.verdicts = np.zeros((3, 3), int)  # bug, no_bug, none for each member
        self.past_bugs = self.written = 0  # written: jobs that gave a program

    # Settings

    def base_url(self, model: str) -> str:
        if model == GPT:
            return os.environ["GATEWAY_API_BASE"]
        return "https://openrouter.ai/api/v1"

    def key(self, model: str) -> str:
        return os.environ["GATEWAY_API_KEY" if model == GPT else "OPENROUTER_API_KEY"]

    # Limits

    def time_left(self) -> float:
        return MINUTES * 60 - (time.monotonic() - self.start)

    def money_left(self) -> float:
        reserved = sum(agent.reserved for agent in self.agents.values())
        return MONEY - self.spent - self.wasted - reserved

    def over(self) -> bool:
        return bool(self.time_left() <= 0 or self.submitted or self.failure)

    def allow(self, agent: Agent, size: int) -> dict:
        """Reserve the money for one call, or stop the agent."""
        with self.lock:
            if agent.reserved:
                self.failure = self.failure or Failed(f"{agent.name}: a call got lost")
            self.settle(agent, None)
            # The tokens up to the last answer are known. New text has at most one token
            # for each byte.
            before, tokens = agent.known
            tokens += max(size - before, 0) + EXTRA_TOKENS
            agent.size = size
            rates = PRICES[agent.model]
            if agent.model == WORKERS["qwen"] and tokens > 32_000:
                rates = QWEN_LONG
            left = self.money_left() - tokens * max(rates[:3]) / 1e6
            most = ANSWER_TOKENS if agent.member == LEAD else WORKER_TOKENS
            limit = min(most, int(left / rates[3] * 1e6))
            turns = min(agent.limit - agent.calls, CALLS - self.used)
            done = agent.post or agent.choice is not None
            if limit < 1000 or turns <= 0 or self.over() or done:
                agent.stopped = True
                return {"stop": True}
            agent.calls += 1
            self.used += 1
            agent.reserved = (tokens * max(rates[:3]) + limit * rates[3]) / 1e6
            agent.asked = time.monotonic()
            agent.last = turns <= agent.reserve
            only, text = self._last_turn(agent) if agent.last else (None, None)
            if agent.job == "direct":
                only = ["direct"]
            hide = [] if agent.job == "direct" else ["direct"]
            answer = {"max_tokens": limit, "only": only, "hide": hide, "text": text}
            # A worker that thought in circles until its limit often does it again.
            circles = agent.cut_off and agent.member != LEAD
            answer["think"] = not agent.last and not circles
            if agent.member == QWEN:  # its provider refuses a budget above the limit
                answer["budget"] = min(QWEN_THOUGHTS, limit // 2)
            return answer

    def _last_turn(self, agent: Agent) -> tuple[list[str], str]:
        """The tools that are left, and a text. Qwen follows only a choice with one
        tool. Gemma has two files to save, and it saves both only if it can choose."""
        if agent.member == LEAD:
            return ["save", "post"], "Your last turns: use save and post now."
        if agent.job != PREPARE:
            text = (
                "Your last turn: use post now. Use bug only for an input that you ran "
            )
            text += "on the unchanged program, with input, expected and actual. If you "
            return ["post"], text + "are not sure, use none."
        left = [f for f in KITS[agent.member] if f not in agent.files]
        left = [f for f in left if (agent.folder / f).is_file()]
        if not left:
            return ["post"], "Your last turn: use post now, with the verdict none."
        text = f"Your last turns: save {' and '.join(left)} now."
        return ["save"] if len(left) == 1 else ["save", "post"], text

    def settle(self, agent: Agent, call: dict | None) -> None:
        """Count one finished call. If a call was lost and we cannot know its price, it
        counts at its highest price, and the run fails. With `call` None, the runner
        stopped the call at a limit: it has the highest price too, but the run is valid.
        """
        with self.lock:
            if not agent.reserved:
                return
            usage = (call or {}).get("usage") or {}
            row = {"agent": agent.name, "model": agent.model}
            row |= {k: usage.get(k, 0) for k in ("input", "cacheRead", "cacheWrite")}
            row |= {"output": usage.get("output", 0)}
            row["reasoning"] = usage.get("reasoning", 0)
            row["start"] = (agent.asked - self.start) / 60
            row["seconds"] = time.monotonic() - agent.asked
            row["reason"] = call["reason"] if call else "stopped"
            if row["output"] or row["input"]:
                row["cost"] = price(agent.model, row)
                self.spent += row["cost"]
                parts = ("input", "cacheRead", "cacheWrite", "output")
                agent.known = (agent.size, sum(row[k] for k in parts))
            else:
                error = (call or {}).get("error") or ""
                row["cost"] = 0.0 if NOT_SENT.search(error) else agent.reserved
                self.wasted += row["cost"]
                if call and row["cost"]:
                    self.failure = self.failure or Failed(f"{agent.name}: {error}")
            agent.reserved = 0.0
            agent.error = call.get("error") if call else None
            agent.cut_off = row["reason"] == "length"
            agent.text = (call or {}).get("text") or agent.text
            self.calls.append(row)
            if call and not row["output"] and not row["cost"]:
                agent.calls -= 1  # it did not start, so it does not count
                self.used -= 1

    # Tools

    def log(self, kind: str, **detail) -> None:
        minute = (time.monotonic() - self.start) / 60
        self.events.append({"minute": minute, "kind": kind, **detail})

    def use(self, agent: Agent, tool: str, args: dict) -> dict:
        """Run one tool. The model gets a clear message if it made a mistake."""
        try:
            if self.submitted or agent.post or agent.choice is not None:
                raise ValueError("your work has ended")
            if agent.last and tool not in ("save", "post", "direct"):
                raise ValueError("no turns left for this, use save and post now")
            if (tool == "direct") != (agent.job == "direct"):
                raise ValueError(f"the tool {tool} is not for this job")
            if tool == "bash":
                seconds = max(min(30, self.time_left()), 0.1)
                memory = self.problem.memory_mb
                text = sandbox.run(args["command"], agent.folder, seconds, memory)
                return {"ok": True, "text": text}
            return getattr(self, f"_{tool}")(agent, args)
        except (ValueError, OSError) as error:
            if tool == "post":
                agent.refused = str(error)
            return {"ok": False, "text": str(error)}

    def _save(self, agent: Agent, args: dict) -> dict:
        path = agent.path(args["file"])
        source = path.read_text(errors="replace")
        with self.lock:
            if self.time_left() <= 0:
                raise ValueError("not saved, because the time is over")
            if agent.member != LEAD:
                if path.name not in KITS[agent.member]:
                    names = " or ".join(KITS[agent.member])
                    raise ValueError(f"not saved: you can only save your file {names}")
                if agent.job != PREPARE and path.name not in self.kits:
                    raise ValueError(f"not saved: nobody prepared {path.name}")
                agent.files[path.name] = source
                return {"ok": True, "text": f"Saved {path.name}."}
            if path.name != "main.cpp":
                raise ValueError("not saved: your program must have the name main.cpp")
            if self.side in TEAMS and agent.job not in WRITES:
                raise ValueError("not saved: this job does not change the program")
            if self.programs and source == self.programs[-1]["source"]:
                # The lead rejects the report. Without this, a routine would order the
                # same fix again and again.
                if agent.job in (SHORT, FULL) and not agent.saved:
                    agent.saved = True
                    return {"ok": True, "text": "The program stays the same."}
                raise ValueError("this is already the current program")
            self.programs.append({"author": MEMBERS[agent.member], "source": source})
            agent.saved = True
            self.log("program", number=len(self.programs))
        return {"ok": True, "text": f"Saved as program {len(self.programs)}."}

    def _post(self, agent: Agent, args: dict) -> dict:
        proof = ("input", "expected", "actual")
        empty = [key for key in proof if not args.get(key, "").strip()]
        if args["verdict"] == "bug" and empty:
            text = "a bug needs input, expected and actual. Fill the field "
            raise ValueError(text + " and ".join(empty) + ", or use none")
        if agent.job in (TEST, READ) and args["verdict"] != "none":
            self._same_program(agent)
        if self.side in ALONE:
            if not self.programs:
                raise ValueError("there is no saved program, use save first")
            self.submitted = True
        args["summary"] = args["summary"][:SUMMARY]
        args["text"] = args["text"][:TEXT_LENGTH]
        for key in {"input", "expected", "actual"} & args.keys():
            args[key] = args[key][:PROOF]
        agent.post = args
        return {"ok": True, "text": "sent", "end": True}

    def _same_program(self, agent: Agent) -> None:
        """A verdict counts only if the tester still has the program of the team."""
        path, source = agent.folder / "team/main.cpp", self.programs[-1]["source"]
        same = path.is_file() and not path.is_symlink()
        if not same or path.read_text(errors="replace") != source:
            path.unlink(missing_ok=True)
            path.write_text(source)
            path.chmod(0o444)
            text = "you changed team/main.cpp. It is the program of the team again. "
            raise ValueError(text + "Test it as it is, or use none")

    def _direct(self, agent: Agent, args: dict) -> dict:
        if args["number"] not in agent.options:
            raise ValueError("this number is not in the list")
        agent.choice = args["number"]
        return {"ok": True, "text": "done", "end": True}

    # The controller

    def view(self) -> View:
        """The state of the run, in the form that the simulator uses."""
        calls = CALLS - self.used
        if self.side == "lead":
            calls -= 2  # one decision, and one more try
        state = {
            "money_left": max(self.money_left(), 0.0),
            "minutes_left": max(self.time_left() / 60, 0.0),
            "calls_left": calls,
            "steps_left": CALLS,
            "has_program": bool(self.programs),
            "programs": self.written,
            "slow": "slow.cpp" in self.kits,
            "inputs": "small.py" in self.kits,
            "bug": self.verdicts[:, 0],
            "no_bug": self.verdicts[:, 1],
            "none": self.verdicts[:, 2],
            "past_bugs": self.past_bugs,
            "team": True,
        }
        return View(
            **{k: np.asarray(v)[None] for k, v in state.items()},
            **{k: v[None] for k, v in self.estimates._asdict().items()},
        )

    def decide(self) -> int:
        view = self.view()
        choice = int(self.controller(view)[0])
        if self.side == "lead":
            choice = self._ask_lead(view, choice)
        state = {
            name: np.asarray(getattr(view, name)[0]).tolist()
            for name in View._fields
            if name not in Estimates._fields
        }
        rule = self.rule and ACTIONS[int(self.rule(view)[0])]
        self.log("decision", action=ACTIONS[choice], rule=rule, state=state)
        return choice

    def _ask_lead(self, view: View, choice: int) -> int:
        """DeepSeek directs. After two invalid answers, the fixed routine decides."""
        lead = self.lead
        lead.options = [int(k) for k in np.flatnonzero(allowed(view)[0])]
        if lead.options == [STOP]:
            return STOP
        lines = [f"{k}: {_step_text(ACTIONS[k])}" for k in lead.options]
        ready = [n for n in ("small.py", "large.py", "slow.cpp") if n in self.kits]
        posts = "\n\n".join(_full(*post) for post in self.unread) or "none"
        self.unread = []
        prompt = self._first(lead) + "\n\n".join(
            [
                DIRECT,
                f"Money left: ${view.money_left[0]:.2f} of ${MONEY:.2f}. Minutes left: "
                f"{view.minutes_left[0]:.0f}. Turns left: {view.calls_left[0]}.",
                f"Saved programs: {len(self.programs)}. Prepared files: "
                f"{', '.join(ready) or 'none'}.",
                f"New posts of the workers:\n{posts}",
                "Possible steps:\n" + "\n".join(lines),
            ]
        )
        for text in (prompt, "Use the tool direct with a number from the list."):
            lead.begin("direct", 1, 0)
            lead.talk(text)
            if lead.choice is not None or self.over():
                break
        return choice if lead.choice is None else lead.choice

    # Jobs

    def _first(self, agent: Agent) -> str:
        """The problem, only at the start of a history."""
        return "" if agent.started else f"{self.problem.statement}\n\n# Your work\n\n"

    def _job(self, member: int, job: str) -> tuple[Agent, str]:
        """The agent of one job, and its prompt."""
        if member == LEAD:
            agent = self.lead
        else:
            name = f"{MEMBERS[member]}-{len(self.agents)}"
            model = WORKERS[MEMBERS[member]]
            agent = Agent(self, name, member, model, RULES + TEAM_RULES)
            with self.lock:
                self.agents[name] = agent
        calls = int(CAPS[KIND[job]])
        agent.begin(job, calls, RESERVED[KIND[job]])
        lines = [f"Your job: {job if job != READ else TEST}. You have {calls} turns."]
        lines.append(PREPARATION[member] if job == PREPARE else JOBS[job])
        if job not in (WRITE, PREPARE):
            files = {"main.cpp": self.programs[-1]["source"]} | self.kits
            shutil.rmtree(agent.folder / "team", ignore_errors=True)
            (agent.folder / "team").mkdir()
            for file, source in files.items():
                (agent.folder / "team" / file).write_text(source)
            if job in (TEST, READ):
                (agent.folder / "team/main.cpp").chmod(0o444)
            lines.append(f"Files of the team: {', '.join(f'team/{f}' for f in files)}.")
            about = {
                "slow.cpp": "a slow program that should be right",
                "small.py": "prints one small input for a seed",
                "large.py": "prints one large input for a seed",
            }
            lines += [f"{file}: {about[file]}." for file in self.kits]
        if job in (TEST, READ) and member != LEAD:
            names = " or ".join(KITS[member])
            if set(KITS[member]) & set(self.kits):
                lines.append(OWN_FILES.format(names=names).strip())
        if job in (SHORT, FULL):
            form = _short if job == SHORT else _full
            # The lead has its own posts in its history.
            lines += [form(*post) for post in self.posts if post[1] != LEAD]
        if job == READ:
            lines += ["Posts about this program:"] + [_full(*p) for p in self.posts]
        return agent, self._first(agent) + "\n\n".join(lines)

    def step(self, jobs: tuple) -> None:
        """All jobs of one step at the same time. The results count after the step."""
        work = [
            (member, job, *self._job(member, job))
            for member, job in enumerate(jobs)
            if job != REST
        ]
        before = len(self.programs)

        def run(agent, prompt):
            begin = time.monotonic()
            try:
                agent.work(prompt)
            except Exception as error:
                self.failure = self.failure or error
            agent.took = (time.monotonic() - begin) / 60

        threads = [threading.Thread(target=run, args=job[2:]) for job in work]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        for member, job, agent, _ in work:
            text = agent.text[-TEXT_LENGTH:]
            post = agent.post or {"verdict": "none", "summary": "", "text": text}
            if job not in (TEST, READ):
                post["verdict"] = "none"
            # A part of the files is a failed job, as in the simulator.
            if job != PREPARE or len(agent.files) == len(KITS[member]):
                self.kits |= agent.files
            self.log(
                "job",
                agent=agent.name,
                member=MEMBERS[member],
                job=job,
                calls=agent.calls,
                minutes=agent.took,
                posted=agent.post is not None,
                refused=agent.refused,
                saved=[*agent.files] or agent.saved,
                program=before,
                post=post,
            )
            if job in (TEST, READ):
                kind = ("bug", "no_bug", "none").index(post["verdict"])
                self.verdicts[member, kind] += 1
            elif job in WRITES and agent.saved:
                self.written += 1
                self.past_bugs += int(self.verdicts[:, 0].sum())
                self.verdicts[:] = 0
                self.posts = []
            if job != PREPARE and (job not in WRITES or agent.saved):
                self.posts.append((agent.name, member, post))
                if member != LEAD:
                    self.unread.append(self.posts[-1])

    def _team(self) -> str:
        while not self.over():
            choice = self.decide()
            if self.over():
                break
            if choice == STOP:
                self.submitted = True
                return "submitted"
            used = self.used
            self.step(ACTIONS[choice])
            if self.used == used:
                break  # the money is too little for one call
        return "limit"

    def _alone(self) -> str:
        self.lead.begin(WRITE, CALLS, RESERVED[0])
        self.lead.work(self.problem.statement)
        return "submitted" if self.submitted else "limit"

    def go(self) -> dict:
        """Run to the end. Returns the summary, the calls, the events and programs."""
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self.server.daemon_threads = False  # so that close waits for running tools
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        rules = RULES + (SOLO_RULES if self.side in ALONE else TEAM_RULES)
        end = "failed"
        try:
            model = GPT if self.side == "gpt" else LEAD_MODEL
            self.lead = self.agents["lead"] = Agent(self, "lead", LEAD, model, rules)
            end = self._alone() if self.side in ALONE else self._team()
        except Failed as error:
            self.failure = self.failure or error
        finally:
            self.server.shutdown()
            self.server.server_close()
            for agent in self.agents.values():
                agent.clean()
        if not self.programs and "slow.cpp" in self.kits:
            source = self.kits["slow.cpp"]
            self.programs.append({"author": "qwen", "source": source})
        return {
            "problem": self.problem.id,
            "side": self.side,
            "end": "failed" if self.failure else end,
            "error": str(self.failure) if self.failure else None,
            "money": self.spent,
            "wasted": self.wasted,
            "minutes": (time.monotonic() - self.start) / 60,
            "calls": self.calls,
            "events": self.events,
            "programs": self.programs,
        }


def _step_text(jobs: tuple) -> str:
    if jobs == ACTIONS[STOP]:
        return "submit"
    names = ("you", *WORKERS)
    return "; ".join(f"{n}: {j}" for n, j in zip(names, jobs, strict=True) if j != REST)


def _short(name: str, member: int, post: dict) -> str:
    lines = [f"## {name}, verdict: {post['verdict']}", post["summary"]]
    if post["verdict"] == "bug":
        lines += [f"{key}:\n{post[key]}" for key in ("input", "expected", "actual")]
    return "\n".join(lines)


def _full(name: str, member: int, post: dict) -> str:
    return f"{_short(name, member, post)}\n{post['text']}"


def _handler(run: Run):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            _, name, action, *tool = self.path.split("/")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            agent = run.agents[name]
            if action == "request":
                answer = run.allow(agent, body["size"])
            elif action == "usage":
                run.settle(agent, body)
                answer = {}
            else:
                answer = run.use(agent, tool[0], body)
            data = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    return Handler
