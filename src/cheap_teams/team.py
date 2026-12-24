"""One run on one problem: GPT alone, or a team that DeepSeek leads.

pi runs each agent. This module owns the rest: the money and time limits, the tools of
the team, the advice of the RL rule, and the log. No agent sees the official score.
"""

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple

from cheap_teams import sandbox
from cheap_teams.lead import EXPLAIN, NO_BUG, REPORT
from cheap_teams.ppo import advise

GPT = "gpt-6.1-sol"
LEAD_MODEL = "deepseek/deepseek-v4.1-flash-1017"
WORKERS = {"gemma": "google/gemma-4-26b-a4b-it", "qwen": "qwen/qwen3.7-flash"}
MEMBERS = ("lead", *WORKERS)  # the order of the models in lead.py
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
MONEY, MINUTES = 0.50, 60
# Waits up to about 8 minutes in total, because the network can drop for minutes.
RETRY = {"maxRetries": 12, "maxAgentDelayMs": 60_000}
NOT_SENT = ("before secure TLS connection", "ENOTFOUND", "ECONNREFUSED", "EAI_AGAIN")
ANSWER_TOKENS, WORKER_TOKENS = 32_000, 16_000
WORKER_CALLS, NUDGES = 20, 3

RULES = """You solve one hard competitive programming problem in C++17. The final \
program is judged later with hidden official tests, with points for each subtask. You \
never see that score, as in an exam. So test the program yourself: the examples, small \
cases against a slow and simple solution, large cases for the time limit.

You work in your own folder, without internet. Use write, edit, read and bash. bash \
has g++ and python3. Use relative paths. Each command stops after 30 seconds, and long \
output is cut.
"""
LEAD_RULES = """
save makes a file your current program. The last saved program is the one that is \
judged. submit ends the work. Save early, and save again when you have a better one.
In own_test, say what your own tests showed: bug, no_bug, or none if you did not test. \
For save, this is about the new file. For all other tools, it is about the current \
program since your last save or ask. Set old_bug if you replace the current program \
because you found a bug in it yourself.

There is a limit on money and time for the full work. If it is reached, the work ends, \
and the last saved program is judged.
"""
TEAM_RULES = """
You lead a team. Your workers gemma and qwen are other language models. With ask, you \
give a task to one or both of them at the same time, and you wait for their reports. \
They see only the problem, your task text and the files that you send. Tell them what \
to do and how the report must look. They are cheap, and they can find bugs that you \
miss. You decide everything: who writes, who tests, what to believe, and when to submit.
"""
ADVICE_RULES = """
An advisor gives you one suggestion at the start, and after each save and each ask. It \
learned in a simulator when to write, test and submit. It does not see the program. \
You can follow it or not.
"""
WORKER_RULES = f"""
You work for a lead, who gives you one task. Do only this task. You have at most \
{WORKER_CALLS} turns. End with the tool report, which is the only thing that the lead \
sees. If you tested a program, set verdict to bug only if you have a concrete input \
for which it is wrong, too slow, or crashes. Test the file of the lead as it is, and \
give your own files other names.
"""

TEXT = {"type": "string"}


def _tool(name, description, optional=(), **properties):
    required = [key for key in properties if key not in optional]
    schema = {"type": "object", "properties": properties, "required": required}
    return {"name": name, "description": description, "parameters": schema}


def _choice(*values, about=""):
    return {"type": "string", "enum": list(values), "description": about}


BASH = _tool("bash", "Run a shell command in your folder.", command=TEXT)
OWN_TEST = _choice("bug", "no_bug", "none", about="your own test of the program")
SAVE = _tool(
    "save",
    "Make a C++17 file your current program.",
    file=TEXT,
    own_test=OWN_TEST,
    old_bug={"type": "boolean", "description": "you found a bug in the old program"},
)
SUBMIT = _tool("submit", "End the work with the current program.", own_test=OWN_TEST)
FILES = {"type": "array", "items": TEXT, "description": "paths in your folder"}
TASK = _tool(
    "",
    "",
    worker=_choice(*WORKERS),
    kind=_choice("test", "write", "other", about="test: look for a bug in a program"),
    task=TEXT | {"description": "what to do, and what the report must contain"},
    files=FILES,
    explain={"type": "boolean", "description": "explain the cause of a found bug"},
)["parameters"]
ASK = _tool(
    "ask",
    "Give one task each to one or both workers. Returns their reports.",
    tasks={"type": "array", "items": TASK, "minItems": 1, "maxItems": len(WORKERS)},
    own_test=OWN_TEST,
)
REPORT_TOOL = _tool(
    "report",
    "End your task and send the result to the lead.",
    text=TEXT,
    verdict=_choice("bug", "no_bug", "none", about="none if you did not test"),
    files=FILES | {"description": "files that the lead must get"},
)


class Problem(NamedTuple):
    id: str
    statement: str
    memory_mb: int


class Advisor(NamedTuple):
    """The RL rule, with the mean values of one round that the pilot measures."""

    net: object
    round_minutes: float
    cost: tuple  # dollars for one action, for each of MEMBERS
    read: tuple  # dollars to read a report: 0, R, F


def price(model: str, usage: dict) -> float:
    prompt = usage["input"] + usage["cacheRead"] + usage["cacheWrite"]
    long = model == WORKERS["qwen"] and prompt > 32_000
    rates = QWEN_LONG if long else PRICES[model]
    parts = (usage["input"], usage["cacheRead"], usage["cacheWrite"], usage["output"])
    return sum(n * rate for n, rate in zip(parts, rates, strict=True)) / 1e6


class Failed(RuntimeError):
    """A provider or program error. The run does not count and must be repeated."""


class Agent:
    """One pi process with its own folder, model and tools."""

    def __init__(self, run: "Run", name: str, member: str, model: str, rules, tools):
        self.run, self.name, self.member, self.model = run, name, member, model
        self.root = Path(tempfile.mkdtemp(prefix="agent-")).resolve()
        self.folder = self.root / "work"
        self.folder.mkdir()
        sandbox.prepare(self.folder)
        self.calls, self.reserved, self.report, self.error = 0, 0.0, None, None
        self.stopped = self.must_report = False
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
        gpt = model == GPT
        openrouter = {"only": [PROVIDERS.get(model)], "allow_fallbacks": False}
        spec = {
            "url": f"http://127.0.0.1:{run.server.server_port}/{name}/",
            "baseUrl": run.base_url(model),
            "route": "/response" if gpt else "/chat/completions",
            # Without the tier, a provider can use its cheaper and less reliable one.
            "extra": {} if gpt else {"provider": openrouter, "service_tier": "default"},
            "tools": tools,
            "model": {
                "id": model,
                "name": model,
                "api": "openai-responses" if gpt else "openai-completions",
                "reasoning": True,
                "input": ["text"],
                "contextWindow": 128_000,
                "maxTokens": ANSWER_TOKENS,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "compat": {"supportsDeveloperRole": False}
                | ({} if gpt else {"thinkingFormat": "openrouter"}),
            },
        }
        (self.root / "spec.json").write_text(json.dumps(spec))

    def talk(self, prompt: str, again: bool = False) -> None:
        """Run pi until the agent ends its turn."""
        command = ["pi", "--mode", "json", "--offline", "--no-extensions", "--no-mcp"]
        command += ["--extension", str(self.root / "pi_extension.ts")]
        command += ["--no-skills", "--no-prompt-templates", "--no-themes"]
        command += ["--no-context-files", "--no-approve"]
        command += ["--system-prompt", str(self.root / "rules.md")]
        command += ["--session-dir", str(self.root / "sessions")]
        command += ["--provider", "team", "--model", self.model, "--thinking", "high"]
        command += ["--continue"] * again + ["--", prompt]
        env = {
            "PATH": "/opt/homebrew/bin:/usr/bin:/bin",
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "PI_CODING_AGENT_DIR": str(self.root),
            "TEAM_SPEC": str(self.root / "spec.json"),
            "TEAM_API_KEY": self.run.key(self.model),
        }
        log = self.root / "pi.log"
        with log.open("ab") as output:
            process = subprocess.Popen(
                sandbox.wrap(command, self.root, network=True),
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
        if (process.returncode or self.error) and not self.stopped:
            tail = log.read_text(errors="replace")[-500:]
            raise Failed(f"{self.name}: {self.error or tail}")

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
    """The state of one run. `side` is "gpt", "team" or "advice"."""

    def __init__(self, problem: Problem, side: str, logs: Path, advisor=None):
        if (side == "advice") != (advisor is not None):
            raise ValueError("the side with advice, and only this side, needs the rule")
        self.problem, self.side, self.advisor = problem, side, advisor
        self.logs, self.lock = logs, threading.RLock()
        logs.mkdir(parents=True)
        self.start = time.monotonic()
        self.spent = self.wasted = 0.0
        self.calls, self.events, self.programs = [], [], []
        self.submitted = False
        self.agents: dict[str, Agent] = {}
        # What the RL rule sees: reports on the current program, and the past.
        self.no_bug, self.bug = [0, 0, 0], [0, 0, 0]
        self.last, self.past_bugs = NO_BUG, 0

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
        return MONEY - self.spent - sum(a.reserved for a in self.agents.values())

    def allow(self, agent: Agent, size: int) -> dict:
        """Reserve the money for one call, or stop the agent."""
        with self.lock:
            self.settle(agent, None)
            tokens = size / 3  # more than the real number for text and code
            rates = PRICES[agent.model]
            if agent.model == WORKERS["qwen"] and tokens > 32_000:
                rates = QWEN_LONG
            left = self.money_left() - tokens * max(rates[:3]) / 1e6
            worker = agent.member != "lead"
            most = WORKER_TOKENS if worker else ANSWER_TOKENS
            limit = min(most, int(left / rates[3] * 1e6))
            too_many = worker and agent.calls >= WORKER_CALLS
            if limit < 1000 or self.time_left() <= 0 or too_many or self.submitted:
                agent.stopped = True
                return {"stop": True}
            agent.calls += 1
            agent.reserved = (tokens * max(rates[:3]) + limit * rates[3]) / 1e6
            agent.asked = time.monotonic()
            # The last two turns of a worker offer only the tool report.
            last = worker and (agent.must_report or agent.calls > WORKER_CALLS - 2)
            return {"max_tokens": limit, "only": "report" if last else None}

    def settle(self, agent: Agent, call: dict | None) -> None:
        """Count one finished call. A call without usage counts at its highest price,
        except if it did not reach the provider."""
        with self.lock:
            if not agent.reserved:
                return
            usage = (call or {}).get("usage") or {}
            row = {"agent": agent.name, "model": agent.model}
            row |= {k: usage.get(k, 0) for k in ("input", "cacheRead", "cacheWrite")}
            row |= {"output": usage.get("output", 0)}
            row["reasoning"] = usage.get("reasoning", 0)
            row["seconds"] = time.monotonic() - agent.asked
            row["reason"] = call["reason"] if call else "stopped"
            if row["output"]:
                row["cost"] = price(agent.model, row)
                self.spent += row["cost"]
            else:
                error = (call or {}).get("error") or ""
                sent = not any(sign in error for sign in NOT_SENT)
                row["cost"] = agent.reserved if sent else 0.0
                self.wasted += row["cost"]
            agent.reserved = 0.0
            agent.error = call.get("error") if call else None
            self.calls.append(row)

    # Tools

    def log(self, kind: str, **detail) -> None:
        minute = (time.monotonic() - self.start) / 60
        self.events.append({"minute": minute, "kind": kind, **detail})

    def use(self, agent: Agent, tool: str, args: dict) -> dict:
        """Run one tool. The model gets a clear message if it made a mistake."""
        try:
            if tool == "bash":
                memory = max(self.problem.memory_mb, 512)
                text = sandbox.run(args["command"], agent.folder, 30, memory_mb=memory)
                return {"ok": True, "text": text}
            if tool == "report":
                for name in args["files"]:
                    agent.path(name)
                agent.report = args
                return {"ok": True, "text": "sent", "end": True}
            return getattr(self, f"_{tool}")(agent, args)
        except (ValueError, OSError) as error:
            return {"ok": False, "text": str(error)}

    def _own_test(self, args: dict) -> None:
        if args["own_test"] != "none" and self.programs:
            self._verdict("lead", args["own_test"] == "bug", REPORT)

    def _verdict(self, member: str, bug: bool, form: int) -> None:
        (self.bug if bug else self.no_bug)[MEMBERS.index(member)] += 1
        if bug:
            self.last = form
        self.log("test", member=member, bug=bug, form=form, program=len(self.programs))

    def _save(self, agent: Agent, args: dict) -> dict:
        path = agent.path(args["file"])
        source = path.read_text()
        checked = sandbox.run(
            f"g++ -std=c++17 -O2 -x c++ '{path}' -o .check", agent.folder, 60, 2048
        )
        if not checked.startswith("[exit code 0]"):
            raise ValueError(f"not saved, because it does not compile:\n{checked}")
        if self.programs and source == self.programs[-1]["source"]:
            raise ValueError("this is already your current program")
        if args["old_bug"] and self.programs:
            self._verdict("lead", True, REPORT)
        first = path.relative_to(agent.folder).parts[0].split("-")[0]
        author = first if first in WORKERS else "lead"
        self.programs.append({"author": author, "source": source})
        self.log("write", member=author, program=len(self.programs))
        self.past_bugs += sum(self.bug)
        self.no_bug, self.bug, self.last = [0, 0, 0], [0, 0, 0], NO_BUG
        self._own_test(args)
        return {
            "ok": True,
            "text": f"Saved as program {len(self.programs)}.{self._advice()}",
        }

    def _submit(self, agent: Agent, args: dict) -> dict:
        if not self.programs:
            raise ValueError("there is no saved program, use save first")
        self._own_test(args)
        self.submitted = True
        self.log("submit", program=len(self.programs))
        return {"ok": True, "text": "submitted", "end": True}

    def _ask(self, agent: Agent, args: dict) -> dict:
        tasks = args["tasks"]
        if len({task["worker"] for task in tasks}) < len(tasks):
            raise ValueError("give each worker at most one task at a time")
        files = [[agent.path(name) for name in task["files"]] for task in tasks]
        self._own_test(args)
        jobs = [
            self._worker(task, paths) for task, paths in zip(tasks, files, strict=True)
        ]
        errors = []

        def work(worker, prompt):
            try:
                worker.talk(prompt)
                if not worker.report and not worker.stopped:
                    # It stopped without a report, or its answer was cut off.
                    worker.must_report = True
                    worker.talk("Use the tool report now.", True)
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=work, args=job) for job in jobs]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            self.failure = errors[0]
            raise ValueError("the worker failed")
        texts = [
            self._collect(agent, task, paths, worker)
            for task, paths, (worker, _) in zip(tasks, files, jobs, strict=True)
        ]
        return {"ok": True, "text": "\n\n".join(texts) + self._advice()}

    def _worker(self, task: dict, paths: list[Path]) -> tuple[Agent, str]:
        with self.lock:
            name = f"{task['worker']}-{len(self.agents)}"
            model = WORKERS[task["worker"]]
            tools = [BASH, REPORT_TOOL]
            rules = RULES + WORKER_RULES
            worker = Agent(self, name, task["worker"], model, rules, tools)
            self.agents[name] = worker
        for path in paths:
            shutil.copy(path, worker.folder)
        prompt = f"{self.problem.statement}\n\n# Your task\n\n{task['task']}"
        if task["explain"]:
            prompt += "\n\nIf you find a bug, explain its cause and how to repair it."
        names = ", ".join(path.name for path in paths) or "none"
        return worker, f"{prompt}\n\nFiles in your folder: {names}"

    def _collect(self, lead: Agent, task: dict, paths, worker: Agent) -> str:
        report = worker.report
        about = any(p.suffix in (".cpp", ".cc") and self._current(p) for p in paths)
        kind, verdict = task["kind"], report["verdict"] if report else "none"
        self.log(
            "report", worker=worker.name, task=kind, verdict=verdict, current=about
        )
        if not report:
            return f"## {worker.name}\nNo report. The worker used all its turns."
        if kind == "test" and verdict != "none" and about:
            form = EXPLAIN if task["explain"] else REPORT
            self._verdict(worker.member, verdict == "bug", form)
        target = lead.folder / worker.name
        target.mkdir()
        sent = [shutil.copy(worker.path(name), target) for name in report["files"]]
        names = ", ".join(f"{worker.name}/{Path(path).name}" for path in sent)
        verdict = f"Verdict: {verdict}\n" if kind == "test" else ""
        files = f"\nFiles: {names}" if sent else ""
        return f"## {worker.name}\n{verdict}{report['text']}{files}"

    def _current(self, path: Path) -> bool:
        return bool(self.programs) and path.read_text() == self.programs[-1]["source"]

    # Advice

    def _advice(self) -> str:
        if not self.advisor:
            return ""
        a = self.advisor
        action = advise(
            a.net,
            money_left=max(self.money_left(), 0.0),
            money=MONEY,
            rounds_left=min(int(self.time_left() / 60 / a.round_minutes), 20),
            has_program=bool(self.programs),
            programs=len(self.programs),
            no_bug=tuple(self.no_bug),
            bug=tuple(self.bug),
            last=self.last,
            past_bugs=self.past_bugs,
            cost=a.cost,
            read=a.read,
        )
        self.log("advice", action=action)
        return f"\n\nAdvisor: {advice_text(action)}"

    # The run

    def go(self) -> dict:
        """Run to the end. Returns the summary, the calls, the events and programs."""
        self.failure = None
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        rules, tools = RULES + LEAD_RULES, [BASH, SAVE, SUBMIT]
        if self.side != "gpt":
            rules, tools = rules + TEAM_RULES, [*tools, ASK]
        if self.side == "advice":
            rules += ADVICE_RULES
        model = GPT if self.side == "gpt" else LEAD_MODEL
        try:
            lead = Agent(self, "lead", "lead", model, rules, tools)
            self.agents["lead"] = lead
            lead.talk(self.problem.statement + self._advice())
            for _ in range(NUDGES):
                if self.submitted or lead.stopped or self.failure:
                    break
                lead.talk("The work is not finished. Go on, or use submit.", True)
        except Failed as error:
            self.failure = error
        finally:
            self.server.shutdown()
            self.server.server_close()
            for agent in self.agents.values():
                agent.clean()
        end = "submitted" if self.submitted else "limit" if lead.stopped else "gave up"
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


def advice_text(action: tuple) -> str:
    names = dict(enumerate(MEMBERS))
    if action[0] == "submit":
        return "submit the current program."
    if action[0] == "write":
        who = "write" if action[1] == 0 else f"ask {names[action[1]]} to write"
        return f"{who} a new program."
    _, testers, form = action
    if testers == (0,):
        return "test the current program yourself."
    who = " and ".join(names[i] for i in testers)
    explain = " If they find a bug, ask for an explanation." if form == EXPLAIN else ""
    return f"ask {who} to test the current program.{explain}"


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
