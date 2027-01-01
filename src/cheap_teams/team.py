"""One run on a software task: the agents, their tools, and the limits of the run.

pi runs each agent. This module owns the rest: the money, the time, the patches, the
posts and the log. It never builds, runs or compares a program for anybody, and no agent
sees the official score. `Run` is one model alone. swe_real.py adds the teams.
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

from cheap_teams import sandbox
from cheap_teams.deepswe import SECONDS, Failed, Task, Workspace

FLASH = "deepseek/deepseek-v4.1-flash-1017"
MIMO, HY4 = "xiaomi/mimo-v2.6-flash", "tencent/hy4-flash"
FABLE = "anthropic/claude-fable-5.2"
# One fixed provider for each model, because precision and price differ between them.
PROVIDERS = {
    FLASH: "deepinfra/fp8",
    MIMO: "venice/fp8",  # almost twice as fast as Xiaomi, at half the price
    HY4: "deepinfra/fp8",
    FABLE: "anthropic",
}
# Dollars for 1M tokens: input, cached input, cache write, output.
PRICES = {
    FLASH: (0.098, 0.0029, 0.098, 0.294),
    MIMO: (0.07, 0.0014, 0.07, 0.14),
    HY4: (0.07, 0.003, 0.07, 0.281),
    FABLE: (8.0, 0.20, 10.0, 40.0),
}
MINUTES = 180  # the limit of the benchmark, for all sides
# Waits up to about 8 minutes in total, because the network can drop for minutes.
RETRY = {"maxRetries": 12, "maxAgentDelayMs": 60_000}
# These calls did not start, so they cost nothing and pi can try them again. The first
# number is the HTTP status of a refused call.
NOT_SENT = re.compile(
    r"before secure TLS connection|ENOTFOUND|ECONNREFUSED|EAI_AGAIN|^[45]\d\d\b"
)
ANSWER_TOKENS, LEAST_TOKENS = 32_000, 1_000
CONTEXT = 1_000_000
EXTRA_TOKENS = 400  # for the text that pi_extension.ts adds after it reports the size
LAST_CALLS = 3  # of the money or the calls: then an agent can only save and post
SUMMARY, TEXT_LENGTH, PROOF = 300, 6_000, 2_000

PLACE = """\
You change one open-source software project. The task says what the change must do. \
The result is judged later with hidden tests. They check the behavior that the task \
describes, and that the old behavior still works. The result counts only if all of \
them pass. Nobody ever sees that result before the end, and nobody tests the project \
for you. A good test runs the old tests of the parts that change, and checks each \
requirement of the task with new tests, also the special cases. If a test fails, \
decide from the task if the test or the project is wrong.

The project is in /app, a Git repository. /work is a folder for your own files. Work \
with bash, as root, in a container without internet. Each command starts in /app and \
stops after 180 seconds. Only 10,000 characters of its output are shown, so read \
long files in parts. Change files with commands, for example with a short Python \
script. Do several things in one command, to save turns.
"""
SOLO_RULES = f"""{PLACE}
save stores all your changes in /app, also new files, with or without a commit. So \
keep build products and temporary files out of /app. save does not test anything. \
Save when a first version works, and again after each improvement. The last saved \
version is judged. post submits it and ends everything. In post, set verdict to none.

The money and the time are limited, and bash shows what is left. If one answer gets \
too long, it is cut off, and your thoughts in it are lost.
"""

TEXT = {"type": "string"}


def tool(name, description, optional=(), **properties):
    required = [key for key in properties if key not in optional]
    schema = {"type": "object", "properties": properties, "required": required}
    return {"name": name, "description": description, "parameters": schema}


BASH = tool("bash", "Run a shell command in /app.", command=TEXT)
SAVE = tool("save", "Store your work.")
POST = tool(
    "post",
    "End your work, and send the result.",
    optional=("input", "expected", "actual"),
    verdict={"type": "string", "enum": ["bug", "no_bug", "none"]},
    summary=TEXT | {"description": f"at most {SUMMARY} characters"},
    text=TEXT | {"description": f"at most {TEXT_LENGTH} characters"},
    input=TEXT | {"description": "for a bug: the commands or the test code"},
    expected=TEXT | {"description": "for a bug: the right result"},
    actual=TEXT | {"description": "for a bug: the result that you got"},
)
TOOLS = [BASH, SAVE, POST]  # the same for every agent on every side


def price(model: str, usage: dict) -> float:
    parts = (usage["input"], usage["cacheRead"], usage["cacheWrite"], usage["output"])
    return sum(n * rate for n, rate in zip(parts, PRICES[model], strict=True)) / 1e6


class Agent:
    """One model with its history. Each `talk` is one pi process, and each job has its
    own container."""

    def __init__(self, run: "Run", name: str, model: str, rules: str):
        self.run, self.name, self.model = run, name, model
        self.root = Path(tempfile.mkdtemp(prefix="agent-")).resolve()
        (self.root / "work").mkdir()
        self.box: Workspace | None = None
        self.process = None
        self.reserved = self.spent = 0.0
        self.sessions = self.talks = 0
        self.turn = threading.RLock()  # one request of the agent at a time
        self.begin("", 0)
        settings = {
            "compaction": {"enabled": False},
            "retry": RETRY,
            "httpIdleTimeoutMs": 300_000,  # OpenRouter sends signs of life
        }
        (self.root / "settings.json").write_text(json.dumps(settings))
        (self.root / "rules.md").write_text(rules)
        shutil.copy(Path(__file__).with_name("pi_extension.ts"), self.root)
        self.forget()

    def forget(self) -> None:
        """The next talk starts a new history."""
        self.sessions += 1
        self.folder = self.root / f"sessions/{self.sessions}"
        self.folder.mkdir(parents=True)
        # Bytes of the prompt without the answers: now, and in the last finished call.
        # `known` also has the tokens of that call, with its answer.
        self.size, self.known, self.started = 0, (0, 0), False

    def begin(self, job: str, calls: int | None, minutes: float = MINUTES) -> None:
        """Start a job with its own limits. `calls` None is no limit."""
        self.job, self.limit = job, calls
        self.until = time.monotonic() + 60 * minutes
        self.calls, self.cost, self.post = 0, 0.0, None
        self.stopped = self.cut_off = self.last = False
        self.saved = self.refused = self.error = None

    def time_left(self) -> float:
        return min(self.run.time_left(), self.until - time.monotonic())

    def _write_spec(self) -> None:
        run, model = self.run, self.model
        openrouter = {"only": [PROVIDERS[model]], "allow_fallbacks": False}
        anthropic = {"cacheControlFormat": "anthropic"} if model == FABLE else {}
        spec = {
            "url": f"http://127.0.0.1:{run.server.server_port}/{self.name}/{self.talks}/",
            "baseUrl": run.base_url,
            # Without the tier, a provider can use its cheaper and less reliable one.
            "extra": {"provider": openrouter, "service_tier": "default"},
            "quiet": {"reasoning": {"effort": "none"}},
            "tools": run.tools,
            "model": {
                "id": model,
                "name": model,
                "api": "openai-completions",
                "reasoning": True,
                "input": ["text"],
                "contextWindow": CONTEXT,
                "maxTokens": ANSWER_TOKENS,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "compat": {
                    "supportsDeveloperRole": False,
                    "supportsStore": False,
                    "supportsReasoningEffort": True,
                    "maxTokensField": "max_tokens",
                    "thinkingFormat": "openrouter",
                }
                | anthropic,
            },
        }
        (self.root / "spec.json").write_text(json.dumps(spec))

    def talk(self, prompt: str) -> None:
        """Run pi until the agent ends its turn. It keeps the history of the agent."""
        self._write_spec()
        pi = Path(shutil.which("pi")).resolve()  # <package>/dist/bundle/cli.js
        command = [str(pi), "--mode", "json", "--offline", "--no-extensions"]
        command += ["--no-mcp", "--extension", str(self.root / "pi_extension.ts")]
        command += ["--no-skills", "--no-prompt-templates", "--no-themes"]
        command += ["--no-context-files", "--no-approve"]
        command += ["--no-builtin-tools"]  # they would use the computer itself
        command += ["--system-prompt", str(self.root / "rules.md")]
        command += ["--session-dir", str(self.folder)]
        command += ["--provider", "team", "--model", self.model, "--thinking", "high"]
        command += ["--continue"] * self.started + ["--", prompt]
        self.started = True
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "PI_CODING_AGENT_DIR": str(self.root),
            "TEAM_SPEC": str(self.root / "spec.json"),
            "TEAM_API_KEY": self.run.key,
        }
        log = self.root / "pi.log"
        with log.open("ab") as output:
            process = self.process = subprocess.Popen(
                sandbox.wrap(command, self.root, True, [pi.parents[2]]),
                cwd=self.root / "work",
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,  # the session file has the same content
                stderr=output,
                start_new_session=True,
            )
            try:
                process.wait(max(self.time_left(), 0.1))
            except subprocess.TimeoutExpired:
                self.stopped = True
            finally:
                sandbox.stop(process)
                with self.turn:  # a tool can still run. Nothing comes after it.
                    self.talks += 1
        # pi also ends with code 0 after a provider error.
        if self.error or (process.returncode and not self.stopped):
            if not self.run.over():
                tail = log.read_text(errors="replace")[-500:]
                raise Failed(f"{self.name}: {self.error or tail}")

    def work(self, prompt: str) -> None:
        """Talk until the agent posts, or its limit is reached."""
        self.talk(prompt)
        while not (self.post or self.stopped or self.run.over()):
            text = "Your work is not finished. Go on, or use post."
            if self.cut_off:
                text = "Your answer was too long and was cut off. Your thoughts in it "
                text += "are lost. Think less, and run one command now."
            before = self.calls
            self.talk(text)
            if self.calls == before:
                return  # no call is possible any more

    def clean(self) -> None:
        """Release a failed or stopped call, and keep the sessions for the log."""
        self.run.settle(self, None)
        if self.box:
            self.box.close()
        target = self.run.logs / self.name
        shutil.copytree(self.root / "sessions", target, dirs_exist_ok=True)
        shutil.rmtree(self.root, ignore_errors=True)


class Run:
    """The state of one run with one model alone. `money` is the limit in dollars."""

    tools = TOOLS
    base_url = "https://openrouter.ai/api/v1"

    minutes = MINUTES

    def __init__(self, task: Task, side: str, model: str, logs: Path, money: float):
        self.task, self.side, self.model = task, side, model
        self.logs, self.money = logs, money
        logs.mkdir(parents=True)
        self.lock = threading.RLock()
        self.start = time.monotonic()
        self.spent = self.wasted = 0.0
        self.calls, self.events, self.programs = [], [], []
        self.submitted, self.failure = False, None
        self.agents: dict[str, Agent] = {}

    @property
    def key(self) -> str:
        return os.environ["OPENROUTER_API_KEY"]

    # Limits

    def minute(self) -> float:
        return (time.monotonic() - self.start) / 60

    def time_left(self) -> float:
        return 60 * (self.minutes - self.minute())

    def money_left(self) -> float:
        reserved = sum(agent.reserved for agent in self.agents.values())
        return self.money - self.spent - self.wasted - reserved

    def over(self) -> bool:
        return bool(self.time_left() <= 0 or self.submitted or self.failure)

    def allow(self, agent: Agent, size: int) -> dict:
        """Reserve the money for one call, or stop the agent."""
        with self.lock:
            if agent.reserved:
                self.lost(agent, f"{agent.name}: a call got lost")
            self.settle(agent, None)
            # The tokens up to the last answer are known, and the provider has them in
            # its cache. New text has at most one token for each byte.
            before, known = agent.known
            new = max(size - before, 0) + EXTRA_TOKENS
            agent.size = size
            fresh, cached, write, output = PRICES[agent.model]
            prompt = (known * cached + new * max(fresh, write)) / 1e6
            left = self.money_left()
            limit = min(ANSWER_TOKENS, int((left - prompt) / output * 1e6))
            turns = LAST_CALLS + 1
            if agent.limit is not None:
                turns = agent.limit - agent.calls
            if limit < LEAST_TOKENS or turns <= 0 or self.over() or agent.post:
                agent.stopped = True
                return {"stop": True}
            # A usual call, and the prompt that grows with each of them.
            usual = prompt + LEAST_TOKENS * output / 1e6
            usual = max(usual, agent.cost / max(agent.calls, 1))
            agent.calls += 1
            agent.reserved = prompt + limit * output / 1e6
            agent.asked = time.monotonic()
            agent.last = turns <= LAST_CALLS or left < (LAST_CALLS + 1) * usual
            only, text = self.last_turns(agent) if agent.last else (None, None)
            think = not agent.last and not agent.cut_off
            answer = {"max_tokens": limit, "only": only, "text": text}
            return answer | {"think": think}

    def last_turns(self, agent: Agent) -> tuple[list[str], str]:
        return ["save", "post"], "Your last turns: use save and post now."

    def lost(self, agent: Agent, error: str) -> None:
        """A call was lost and we cannot know its price."""
        self.failure = self.failure or Failed(error)

    def settle(self, agent: Agent, call: dict | None) -> None:
        """Count one finished call. If a call was lost and we cannot know its price, it
        counts at its highest price. With `call` None, the runner stopped the call at a
        limit: it has the highest price too, but the run is valid."""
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
            error = (call or {}).get("error") or ""
            if row["output"] or row["input"]:
                row["cost"] = price(agent.model, row)
                self.spent += row["cost"]
                parts = ("input", "cacheRead", "cacheWrite", "output")
                agent.known = (agent.size, sum(row[k] for k in parts))
            else:
                row["cost"] = 0.0 if NOT_SENT.search(error) else agent.reserved
                self.wasted += row["cost"]
                if call and row["cost"]:
                    self.lost(agent, f"{agent.name}: {error}")
            agent.cost += row["cost"]
            agent.spent += row["cost"]
            agent.reserved = 0.0
            agent.error = call.get("error") if call else None
            agent.cut_off = row["reason"] == "length"
            self.calls.append(row)
            if call and not row["output"] and not row["cost"]:
                agent.calls -= 1  # it did not start, so it does not count

    # Tools

    def log(self, kind: str, **detail) -> None:
        self.events.append({"minute": self.minute(), "kind": kind, **detail})

    def use(self, agent: Agent, name: str, args: dict) -> dict:
        """Run one tool. The model gets a clear message if it made a mistake."""
        try:
            if self.submitted or agent.post:
                raise ValueError("your work has ended")
            if agent.last and name == "bash":
                raise ValueError("no turns left for this, use save and post now")
            return getattr(self, f"_{name}")(agent, args)
        except (ValueError, OSError, subprocess.TimeoutExpired) as error:
            if name == "post":
                agent.refused = str(error)
            return {"ok": False, "text": str(error)}

    def _bash(self, agent: Agent, args: dict) -> dict:
        seconds = max(min(SECONDS, agent.time_left()), 0.1)
        text = agent.box.run(args["command"], seconds)
        return {"ok": True, "text": text + self.left(agent)}

    def left(self, agent: Agent) -> str:
        """What the agent sees about its limits after each command."""
        money, minutes = max(self.money_left(), 0), self.time_left() / 60
        return f"\n[left: ${money:.2f} of ${self.money:.2f}, {minutes:.0f} minutes]"

    def _save(self, agent: Agent, args: dict) -> dict:
        now = agent.box.snapshot()
        files = agent.box.changed(agent.box.original, now)
        if not files:
            raise ValueError("not saved: there is no change in /app")
        patch = agent.box.patch(files, now)
        self.in_time(agent)
        if self.programs and patch == self.programs[-1]["source"]:
            raise ValueError("this is already the saved version")
        self.program(agent.name, patch)
        return {"ok": True, "text": f"Saved as version {len(self.programs)}."}

    def in_time(self, agent: Agent) -> None:
        """Git needs seconds, and nothing counts after the end."""
        if self.over() or agent.time_left() <= 0:
            raise ValueError("the time is over")

    def program(self, author: str, patch: str) -> None:
        """A version of the whole project. The last one is judged."""
        self.programs.append(
            {"author": author, "source": patch, "minute": self.minute()}
        )
        self.log("program", number=len(self.programs), author=author)

    def _post(self, agent: Agent, args: dict) -> dict:
        if not self.programs:
            raise ValueError("there is no saved version, use save first")
        self.submitted = True
        agent.post = self.short(args)
        return {"ok": True, "text": "sent", "end": True}

    @staticmethod
    def short(post: dict) -> dict:
        limits = {"summary": SUMMARY, "text": TEXT_LENGTH}
        return {key: text[: limits.get(key, PROOF)] for key, text in post.items()}

    # The run

    def play(self) -> str:
        agent = self.agent("alone", self.model, SOLO_RULES)
        agent.box = Workspace(self.task)
        agent.begin("alone", None)
        agent.work(self.task.statement)
        return "submitted" if self.submitted else "limit"

    def agent(self, name: str, model: str, rules: str) -> Agent:
        agent = Agent(self, name, model, rules)
        with self.lock:
            self.agents[name] = agent
        return agent

    def go(self) -> dict:
        """Run to the end. Returns the summary, the calls, the events and programs."""
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self.server.daemon_threads = False  # so that close waits for running tools
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        end = "failed"
        try:
            end = self.play()
        except Failed as error:
            self.failure = self.failure or error
        finally:
            minutes = self.minute()
            self.server.shutdown()
            self.server.server_close()
            for agent in self.agents.values():
                agent.clean()
        return {
            "end": "failed" if self.failure else end,
            "error": str(self.failure) if self.failure else None,
            "money": self.spent,
            "wasted": self.wasted,
            "minutes": minutes,
            "calls": self.calls,
            "events": self.events,
            "programs": self.programs,
        }


def _handler(run: Run):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            _, name, talk, action, *names = self.path.split("/")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            agent = run.agents[name]
            with agent.turn:
                if int(talk) != agent.talks:  # its process was stopped
                    answer = {"stop": True, "ok": False, "text": "stopped"}
                elif action == "request":
                    answer = run.allow(agent, body["size"])
                elif action == "usage":
                    run.settle(agent, body)
                    answer = {}
                else:
                    answer = run.use(agent, names[0], body)
            data = json.dumps(answer).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the runner stopped this agent during its command

        def log_message(self, *args):
            pass

    return Handler
