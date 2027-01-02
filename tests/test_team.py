"""Full runs with the real pi and a fake provider. No test calls a paid API."""

import json
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_sandbox import works

from cheap_teams import team
from cheap_teams.deepswe import Task

pytestmark = pytest.mark.skipif(
    not works() or not shutil.which("pi"), reason="needs bubblewrap and pi"
)
TASK = Task("t", "Do the task.", "image", "base")
USAGE = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
CUT_OFF, LOST = "I think and", "lost"


def tool(name, **args):
    return name, args


def bash(command):
    return tool("bash", command=command)


def post(verdict="none", **extra):
    texts = {"summary": "In short.", "text": "My idea."} | extra
    return tool("post", verdict=verdict, **texts)


WRITE, SAVE = bash("write"), tool("save")


def chat(call) -> list[dict]:
    if isinstance(call, str):
        delta, reason = {"content": call}, "length" if call == CUT_OFF else "stop"
    else:
        calls = [
            {"index": n, "id": f"c{n}", "type": "function"}
            | {"function": {"name": name, "arguments": json.dumps(args)}}
            for n, (name, args) in enumerate(call if isinstance(call, list) else [call])
        ]
        delta, reason = {"tool_calls": calls}, "tool_calls"
    return [
        {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]},
        {"choices": [], "usage": USAGE},
    ]


def responses(call) -> list[dict]:
    calls = call if isinstance(call, list) else [call]
    items = [
        {"type": "function_call", "id": f"fc_{n}", "call_id": f"c{n}", "name": name}
        | {"arguments": json.dumps(args), "status": "completed"}
        for n, (name, args) in enumerate(calls)
    ]
    usage = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}
    end = {"id": "r", "status": "completed", "output": items, "usage": usage}
    events = [{"type": "response.created", "response": {"id": "r"}}]
    for n, item in enumerate(items):
        place = {"output_index": n}
        added = {"type": "response.output_item.added", "item": item | {"arguments": ""}}
        done = {"type": "response.output_item.done", "item": item}
        events += [added | place, done | place]
    return [*events, {"type": "response.completed", "response": end}]


@pytest.fixture
def provider(monkeypatch):
    """Answers with the next line of `script` for each model, and records requests. A
    function gets the request and returns the line."""
    script, seen = {}, []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                seen.append((self.path, self.headers["Authorization"], body))
                steps = script[body["model"]]
                if callable(steps):
                    step = steps(body)
                else:
                    step = steps.pop(0) if len(steps) > 1 else steps[0]
            if isinstance(step, int):
                self.send_error(step)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = (responses if self.path == "/response" else chat)(step)
            for event in events[:1] if step == LOST else events:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            if step != LOST:
                self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("LLM_API_BASE", f"{url}/start")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("GATEWAY_API_BASE", url)
    monkeypatch.setenv("GATEWAY_API_KEY", "test-key-gpt")
    yield script, seen
    server.shutdown()
    server.server_close()


class Box:
    """A project in the memory. Each command `write` makes a new version."""

    original = 0

    def __init__(self, task):
        self.version = 0

    def run(self, command, seconds):
        self.version += command == "write"
        return "[exit code 0]\nfine"

    def snapshot(self):
        return self.version

    def changed(self, start, now):
        return ["a.py"] if start != now else []

    def patch(self, files, now):
        return f"patch {now}"

    def close(self):
        pass


@pytest.fixture(autouse=True)
def box(monkeypatch):
    monkeypatch.setattr(team, "Workspace", Box)


def start(tmp_path, model=team.FLASH, money=1.0):
    return team.Run(TASK, "alone", model, tmp_path / "log", money).go()


def last_text(body):
    return json.dumps(body.get("messages", body.get("input"))[-1])


def names(body):
    return sorted((t.get("function") or t)["name"] for t in body["tools"])


@pytest.mark.parametrize("model", [team.FLASH, team.GPT])
def test_a_model_alone(provider, tmp_path, model):
    script, seen = provider
    script[model] = [SAVE, WRITE, [WRITE, SAVE], SAVE, [WRITE, SAVE], post()]
    result = start(tmp_path, model)
    assert (result["end"], result["error"]) == ("submitted", None)
    assert [p["source"] for p in result["programs"]] == ["patch 2", "patch 3"]
    texts = [last_text(body) for *_, body in seen]
    assert "Do the task." in texts[0] and "no change" in texts[1]
    assert "of $1.00, 180 minutes]" in texts[2]
    assert "already the saved version" in texts[4]
    for path, key, body in seen:
        if model == team.GPT:
            assert (path, key) == ("/response", "Bearer test-key-gpt")
            assert body["max_output_tokens"] <= team.ANSWER_TOKENS
            assert body["reasoning"]["effort"] == "high"
        else:
            assert (path, key) == ("/start", "Bearer test-key")
            assert body["max_tokens"] <= team.ANSWER_TOKENS
            assert body["reasoning_effort"] == "high"
        assert names(body) == ["bash", "post", "save"]
    price = team.PRICES[model]
    expected = len(seen) * (1000 * price[0] + 100 * price[3]) / 1e6
    assert result["money"] == pytest.approx(expected) and result["wasted"] == 0
    assert any((tmp_path / "log/alone").rglob("*.jsonl"))


@pytest.mark.parametrize("model, money", [(team.GPT, 0.05), (team.FLASH, 0.003)])
def test_the_last_turns_can_only_save_and_post(provider, tmp_path, model, money):
    """Near the money limit."""
    script, seen = provider

    def answer(body):
        return [SAVE, post()] if "last turns" in last_text(body) else WRITE

    script[model] = answer
    result = start(tmp_path, model, money)
    assert result["end"] == "submitted" and len(result["programs"]) == 1
    last = seen[-1][2]
    assert "last turns" in last_text(last)
    if model == team.GPT:  # the same tools as before, so that its cache stays
        assert names(last) == ["bash", "post", "save"]
        choice = last["tool_choice"]
        assert (choice["type"], choice["mode"]) == ("allowed_tools", "required")
        assert [tool["name"] for tool in choice["tools"]] == ["save", "post"]
    else:
        assert names(last) == ["post", "save"] and last["tool_choice"] == "required"


def test_the_money_limit_ends_the_run(provider, tmp_path):
    script, seen = provider
    script[team.GPT] = [WRITE]
    result = start(tmp_path, team.GPT, 0.05)
    assert (result["end"], result["error"]) == ("limit", None)
    assert 0 < result["money"] <= 0.05 and len(seen) > 3


def test_the_money_limit_after_a_refused_call_is_not_an_error(provider, tmp_path):
    script, _ = provider
    run = team.Run(TASK, "alone", team.FLASH, tmp_path / "log", 1.0)
    steps = [WRITE, 429]

    def step(body):
        if len(steps) == 1:
            run.money = 0.0  # as if the other workers had used the rest
        return steps.pop(0)

    script[team.FLASH] = step
    result = run.go()
    assert (result["end"], result["error"], steps) == ("limit", None, [])


def test_the_time_limit_ends_the_run(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(team.Run, "minutes", 0.1)
    script, _ = provider
    script[team.FLASH] = [WRITE]
    result = start(tmp_path)
    assert result["end"] == "limit" and result["minutes"] < 0.5


def test_nothing_is_saved_after_the_end(provider, tmp_path, monkeypatch):
    """A slow tool of a stopped agent ends before the next job of the agent starts."""
    monkeypatch.setattr(team.Run, "minutes", 0.05)

    def slow(box, files, now):
        time.sleep(5)
        return "late"

    monkeypatch.setattr(Box, "patch", slow)
    script, _ = provider
    script[team.FLASH] = [[WRITE, SAVE], post()]
    result = start(tmp_path)
    assert result["end"] == "limit" and not result["programs"]
    assert result["minutes"] > 0.08


def test_an_agent_can_go_on_after_a_cut_off_answer(provider, tmp_path):
    script, seen = provider
    script[team.FLASH] = [CUT_OFF, "I am done.", [WRITE, SAVE], post()]
    assert start(tmp_path)["end"] == "submitted"
    assert "was cut off" in last_text(seen[1][2])
    assert seen[1][2]["reasoning_effort"] == "none"
    assert "not finished" in last_text(seen[2][2])


def test_the_reserve_covers_text_with_one_token_for_each_byte(provider, tmp_path):
    run = team.Run(TASK, "alone", team.GPT, tmp_path / "log", 1.0)
    agent = run.agent("alone", team.GPT, "rules")
    agent.begin("alone", None)
    answer = run.allow(agent, 20_000)
    used = {"input": 0, "cacheRead": 0, "cacheWrite": 20_000 + team.EXTRA_TOKENS}
    used["output"] = answer["max_tokens"]
    assert team.price(team.GPT, used) <= agent.reserved + 1e-9 <= 1.0 + 1e-9
    agent.clean()


def test_a_provider_error_fails_the_run(provider, tmp_path):
    script, _ = provider
    script[team.FLASH] = [400]
    result = start(tmp_path)
    assert result["end"] == "failed" and "400" in result["error"]
    assert result["money"] == result["wasted"] == 0


@pytest.mark.parametrize("model", [team.FLASH, team.GPT])
def test_a_refused_call_is_free_and_sent_again(provider, tmp_path, model):
    script, _ = provider
    script[model] = [429, bash("write"), tool("save"), post()]
    result = start(tmp_path, model)
    assert result["end"] == "submitted" and result["wasted"] == 0


def test_a_lost_call_counts_its_highest_price(provider, tmp_path):
    script, _ = provider
    script[team.FLASH] = [LOST]
    result = start(tmp_path)
    assert result["end"] == "failed" and result["wasted"] > 0


def test_agents_get_no_secrets(provider, tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "do-not-leak")
    script, _ = provider
    script[team.FLASH] = [[WRITE, SAVE], post()]
    start(tmp_path)
    logs = [f.read_text() for f in (tmp_path / "log").rglob("*") if f.is_file()]
    assert logs and not any("do-not-leak" in x or "test-key" in x for x in logs)
