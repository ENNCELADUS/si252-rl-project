"""Full runs with the real pi and a fake provider. No test calls a paid API."""

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_sandbox import works

from cheap_teams import team
from cheap_teams.lead import EXPLAIN, LEAD, QWEN, REPORT

pytestmark = pytest.mark.skipif(
    not works() or not shutil.which("pi"), reason="needs macOS, its sandbox and pi"
)
CODE = "#include <bits/stdc++.h>\nint main() { std::cout << 1; }\n"
PROBLEM = team.Problem("p", "Print 1.", 256)
USAGE = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}


def tool(name, **args):
    return name, args


WRITE = tool("write", path="main.cpp", content=CODE)
SAVE = tool("save", file="main.cpp", own_test="none", old_bug=False)
SUBMIT = tool("submit")
RUN = tool("bash", command="g++ main.cpp -o a && ./a")
CUT_OFF, LOST = "I think and", "lost"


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
    item = {"type": "function_call", "id": "fc_1", "call_id": "c", "name": call[0]}
    done = item | {"arguments": json.dumps(call[1]), "status": "completed"}
    usage = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}
    end = {"id": "r", "status": "completed", "output": [done], "usage": usage}
    added = item | {"arguments": ""}
    return [
        {"type": "response.created", "response": {"id": "r"}},
        {"type": "response.output_item.added", "output_index": 0, "item": added},
        {"type": "response.output_item.done", "output_index": 0, "item": done},
        {"type": "response.completed", "response": end},
    ]


@pytest.fixture
def provider(monkeypatch):
    """Answers with the next line of `script` for each model, and records requests."""
    script, seen = {}, []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers["Authorization"], body))
            steps = script[body["model"]]
            step = steps.pop(0) if len(steps) > 1 else steps[0]
            if step is None:
                self.send_error(400)
                return
            events = (responses if self.path == "/response" else chat)(step)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event in events[:1] if step == LOST else events:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            if step != LOST:
                self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(team.Run, "base_url", lambda run, model: url)
    monkeypatch.setattr(team.Run, "key", lambda run, model: "test-key")
    yield script, seen
    server.shutdown()
    server.server_close()


def test_team_with_advice(provider, tmp_path, monkeypatch):
    script, seen = provider
    told = []

    def advise(net, **state):
        told.append(state)
        return ("test", (1, 2), EXPLAIN)

    monkeypatch.setattr(team, "advise", advise)

    def task(worker):
        return {
            "worker": worker,
            "kind": "test",
            "task": "Find a bug.",
            "files": ["main.cpp"],
            "explain": worker == "gemma",
        }

    ask = tool("ask", tasks=[task("gemma"), task("qwen")], own_test="no_bug")
    # The lead tests once, and gives the verdict two times. It must count once.
    tested = tool("save", file="main.cpp", own_test="no_bug", old_bug=False)
    script[team.LEAD_MODEL] = [WRITE, RUN, tested, ask, "Done.", SUBMIT]
    compile_ = tool("bash", command="g++ main.cpp -o a && ./a && echo x > in.txt")
    bug = tool("report", text="It fails for 7.", verdict="bug", files=["in.txt"])
    script[team.WORKERS["gemma"]] = [compile_, bug]
    script[team.WORKERS["qwen"]] = [
        tool("report", text="Looks right.", verdict="no_bug", files=[])
    ]
    advisor = team.Advisor(None, 5, (0.1, 0.1, 0.1), (0, 0, 0))
    result = team.Run(PROBLEM, "advice", tmp_path / "log", advisor).go()

    assert (result["end"], result["error"]) == ("submitted", None)
    assert [p["source"] for p in result["programs"]] == [CODE]
    tests = [e for e in result["events"] if e["kind"] == "test"]
    assert [(e["member"], e["bug"], e["form"]) for e in tests] == [
        ("lead", False, REPORT),
        ("gemma", True, EXPLAIN),
        ("qwen", False, REPORT),
    ]
    assert told[0]["has_program"] is False and told[1]["programs"] == 1
    assert told[2]["bug"] == (0, 1, 0) and told[2]["last"] == EXPLAIN
    assert told[2]["no_bug"][LEAD] == told[2]["no_bug"][QWEN] == 1

    by_model = {body["model"]: body for _, _, body in seen}
    lead = json.dumps(by_model[team.LEAD_MODEL])
    assert "Advisor: ask gemma and qwen" in lead and "It fails for 7." in lead
    assert "gemma-1/in.txt" in lead
    worker = json.dumps(by_model[team.WORKERS["gemma"]])
    assert "[exit code 0]" in worker and "Advisor" not in worker
    for model, body in by_model.items():
        routing = {"only": [team.PROVIDERS[model]], "allow_fallbacks": False}
        assert body["provider"] == routing and body["service_tier"] == "default"
        lead = model == team.LEAD_MODEL
        assert body["max_tokens"] == (team.ANSWER_TOKENS if lead else 16_000)
        assert "max_completion_tokens" not in body
        assert body["reasoning"] == {"effort": "high"}
    assert all(key == "Bearer test-key" for _, key, _ in seen)

    assert len(result["calls"]) == len(seen) == 9 and result["wasted"] == 0
    expected = sum((1000 * i + 100 * o) / 1e6 * n for i, o, n in (
        (0.098, 0.294, 6), (0.075, 0.225, 2), (0.03, 0.13, 1)))  # fmt: skip
    assert result["money"] == pytest.approx(expected)
    assert any((tmp_path / "log/gemma-1").rglob("*.jsonl"))


def test_silent_worker_must_report(provider, tmp_path):
    script, seen = provider
    task = {"worker": "qwen", "kind": "test", "task": "Test it.", "explain": False}
    ask = tool("ask", tasks=[task | {"files": ["main.cpp"]}], own_test="none")
    better = tool("save", file="b.cpp", own_test="no_bug", old_bug=True)
    second = tool("write", path="b.cpp", content=CODE + "// better")
    script[team.LEAD_MODEL] = [WRITE, SAVE, ask, second, RUN, better, SUBMIT]
    report = tool("report", text="Bug for 3.", verdict="bug", files=[])
    script[team.WORKERS["qwen"]] = ["I am done.", tool("bash", command="ls"), report]
    result = team.Run(PROBLEM, "team", tmp_path / "log").go()
    assert result["end"] == "submitted"
    tests = [e for e in result["events"] if e["kind"] == "test"]
    assert [(e["member"], e["bug"], e["program"]) for e in tests] == [
        ("qwen", True, 1),
        ("lead", True, 1),
        ("lead", False, 2),
    ]
    worker = [body for _, _, body in seen if body["model"] == team.WORKERS["qwen"]]
    assert len(worker[0]["tools"]) > 1 and worker[0]["max_tokens"] == 16_000
    for body in worker[1:]:
        assert [t["function"]["name"] for t in body["tools"]] == ["report"]
        assert body["reasoning"] == {"effort": "none"}
    assert "no turns left for this" in json.dumps(worker[2])


def test_gpt_alone_uses_the_gateway_route(provider, tmp_path):
    script, seen = provider
    script[team.GPT] = [WRITE, SAVE, SUBMIT]
    result = team.Run(PROBLEM, "gpt", tmp_path / "log").go()
    assert result["error"] is None and result["end"] == "submitted"
    assert len(result["programs"]) == 1
    assert {path for path, _, _ in seen} == {"/response"}
    body = seen[0][2]
    # Here the money is the limit: $0.50 pays for less than 50,000 tokens.
    assert 45_000 < body["max_output_tokens"] < 50_000
    assert body["reasoning"]["effort"] == "high" and "provider" not in body
    assert {t["name"] for t in body["tools"]} >= {"bash", "write", "save", "submit"}
    assert "ask" not in {t["name"] for t in body["tools"]}
    assert result["money"] == pytest.approx(3 * (1000 * 2 + 100 * 10) / 1e6)


def test_money_limit_ends_the_run(provider, tmp_path, monkeypatch):
    script, seen = provider
    monkeypatch.setattr(team, "MONEY", 0.0025)
    script[team.LEAD_MODEL] = [WRITE, SAVE, tool("bash", command="true")]
    result = team.Run(PROBLEM, "team", tmp_path / "log").go()
    assert result["end"] == "limit" and len(result["programs"]) == 1
    assert result["money"] <= 0.0025 and len(result["calls"]) == len(seen)
    assert seen[-1][2]["max_tokens"] < seen[0][2]["max_tokens"]


def test_time_limit_ends_the_run(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(team, "MINUTES", 0.08)
    provider[0][team.LEAD_MODEL] = [tool("bash", command="sleep 20")]
    result = team.Run(PROBLEM, "team", tmp_path / "log").go()
    assert result["end"] == "limit" and result["minutes"] < 0.3


def test_lead_can_go_on_after_a_cut_off_answer(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [CUT_OFF, WRITE, SAVE, SUBMIT]
    assert team.Run(PROBLEM, "team", tmp_path / "log").go()["end"] == "submitted"
    assert "was cut off" in json.dumps(seen[1][2]["messages"][-1])


def test_provider_error_fails_the_run(provider, tmp_path):
    provider[0][team.LEAD_MODEL] = [None]
    result = team.Run(PROBLEM, "team", tmp_path / "log").go()
    assert result["end"] == "failed" and result["error"]
    assert result["money"] == result["wasted"] == 0  # a refused call is free


def test_lost_connection_costs_nothing(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(team, "RETRY", {"maxRetries": 1, "baseDelayMs": 10})
    monkeypatch.setattr(
        team.Run, "base_url", lambda run, model: "http://127.0.0.1:59999"
    )
    result = team.Run(PROBLEM, "team", tmp_path / "log").go()
    assert result["end"] == "failed" and len(result["calls"]) == 2
    assert result["money"] == result["wasted"] == 0


def test_lost_answer_fails_the_run_at_its_highest_price(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [WRITE, SAVE, LOST, SUBMIT]
    result = team.Run(PROBLEM, "team", tmp_path / "log").go()
    assert result["end"] == "failed" and len(seen) == 3
    assert result["wasted"] > team.ANSWER_TOKENS * 0.294 / 1e6


def test_tools_of_one_answer_keep_their_order(provider, tmp_path):
    script, seen = provider
    late = tool("write", path="b.cpp", content=CODE + "// late")
    second = tool("save", file="b.cpp", own_test="none", old_bug=False)
    script[team.LEAD_MODEL] = [[WRITE, SAVE, late, SUBMIT, second]]
    result = team.Run(PROBLEM, "team", tmp_path / "log").go()
    assert result["end"] == "submitted"
    assert [p["source"] for p in result["programs"]] == [CODE]


def test_mistakes_get_a_message(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [
        SUBMIT,
        tool("read", path="../spec.json"),
        tool("save", file="../spec.json", own_test="none", old_bug=False),
        tool("write", path="bad.cpp", content="int main( {"),
        tool("save", file="bad.cpp", own_test="none", old_bug=False),
        WRITE,
        SAVE,
        SUBMIT,
    ]
    result = team.Run(PROBLEM, "team", tmp_path / "log").go()
    assert result["error"] is None and result["end"] == "submitted"
    assert len(result["programs"]) == 1
    last = json.dumps(seen[-1][2])
    for message in (
        "use save first",
        "only use files in your folder",
        "there is no file",
        "does not compile",
    ):
        assert message in last
