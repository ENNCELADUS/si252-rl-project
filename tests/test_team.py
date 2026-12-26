"""Full runs with the real pi and a fake provider. No test calls a paid API."""

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from test_sandbox import works

from cheap_teams import team
from cheap_teams.arena import BOTH, routine
from cheap_teams.lead import (
    ACTIONS,
    CAPS,
    FULL,
    PREPARE,
    READ,
    REST,
    SHORT,
    STOP,
    TEST,
    WRITE,
    allowed,
)

pytestmark = pytest.mark.skipif(
    not works() or not shutil.which("pi"), reason="needs bubblewrap and pi"
)
CODE = "#include <bits/stdc++.h>\nint main() { std::cout << 1; }\n"
PROBLEM = team.Problem("p", "Print 1.", 256)
USAGE = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}


def tool(name, **args):
    return name, args


MAKE = tool("write", path="main.cpp", content=CODE)
SAVE = tool("save", file="main.cpp")
RUN = tool("bash", command="g++ main.cpp -o a && ./a")


def post(verdict="none", **extra):
    return tool("post", verdict=verdict, summary="In short.", text="My idea.", **extra)


BUG = post("bug", input="7", expected="1", actual="2")
ESTIMATES = team.Estimates(
    cost=np.full((3, 4), 0.001),
    read=np.full((3, 3), 0.0),
    minutes=np.full((3, 4), 0.1),
    calls=np.tile(CAPS * 0.75, (3, 1)),
)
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


def plan(*steps):
    """A controller that takes these steps, if they are allowed, and then submits."""
    left = [*steps, ACTIONS[STOP]]

    def controller(view):
        index = ACTIONS.index(left.pop(0))
        assert allowed(view)[0, index]
        return np.array([index])

    return controller


def start(tmp_path, side="rl", controller=None, **extra):
    if side in team.ALONE:
        return team.Run(PROBLEM, side, tmp_path / "log").go()
    controller = controller or plan((WRITE, REST, REST))
    log = tmp_path / "log"
    return team.Run(PROBLEM, side, log, controller, ESTIMATES, **extra).go()


def events(result, kind):
    return [e for e in result["events"] if e["kind"] == kind]


def last_text(body):
    return json.dumps(body["messages"][-1])


def test_a_full_loop_of_the_team(provider, tmp_path):
    script, seen = provider
    better = CODE + "// better"
    script[team.LEAD_MODEL] = [
        [MAKE, SAVE],
        post(),
        [tool("write", path="main.cpp", content=better), SAVE],
        post(),
    ]
    slow = tool("write", path="slow.cpp", content="slow 1")
    fixed = tool("write", path="slow.cpp", content="slow 2")
    keep = tool("save", file="slow.cpp")
    script[team.WORKERS["qwen"]] = [[slow, keep], post(), [fixed, keep], BUG]
    script[team.WORKERS["qwen"]] += [tool("bash", command="cat team/*"), post("no_bug")]
    make = [tool("write", path=f, content=f"# {f}") for f in ("small.py", "large.py")]
    kits = [tool("save", file=f) for f in ("small.py", "large.py")]
    script[team.WORKERS["gemma"]] = [[*make, *kits], post(), post("no_bug")]
    controller = plan(
        (WRITE, PREPARE, PREPARE),
        (REST, TEST, TEST),
        (FULL, REST, REST),
        (REST, REST, READ),
    )
    asked = []

    def rule(view):
        asked.append(view)
        return np.array([STOP])

    result = start(tmp_path, controller=controller, rule=rule)
    assert (result["end"], result["error"]) == ("submitted", None)
    assert [p["source"] for p in result["programs"]] == [CODE, better]

    # The controller and the RL rule see what happened, as in the simulator.
    state = [e["state"] for e in events(result, "decision")]
    assert [(s["has_program"], s["slow"], s["inputs"]) for s in state[:2]] == [
        (False, False, False),
        (True, True, True),
    ]
    assert state[2]["bug"] == [0, 0, 1] and state[2]["no_bug"] == [0, 1, 0]
    assert state[3]["bug"] == [0, 0, 0] and state[3]["past_bugs"] == 1
    assert state[4]["no_bug"] == [0, 0, 1]
    assert state[4]["calls_left"] == team.CALLS - len(seen)
    assert len(asked) == 5 and events(result, "decision")[0]["rule"] == ACTIONS[STOP]

    bodies = {}
    for _, _, body in seen:
        bodies.setdefault(body["model"], []).append(body)
    lead = bodies[team.LEAD_MODEL]
    fix = last_text(lead[2])
    # The lead keeps its history, and gets the full posts of both testers.
    assert "Print 1." in json.dumps(lead[2]["messages"]) and "Print 1." not in fix
    assert "input:\\n7" in fix and "My idea." in fix and "gemma" in fix
    qwen = bodies[team.WORKERS["qwen"]]
    # A tester does not get the idea of the lead, unless it must read.
    test, read = last_text(qwen[2]), last_text(qwen[4])
    assert "Print 1." in test and "My idea." not in test and "slow.cpp" in test
    assert "Print 1." in read and "My idea." in read
    # The repaired slow program is there in the next steps.
    assert "slow 2" in last_text(qwen[5]) and "slow 1" not in last_text(qwen[5])
    assert "// better" in last_text(qwen[5])


def test_all_agents_have_the_same_tools(provider, tmp_path):
    script, seen = provider
    for model in team.WORKERS.values():
        script[model] = [post()]
    for side in ("gpt", "solo", "fixed", "rl"):
        script[team.GPT if side == "gpt" else team.LEAD_MODEL] = [MAKE, SAVE, post()]
        controller = plan((WRITE, PREPARE, PREPARE))
        result = start(tmp_path / side, side, controller)
        assert (result["end"], result["error"]) == ("submitted", None)
        assert len(result["programs"]) == 1
    tools = {
        json.dumps(sorted(t.get("function", t)["name"] for t in body["tools"]))
        for _, _, body in seen
    }
    assert tools == {json.dumps(["bash", "edit", "post", "read", "save", "write"])}


def test_requests_and_prices(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [[MAKE, SAVE], post()]
    script[team.WORKERS["gemma"]] = script[team.WORKERS["qwen"]] = [post()]
    result = start(tmp_path, controller=plan((WRITE, PREPARE, PREPARE)))
    for _, key, body in seen:
        model, lead = body["model"], body["model"] == team.LEAD_MODEL
        routing = {"only": [team.PROVIDERS[model]], "allow_fallbacks": False}
        assert body["provider"] == routing and body["service_tier"] == "default"
        assert body["max_tokens"] == (64_000 if lead else 32_000)
        qwen = model == team.WORKERS["qwen"]
        thoughts = {"max_tokens": 16_000} if qwen else {"effort": "high"}
        assert body["reasoning"] == thoughts and key == "Bearer test-key"
    assert len(result["calls"]) == len(seen) == 4 and result["wasted"] == 0
    expected = sum((1000 * i + 100 * o) / 1e6 * n for i, o, n in (
        (0.098, 0.294, 2), (0.075, 0.225, 1), (0.03, 0.13, 1)))  # fmt: skip
    assert result["money"] == pytest.approx(expected)
    assert any((tmp_path / "log/gemma-1").rglob("*.jsonl"))


def test_the_lead_does_not_pay_twice_for_its_own_report(provider, tmp_path):
    script, seen = provider
    own = post("bug", input="own case", expected="1", actual="2")
    script[team.LEAD_MODEL] = [[MAKE, SAVE], post(), own, SAVE, post()]
    script[team.WORKERS["gemma"]] = [BUG]
    controller = plan((WRITE, REST, REST), (TEST, TEST, REST), (SHORT, REST, REST))
    assert start(tmp_path, controller=controller)["error"] is None
    fix = [b for *_, b in seen if b["model"] == team.LEAD_MODEL][3]
    assert "own case" in json.dumps(fix["messages"][:-1])
    assert "own case" not in last_text(fix) and "input:\\n7" in last_text(fix)


def test_the_lead_can_reject_a_wrong_report(provider, tmp_path):
    script, _ = provider
    script[team.LEAD_MODEL] = [[MAKE, SAVE], post(), SAVE, post()]
    script[team.WORKERS["qwen"]] = [BUG]
    controller = plan((WRITE, REST, REST), (REST, REST, TEST), (FULL, REST, REST))
    result = start(tmp_path, controller=controller)
    assert [p["source"] for p in result["programs"]] == [CODE]
    state = events(result, "decision")[-1]["state"]
    assert state["bug"] == [0, 0, 0] and state["past_bugs"] == 1


def test_save_and_the_runner_never_check_a_program(provider, tmp_path):
    script, _ = provider
    broken = tool("write", path="main.cpp", content="int main( {")
    script[team.LEAD_MODEL] = [[broken, SAVE], post()]
    result = start(tmp_path, "solo")
    assert result["end"] == "submitted"
    assert [p["source"] for p in result["programs"]] == ["int main( {"]


def test_a_job_has_its_own_call_limit(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(team, "CAPS", np.array([4, 8, 10, 3]))
    script, seen = provider
    look = tool("bash", command="true")
    script[team.LEAD_MODEL] = [MAKE, look, look, SAVE, post()]
    script[team.WORKERS["qwen"]] = [look]
    controller = plan((WRITE, REST, REST), (REST, REST, TEST))
    result = start(tmp_path, controller=controller)
    assert result["end"] == "submitted" and len(result["programs"]) == 1
    lead, tester = events(result, "job")
    assert (lead["calls"], lead["posted"], lead["saved"]) == (4, False, True)
    assert (tester["calls"], tester["posted"]) == (3, False)
    # A tester without a post counts as "no verdict".
    assert events(result, "decision")[-1]["state"]["none"] == [0, 0, 1]
    names = [[t["function"]["name"] for t in b["tools"]] for _, _, b in seen]
    assert [len(n) for n in names] == [6, 6, 2, 2, 6, 6, 1]
    assert seen[-1][2]["tool_choice"]["function"]["name"] == names[-1][0] == "post"
    assert set(names[2]) == {"save", "post"}
    assert seen[2][2]["tool_choice"] == "required"
    assert seen[2][2]["reasoning"] == {"effort": "none"}
    assert "no turns left for this" in json.dumps(seen[3][2]["messages"])


def test_last_turns_of_a_worker_that_prepares(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(team, "CAPS", np.array([4, 8, 4, 3]))
    script, seen = provider
    script[team.LEAD_MODEL] = [MAKE, SAVE, post()]
    slow = tool("write", path="slow.cpp", content="slow")
    look = tool("bash", command="true")
    script[team.WORKERS["qwen"]] = [slow, look, tool("save", file="slow.cpp"), post()]
    script[team.WORKERS["gemma"]] = [look]
    start(tmp_path, controller=plan((WRITE, PREPARE, PREPARE)))

    def last(worker):
        bodies = [b for _, _, b in seen if b["model"] == team.WORKERS[worker]][2:]
        return [([t["function"]["name"] for t in b["tools"]], b) for b in bodies]

    assert [names for names, _ in last("qwen")] == [["save"], ["post"]]
    assert last("qwen")[0][1]["tool_choice"]["function"] == {"name": "save"}
    assert "save slow.cpp now" in last_text(last("qwen")[0][1])
    # Gemma wrote no file, so there is nothing to save.
    assert [names for names, _ in last("gemma")] == [["post"], ["post"]]


def test_last_turns_with_two_files(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(team, "CAPS", np.array([4, 8, 3, 3]))
    script, seen = provider
    script[team.LEAD_MODEL] = [MAKE, SAVE, post()]
    files = ("small.py", "large.py")
    make = [tool("write", path=f, content=f"# {f}") for f in files]
    script[team.WORKERS["gemma"]] = [make, *(tool("save", file=f) for f in files)]
    result = start(tmp_path, controller=plan((WRITE, PREPARE, REST)))
    bodies = [b for _, _, b in seen if b["model"] == team.WORKERS["gemma"]][1:]
    names = [{t["function"]["name"] for t in b["tools"]} for b in bodies]
    assert names == [{"save", "post"}, {"save"}]
    assert "save small.py and large.py now" in last_text(bodies[0])
    assert "save large.py now" in last_text(bodies[1])
    assert events(result, "decision")[-1]["state"]["inputs"]


def test_a_worker_thinks_less_after_a_cut_off_answer(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [CUT_OFF, [MAKE, SAVE], post()]
    look = tool("bash", command="true")
    script[team.WORKERS["qwen"]] = [CUT_OFF, look, look, post("no_bug")]
    start(tmp_path, controller=plan((WRITE, REST, REST), (REST, REST, TEST)))
    lead, qwen = {"effort": "high"}, {"max_tokens": team.QWEN_THOUGHTS}
    thoughts = [b["reasoning"] for _, _, b in seen]
    assert thoughts == [lead] * 3 + [qwen, {"effort": "none"}, qwen, qwen]
    after = seen[4][2]
    assert "one concrete test" in last_text(after) and len(after["tools"]) == 6
    assert "tool_choice" not in after


def test_a_job_ends_after_its_post(provider, tmp_path):
    """pi goes on if the other tools of the answer do not end the work."""
    script, seen = provider
    look = tool("bash", command="true")
    script[team.LEAD_MODEL] = [[MAKE, SAVE, look, post()]]
    result = start(tmp_path)
    assert result["end"] == "submitted" and len(seen) == len(result["calls"]) == 1


def test_a_tester_cannot_change_the_program(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [MAKE, SAVE, post()]
    change = tool("write", path="team/main.cpp", content="skeleton")
    look = tool("bash", command="echo x > team/main.cpp; cat team/main.cpp")
    script[team.WORKERS["qwen"]] = [change, look, post("no_bug")]
    start(tmp_path, controller=plan((WRITE, REST, REST), (REST, REST, TEST)))
    text = json.dumps(seen[-1][2])
    assert "EACCES" in text and "Permission denied" in text
    assert "int main" in last_text(seen[-1][2])


@pytest.mark.parametrize("change", ["rm", "echo x > a; mv -f a", "ln -sf /dev/zero"])
def test_a_verdict_about_another_program_does_not_count(provider, tmp_path, change):
    script, seen = provider
    script[team.LEAD_MODEL] = [MAKE, SAVE, post()]
    swap = tool("bash", command=f"{change} team/main.cpp")
    look = tool("bash", command="cat team/main.cpp")
    script[team.WORKERS["qwen"]] = [swap, post("no_bug"), look, post("no_bug")]
    result = start(tmp_path, controller=plan((WRITE, REST, REST), (REST, REST, TEST)))
    assert "you changed team/main.cpp" in last_text(seen[5][2])
    assert "int main" in last_text(seen[6][2])
    job = events(result, "job")[-1]
    assert job["posted"] and "you changed" in job["refused"]


def test_a_model_alone_has_only_the_limit_of_the_run(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(team, "CALLS", 25)
    script, seen = provider
    script[team.GPT] = [MAKE, SAVE, tool("bash", command="true")]
    result = start(tmp_path, "gpt")
    assert result["end"] == "limit" and len(result["programs"]) == 1
    assert len(seen) == len(result["calls"]) == 25
    names = [{t["name"] for t in body["tools"]} for _, _, body in seen]
    assert all(len(n) == 6 for n in names[:23])
    assert names[23] == names[24] == {"save", "post"}
    assert "Your last turns" in json.dumps(seen[-1][2]["input"][-1])


def test_gpt_uses_the_gateway_route(provider, tmp_path):
    script, seen = provider
    script[team.GPT] = [MAKE, SAVE, post()]
    result = start(tmp_path, "gpt")
    assert result["error"] is None and result["end"] == "submitted"
    assert {path for path, _, _ in seen} == {"/response"}
    body = seen[0][2]
    # Here the money is the limit: $0.50 pays for less than 50,000 tokens.
    assert 45_000 < body["max_output_tokens"] < 50_000
    assert body["reasoning"]["effort"] == "high" and "provider" not in body
    assert result["money"] == pytest.approx(3 * (1000 * 2 + 100 * 10) / 1e6)


def test_deepseek_directs(provider, tmp_path):
    script, seen = provider
    first, test = ACTIONS.index((WRITE, REST, REST)), ACTIONS.index((REST, TEST, REST))
    script[team.LEAD_MODEL] = [
        tool("direct", number=first),
        [MAKE, SAVE],
        post(),
        tool("direct", number=test),
        tool("direct", number=999),  # two bad answers: the routine tests with both
        "I do not know.",
        tool("direct", number=STOP),
    ]
    script[team.WORKERS["gemma"]] = script[team.WORKERS["qwen"]] = [post("no_bug")]
    result = start(tmp_path, "lead", routine(BOTH, clean=2))
    assert (result["end"], result["error"]) == ("submitted", None)
    taken = [e["action"] for e in events(result, "decision")]
    assert taken == [
        (WRITE, REST, REST),
        (REST, TEST, REST),
        (REST, TEST, TEST),
        ACTIONS[STOP],
    ]
    asked = [b for _, _, b in seen if len(b["tools"]) == 1]
    assert len(asked) == 5
    # In its other jobs, it has the same tools as every other agent.
    assert {len(b["tools"]) for _, _, b in seen} == {1, 6}
    assert all(b["tools"][0]["function"]["name"] == "direct" for b in asked)
    assert all(b["reasoning"] == {"effort": "high"} for b in asked)
    # It must see all posts of the workers, and only the steps that are allowed.
    text = last_text(asked[2])
    assert "gemma-1" in text and "My idea." in text
    assert "Print 1." in last_text(asked[0]) and f"{test}: gemma" in last_text(asked[1])
    assert f"{test}: gemma" not in last_text(asked[0])
    # Its decisions count as calls.
    state = events(result, "decision")[1]["state"]
    assert state["calls_left"] == team.CALLS - 3 - 2


def test_without_a_program_the_slow_one_counts(provider, tmp_path):
    script, _ = provider
    script[team.LEAD_MODEL] = [post()]
    slow = tool("write", path="slow.cpp", content="slow")
    script[team.WORKERS["qwen"]] = [[slow, tool("save", file="slow.cpp")], post()]
    result = start(tmp_path, controller=plan((WRITE, REST, PREPARE)))
    assert result["end"] == "submitted"
    assert result["programs"] == [{"author": "qwen", "source": "slow"}]


def test_the_reserve_covers_text_with_one_token_for_each_byte(tmp_path):
    run = team.Run(PROBLEM, "gpt", tmp_path / "log")
    agent = team.Agent(run, "lead", team.LEAD, team.GPT, "")
    agent.begin(WRITE, 80, 2)
    try:
        run.allow(agent, 10_000)
        assert agent.reserved >= (10_000 * 2.5 + 1000 * 10) / 1e6
        usage = {"input": 4000, "output": 300}
        run.settle(agent, {"usage": usage, "reason": "stop"})
        run.spent = team.MONEY - 0.04
        limit = run.allow(agent, 12_000)["max_tokens"]
        # The last prompt and answer are known, and 2,000 bytes are new.
        most = (6300 * 2.5 + limit * 10) / 1e6
        assert 1000 <= limit and most <= agent.reserved <= 0.04
    finally:
        run.settle(agent, {"usage": usage, "reason": "stop"})
        shutil.rmtree(agent.root)


def test_the_thoughts_of_qwen_fit_in_a_small_answer(tmp_path):
    """The provider refuses a budget that is not smaller than the token limit."""
    run = team.Run(PROBLEM, "solo", tmp_path / "log")
    agent = team.Agent(run, "qwen-1", team.QWEN, team.WORKERS["qwen"], "")
    agent.begin(TEST, 8, 1)
    try:
        run.spent = team.MONEY - 0.001
        answer = run.allow(agent, 1000)
        assert 1000 <= answer["max_tokens"] < team.QWEN_THOUGHTS
        assert 0 < answer["budget"] < answer["max_tokens"]
    finally:
        agent.reserved = 0.0
        shutil.rmtree(agent.root)


def test_the_runner_gets_the_size_of_each_prompt(provider, tmp_path, monkeypatch):
    script, seen = provider
    steps = [MAKE, RUN, SAVE, tool("read", path="main.cpp"), post()]
    script[team.LEAD_MODEL], script[team.GPT] = [*steps], [*steps]
    sizes, allow = [], team.Run.allow

    def record(run, agent, size):
        sizes.append(size)
        return allow(run, agent, size)

    monkeypatch.setattr(team.Run, "allow", record)
    for side in ("solo", "gpt"):
        assert start(tmp_path / side, side)["error"] is None
    assert len(sizes) == len(seen) == 10
    for size, (_, _, body) in zip(sizes, seen, strict=True):
        items = body.get("messages") or body["input"]
        own = ("reasoning", "function_call")
        new = [i for i in items if i.get("role") != "assistant"]
        new = [i for i in new if i.get("type") not in own]
        text = json.dumps([new, body["tools"]], ensure_ascii=False)
        assert size >= len(json.dumps(json.loads(text), separators=(",", ":")))


def test_money_limit_ends_the_run(provider, tmp_path, monkeypatch):
    script, seen = provider
    monkeypatch.setattr(team, "MONEY", 0.0025)
    script[team.LEAD_MODEL] = [MAKE, SAVE, tool("bash", command="true")]
    result = start(tmp_path, "solo")
    assert result["end"] == "limit" and len(result["programs"]) == 1
    assert result["money"] <= 0.0025 and len(result["calls"]) == len(seen)
    assert seen[-1][2]["max_tokens"] < seen[0][2]["max_tokens"]


def test_time_limit_ends_the_run(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(team, "MINUTES", 0.08)
    provider[0][team.LEAD_MODEL] = [tool("bash", command="sleep 20")]
    short = ESTIMATES._replace(minutes=ESTIMATES.minutes * 0)
    log = tmp_path / "log"
    result = team.Run(PROBLEM, "fixed", log, routine(BOTH), short).go()
    assert result["end"] == "limit" and result["minutes"] < 0.3


def test_an_agent_can_go_on_after_a_cut_off_answer(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [CUT_OFF, [MAKE, SAVE], "Done.", post()]
    assert start(tmp_path)["end"] == "submitted"
    assert "was cut off" in last_text(seen[1][2])
    assert "not finished" in last_text(seen[3][2])


def test_provider_error_fails_the_run(provider, tmp_path):
    provider[0][team.LEAD_MODEL] = [None]
    result = start(tmp_path)
    assert result["end"] == "failed" and result["error"]
    assert result["money"] == result["wasted"] == 0  # a refused call is free


def test_lost_connection_costs_nothing(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(team, "RETRY", {"maxRetries": 1, "baseDelayMs": 10})
    monkeypatch.setattr(
        team.Run, "base_url", lambda run, model: "http://127.0.0.1:59999"
    )
    result = start(tmp_path)
    assert result["end"] == "failed" and len(result["calls"]) == 2
    assert result["money"] == result["wasted"] == 0


def test_lost_answer_fails_the_run_at_its_highest_price(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [MAKE, SAVE, LOST, post()]
    result = start(tmp_path)
    assert result["end"] == "failed" and len(seen) == 3
    assert result["wasted"] > team.ANSWER_TOKENS * 0.294 / 1e6


def test_tools_of_one_answer_keep_their_order(provider, tmp_path):
    late = tool("write", path="main.cpp", content=CODE + "// late")
    provider[0][team.LEAD_MODEL] = [[MAKE, SAVE, post(), late, SAVE]]
    result = start(tmp_path, "solo")
    assert result["end"] == "submitted"
    assert [p["source"] for p in result["programs"]] == [CODE]


def test_mistakes_get_a_message(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [
        post(),
        tool("read", path="../spec.json"),
        tool("bash", command="ln -s ../spec.json link; ln -s ../new new"),
        tool("read", path="link"),
        tool("write", path="new", content="x"),
        tool("read", path="~/spec.json"),
        tool("edit", path=" ", edits=[{"oldText": "a", "newText": "b"}]),
        tool("read", path="file:///proc/self/environ"),
        tool("save", file="../spec.json"),
        [tool("write", path="b.cpp", content=CODE), tool("save", file="b.cpp")],
        post("bug", input="7"),
        [MAKE, SAVE],
        SAVE,
        post(),
    ]
    result = start(tmp_path, "solo")
    assert result["error"] is None and result["end"] == "submitted"
    assert len(result["programs"]) == 1
    last = json.dumps(seen[-1][2])
    assert last.count("only use files in your folder") == 5 and "baseUrl" not in last
    for message in (
        "use save first",
        "there is no file",
        "must have the name main.cpp",
        "Fill the field expected and actual, or use none",
        "give a file in path",
        "already the current program",
    ):
        assert message in last


def test_jobs_can_save_only_their_own_files(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [
        [MAKE, SAVE],
        post(),
        [tool("write", path="main.cpp", content="new"), SAVE],
        post("no_bug"),
    ]
    script[team.WORKERS["gemma"]] = [[MAKE, SAVE], post("no_bug")]
    controller = plan((WRITE, REST, REST), (TEST, TEST, REST))
    result = start(tmp_path, controller=controller)
    assert [p["source"] for p in result["programs"]] == [CODE]
    texts = json.dumps([body["messages"] for _, _, body in seen])
    assert "this job does not change the program" in texts
    assert "you can only save your file small.py or large.py" in texts


def test_a_model_alone_ends_only_at_a_limit(provider, tmp_path, monkeypatch):
    """A lead of a team gets a new job after some cut off answers, so a model alone
    must also be able to go on."""
    monkeypatch.setattr(team, "CALLS", 9)
    script, seen = provider
    script[team.LEAD_MODEL] = [CUT_OFF] * 5 + [[MAKE, SAVE], "Done."]
    result = start(tmp_path, "solo")
    assert result["end"] == "limit" and len(result["programs"]) == 1
    assert len(seen) == 9


def test_only_a_complete_prepare_job_makes_files(provider, tmp_path):
    """As in the simulator: no file from a failed prepare job or from a test job."""
    script, seen = provider
    script[team.LEAD_MODEL] = [[MAKE, SAVE], post()]
    large = tool("write", path="large.py", content="# large")
    slow = tool("write", path="slow.cpp", content="slow")
    script[team.WORKERS["gemma"]] = [[large, tool("save", file="large.py")], post()]
    script[team.WORKERS["qwen"]] = [
        [slow, tool("save", file="slow.cpp")],
        post("no_bug"),
    ]
    controller = plan((WRITE, PREPARE, REST), (REST, REST, TEST))
    result = start(tmp_path, controller=controller)
    assert result["error"] is None
    state = events(result, "decision")[-1]["state"]
    assert (state["slow"], state["inputs"]) == (False, False)
    texts = [json.dumps(b["messages"]) for _, _, b in seen]
    assert not any("team/large.py" in text for text in texts)
    assert "nobody prepared slow.cpp" in texts[-1]


def test_a_job_with_many_saves_is_one_program_for_the_controller(provider, tmp_path):
    script, _ = provider
    better = tool("write", path="main.cpp", content=CODE + "// better")
    script[team.LEAD_MODEL] = [[MAKE, SAVE, better, SAVE], post()]
    result = start(tmp_path)
    assert len(result["programs"]) == 2
    assert events(result, "decision")[-1]["state"]["programs"] == 1


def test_posts_have_length_limits_and_keep_the_proof(provider, tmp_path):
    script, seen = provider
    script[team.LEAD_MODEL] = [
        [MAKE, SAVE],
        post("bug", input="i", expected="e", actual="a"),  # not a test job
        post("no_bug"),
    ]
    big = post("bug", input="7" * 9000, expected="right output", actual="wrong one")
    script[team.WORKERS["gemma"]] = [big]
    script[team.WORKERS["qwen"]] = ["x" * 20_000]
    controller = plan((WRITE, REST, REST), (REST, TEST, TEST), (FULL, REST, REST))
    result = start(tmp_path, controller=controller)
    assert result["error"] is None
    fix = last_text(seen[-1][2])
    assert "right output" in fix and "wrong one" in fix
    assert "x" * 100 in fix and "x" * 6001 not in fix
    assert "lead, verdict: bug" not in fix


def test_the_lead_cannot_direct_during_another_job(provider, tmp_path):
    """Its history has calls of direct, so it can try one."""
    script, _ = provider
    write = tool("direct", number=ACTIONS.index((WRITE, REST, REST)))
    script[team.LEAD_MODEL] = [
        write,
        "My plan.",
        write,
        [MAKE, SAVE],
        post(),
        tool("direct", number=ACTIONS.index((TEST, REST, REST))),
        "",
        "",
        "",
        "",
        tool("direct", number=STOP),
    ]
    result = start(tmp_path, "lead", routine(BOTH))
    assert (result["end"], result["error"]) == ("submitted", None)
    write, test = events(result, "job")
    assert write["saved"] and write["posted"]
    assert test["post"]["text"] == ""  # not the text of an earlier job
