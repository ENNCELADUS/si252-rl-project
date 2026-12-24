"""The gateway client, with a fake connection. No test opens a socket."""

import io
import json
from email.message import Message

import pytest

from cheap_teams import gateway
from cheap_teams.gateway import GatewayError, GatewayTimeout, Usage, complete

KEY = "test-secret"
MODELS = ["deepseek-pro", "kimi", "gpt-6.1-sol"]


class Reply(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, **headers: str):
        super().__init__(body)
        self.status = status
        self.headers = Message()
        for name, value in headers.items():
            self.headers[name.replace("_", "-")] = value


def stream(*events) -> bytes:
    lines = [": ping"] + [f"data: {json.dumps(event)}" for event in events]
    return "\n\n".join(lines).encode() + b"\n\n"


def chat(text: str, usage: dict, reason: str = "stop") -> bytes:
    deltas = [{"reasoning_content": "hidden"}, *({"content": c} for c in text)]
    return (
        stream(
            *({"choices": [{"delta": d, "finish_reason": None}]} for d in deltas),
            {"choices": [{"delta": {}, "finish_reason": reason}]},
            {"choices": [], "usage": usage},
        )
        + b"data: [DONE]\n\n"
    )


def responses(text: str, usage: dict, reason: str | None = None) -> bytes:
    kind = "incomplete" if reason else "completed"
    details = {"reason": reason} if reason else None
    end = {"status": kind, "incomplete_details": details, "usage": usage}
    return stream(
        {"type": "response.created", "response": {"id": "r"}},
        {"type": "response.reasoning_summary_text.delta", "delta": "hidden"},
        *({"type": "response.output_text.delta", "delta": c} for c in text),
        {"type": f"response.{kind}", "response": end},
    )


DEEPSEEK_USAGE = {
    "prompt_tokens": 100,
    "prompt_cache_hit_tokens": 40,
    "completion_tokens": 30,
    "completion_tokens_details": {"reasoning_tokens": 20},
}
KIMI_USAGE = {"prompt_tokens": 100, "cached_tokens": 40, "completion_tokens": 30}
GPT_USAGE = {
    "input_tokens": 100,
    "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 10},
    "output_tokens": 30,
    "output_tokens_details": {"reasoning_tokens": 20},
}


def answer(model: str, truncated: bool = False) -> Reply:
    if model == "gpt-6.1-sol":
        reason = "max_output_tokens" if truncated else None
        return Reply(responses("héllo", GPT_USAGE, reason))
    usage = KIMI_USAGE if model == "kimi" else DEEPSEEK_USAGE
    return Reply(chat("héllo", usage, "length" if truncated else "stop"))


@pytest.fixture(autouse=True)
def net(monkeypatch):
    """Give `replies` in order. Record the requests and the waits."""

    class Net:
        def __init__(self):
            self.replies, self.requests, self.waits = [], [], []

        def open(self, request, timeout):
            self.requests.append(request)
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

    fake = Net()
    monkeypatch.setattr(gateway, "OPENER", fake)
    monkeypatch.setattr(gateway.time, "sleep", fake.waits.append)
    monkeypatch.setenv("GATEWAY_API_KEY", KEY)
    monkeypatch.setenv("GATEWAY_API_BASE", "https://gateway.invalid/api/v1/")
    monkeypatch.setenv("GATEWAY_MODEL", "kimi")
    return fake


@pytest.mark.parametrize(
    "model, provider",
    [
        ("deepseek/deepseek-v4.1-flash-1017", "deepinfra/fp8"),
        ("google/gemma-4-26b-a4b-it", "nextbit/fp4"),
        ("qwen/qwen3.7-flash", "alibaba"),
    ],
)
def test_openrouter(net, monkeypatch, model, provider):
    monkeypatch.delenv("GATEWAY_API_BASE")
    monkeypatch.delenv("GATEWAY_API_KEY")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test")
    net.replies = [Reply(chat("OK", {"prompt_tokens": 4, "completion_tokens": 1}))]
    result = complete("Hi", model=model, max_tokens=64)
    (request,) = net.requests
    assert request.full_url == "https://openrouter.ai/api/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer router-test"
    body = json.loads(request.data)
    assert body["model"] == model and body["max_tokens"] == 64
    assert body["provider"] == {"only": [provider], "allow_fallbacks": False}
    assert body["service_tier"] == "default"
    assert result.text == "OK" and result.usage == Usage(4, 0, 0, 1, 0)


def test_openrouter_never_uses_school_key(net, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        complete("Hi", model="qwen/qwen3.7-flash")
    assert not net.requests


CHAT_BODY = {
    "messages": [
        {"role": "system", "content": "Be short."},
        {"role": "user", "content": "Hi"},
    ],
    "stream": True,
    "stream_options": {"include_usage": True},
    "max_completion_tokens": 500,
}
GPT_BODY = {
    "input": [
        {"role": "system", "content": "Be short."},
        {"role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
    ],
    "stream": True,
    "store": False,
    "max_output_tokens": 500,
}


@pytest.mark.parametrize(
    "model, route, body, usage",
    [
        ("deepseek-pro", "/start", CHAT_BODY, Usage(100, 40, 0, 30, 20)),
        ("kimi", "/start", CHAT_BODY, Usage(100, 40, 0, 30, 0)),
        ("gpt-6.1-sol", "/response", GPT_BODY, Usage(100, 40, 10, 30, 20)),
    ],
)
def test_request_and_answer(net, model, route, body, usage):
    net.replies = [answer(model)]
    result = complete("Hi", system="Be short.", model=model, max_tokens=500)
    assert result == (model, "héllo", "stop", usage)
    [request] = net.requests
    assert request.full_url == "https://gateway.invalid/api/v1" + route
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == f"Bearer {KEY}"
    assert json.loads(request.data) == {"model": model, **body}


@pytest.mark.parametrize(
    "model, effort, fields",
    [
        (
            "deepseek-pro",
            "high",
            {"thinking": {"type": "enabled"}, "reasoning_effort": "high"},
        ),
        ("deepseek-pro", "off", {"thinking": {"type": "disabled"}}),
        ("gpt-6.1-sol", "high", {"reasoning": {"effort": "high", "summary": "auto"}}),
        ("gpt-6.1-sol", "off", {"reasoning": {"effort": "none"}}),
    ],
)
def test_effort(net, model, effort, fields):
    net.replies = [answer(model)]
    complete("Hi", model=model, effort=effort)
    assert fields.items() <= json.loads(net.requests[0].data).items()


@pytest.mark.parametrize("model", MODELS)
def test_truncated_answer_keeps_its_usage(net, model):
    net.replies = [answer(model, truncated=True)]
    result = complete("Hi", model=model)
    assert result.finish == "length"
    assert result.usage.output_tokens == 30


@pytest.mark.parametrize("model", MODELS)
def test_temporary_failures_are_retried(net, model):
    cut = answer(model).getvalue()[:-60]
    net.replies = [Reply(b"busy", 429, Retry_After="7"), Reply(cut), answer(model)]
    assert complete("Hi", model=model).text == "héllo"
    assert net.waits[0] == 7
    assert 0 < net.waits[1] <= 1


@pytest.mark.parametrize(
    "model, event",
    [
        ("deepseek-pro", {"error": {"message": "overloaded"}}),
        ("kimi", {"error": {"message": "overloaded"}}),
        ("gpt-6.1-sol", {"type": "error", "message": "overloaded"}),
        (
            "gpt-6.1-sol",
            {"type": "response.failed", "response": {"error": "overloaded"}},
        ),
    ],
)
def test_error_in_the_stream(net, model, event):
    net.replies = [Reply(stream(event)) for _ in range(3)]
    with pytest.raises(GatewayError, match="overloaded"):
        complete("Hi", model=model)
    assert len(net.requests) == 3


@pytest.mark.parametrize("status", [302, 400, 401])
def test_permanent_failure_is_not_retried_and_hides_the_key(net, status):
    net.replies = [Reply(f"bad key {KEY}".encode(), status)]
    with pytest.raises(GatewayError, match="bad key") as caught:
        complete("Hi")
    assert caught.value.status == status
    assert KEY not in str(caught.value)
    assert len(net.requests) == 1


def test_json_in_place_of_a_stream(net):
    net.replies = [Reply(b'{"code": 1, "message": "no quota"}')]
    with pytest.raises(GatewayError, match="no quota"):
        complete("Hi")


def test_connection_failures_end_after_the_last_retry(net):
    net.replies = [ConnectionResetError() for _ in range(2)]
    with pytest.raises(GatewayError, match="ConnectionResetError"):
        complete("Hi", retries=1)
    assert len(net.requests) == 2


def test_timeout_covers_the_whole_call(net):
    net.replies = [TimeoutError()]
    with pytest.raises(GatewayTimeout):
        complete("Hi")
    net.replies = [answer("kimi")]
    with pytest.raises(GatewayTimeout):
        complete("Hi", timeout=0)
    net.replies = [Reply(b"busy", 429, Retry_After="7")]
    with pytest.raises(GatewayError, match="429"):
        complete("Hi", timeout=5)
    assert net.waits == []


@pytest.mark.parametrize(
    "name", ["GATEWAY_API_KEY", "GATEWAY_API_BASE", "GATEWAY_MODEL"]
)
def test_missing_setting(net, monkeypatch, name):
    monkeypatch.setenv(name, " ")
    with pytest.raises(ValueError, match=name):
        complete("Hi")


def test_invalid_input(net, monkeypatch):
    with pytest.raises(ValueError, match="unsupported model"):
        complete("Hi", model="other")
    with pytest.raises(ValueError, match="effort"):
        complete("Hi", model="kimi", effort="high")
    monkeypatch.setenv("GATEWAY_API_BASE", "https://user:pass@gateway.invalid")
    with pytest.raises(ValueError, match="without credentials"):
        complete("Hi")
    assert net.requests == []
