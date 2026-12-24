"""One client for the school gateway and OpenRouter.

The formats follow gateway.ts of the PPI-Agent-RSI project. deepseek-pro and kimi use
Chat Completions at /start, and gpt-6.1-sol uses Responses at /response. All answers are
streams. GATEWAY_API_KEY, GATEWAY_API_BASE and GATEWAY_MODEL come from the environment.
"""

import http.client
import json
import os
import random
import time
import urllib.request
from collections.abc import Iterator
from itertools import count
from typing import NamedTuple
from urllib.parse import urlsplit

# One fixed provider for each model, because precision and price differ between them.
OPENROUTER_MODELS = {
    "deepseek/deepseek-v4.1-flash-1017": "deepinfra/fp8",
    "google/gemma-4-26b-a4b-it": "nextbit/fp4",
    "qwen/qwen3.7-flash": "alibaba",
}
MODELS = ("deepseek-pro", "kimi", "gpt-6.1-sol", *OPENROUTER_MODELS)
FINISH = {
    "stop": "stop",
    "end": "stop",
    "completed": "stop",
    "length": "length",
    "max_output_tokens": "length",
    "content_filter": "content_filter",
}


class Usage(NamedTuple):
    input_tokens: int  # with cached and cache write tokens
    cached_tokens: int
    cache_write_tokens: int
    output_tokens: int  # with reasoning tokens
    reasoning_tokens: int


class Completion(NamedTuple):
    model: str
    text: str
    finish: str  # "stop", "length" or "content_filter"
    usage: Usage | None  # None if the gateway did not report it


class GatewayError(RuntimeError):
    def __init__(
        self,
        message: str,
        status: int | None = None,
        retry: bool = False,
        wait: float | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.retry = retry
        self.wait = wait  # seconds that the gateway asked for


class GatewayTimeout(GatewayError):
    pass


class _AnyStatus(urllib.request.HTTPErrorProcessor):
    """Return every status as it is. A redirect would send the key to another host."""

    def http_response(self, request, response):
        return response

    https_response = http_response


OPENER = urllib.request.build_opener(_AnyStatus)


def complete(
    prompt: str,
    *,
    system: str = "",
    model: str | None = None,
    effort: str | None = None,
    max_tokens: int = 16384,
    timeout: float = 600.0,
    retries: int = 2,
) -> Completion:
    """Send one prompt and return the full answer.

    `model` replaces GATEWAY_MODEL. `effort` is "off", "low", "medium" or "high", and
    None keeps the default. Use None for Kimi and OpenRouter. `max_tokens` includes
    reasoning. `timeout` is in seconds, for the whole call with its retries. A failed
    try can cost money, but its tokens are not in the returned usage.
    """
    model = model or _setting("GATEWAY_MODEL")
    if model not in MODELS:
        raise ValueError(f"unsupported model {model!r}, use one of {MODELS}")
    if effort is not None and model not in ("deepseek-pro", "gpt-6.1-sol"):
        raise ValueError(f"effort is not supported for {model}")
    if model in OPENROUTER_MODELS:
        key = _setting("OPENROUTER_API_KEY")
        base = "https://openrouter.ai/api/v1"
    else:
        key, base = _setting("GATEWAY_API_KEY"), _setting("GATEWAY_API_BASE")
    url = urlsplit(base)
    if url.scheme not in ("http", "https") or not url.hostname or "@" in url.netloc:
        raise ValueError("GATEWAY_API_BASE must be an HTTP(S) URL without credentials")

    if model == "gpt-6.1-sol":
        route, read = "/response", _read_responses
        body = _responses_body(model, system, prompt, effort, max_tokens)
    else:
        route = "/chat/completions" if model in OPENROUTER_MODELS else "/start"
        read = _read_chat
        body = _chat_body(model, system, prompt, effort, max_tokens)
    request = urllib.request.Request(
        base.rstrip("/") + route,
        json.dumps(body).encode(),
        {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            # Some proxies block the default name of urllib.
            "User-Agent": "llm-client/1.0",
        },
    )

    deadline = time.monotonic() + timeout
    for failures in count():
        try:
            finish, text, usage = _send(request, read, deadline)
            return Completion(model, text, finish, usage)
        except GatewayError as error:
            error.args = (str(error).replace(key, "[key]"),)
            wait = error.wait
            if wait is None:
                wait = min(0.5 * 2**failures, 8) * random.uniform(0.75, 1)
            late = time.monotonic() + wait >= deadline
            if not error.retry or failures >= retries or late:
                raise
        time.sleep(wait)


def _setting(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"{name} is required")
    return value


def _chat_body(model, system, prompt, effort, max_tokens) -> dict:
    messages = [{"role": "system", "content": system}] if system else []
    body = {
        "model": model,
        "messages": [*messages, {"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if model in OPENROUTER_MODELS:
        return {
            **body,
            "max_tokens": max_tokens,
            "provider": {"only": [OPENROUTER_MODELS[model]], "allow_fallbacks": False},
            # Without this, the provider can use its cheaper and less reliable tier.
            "service_tier": "default",
        }
    body["max_completion_tokens"] = max_tokens
    if effort == "off":
        body["thinking"] = {"type": "disabled"}
    elif effort is not None:
        body |= {"thinking": {"type": "enabled"}, "reasoning_effort": effort}
    return body


def _responses_body(model, system, prompt, effort, max_tokens) -> dict:
    messages = [{"role": "system", "content": system}] if system else []
    content = [{"type": "input_text", "text": prompt}]
    body = {
        "model": model,
        "input": [*messages, {"role": "user", "content": content}],
        "stream": True,
        "store": False,
        "max_output_tokens": max_tokens,
    }
    if effort == "off":
        body["reasoning"] = {"effort": "none"}
    elif effort is not None:
        body["reasoning"] = {"effort": effort, "summary": "auto"}
    return body


def _send(request, read, deadline: float) -> tuple[str, str, Usage | None]:
    left = max(deadline - time.monotonic(), 0.001)
    try:
        # shortcut: `left` limits each read, so a stream that goes silent can take up to
        # two timeouts. Use a client with a total limit if this matters.
        with OPENER.open(request, timeout=left) as response:
            if response.status != 200:
                raise _status_error(response)
            return read(_events(response, deadline))
    except (OSError, http.client.HTTPException) as error:
        reason = getattr(error, "reason", error)
        if isinstance(reason, TimeoutError):
            raise GatewayTimeout("no full answer before the timeout") from None
        raise GatewayError(f"connection failed: {reason!r}", retry=True) from None


def _status_error(response) -> GatewayError:
    status = response.status
    try:
        wait = max(float(response.headers.get("Retry-After", "")), 0.0)
    except ValueError:
        wait = None
    text = response.read(1000).decode(errors="replace")
    retry = status in (408, 409, 429) or status >= 500
    return GatewayError(f"HTTP {status}: {text}", status, retry, wait)


def _events(response, deadline: float) -> Iterator[dict]:
    for line in response:
        if time.monotonic() > deadline:
            raise TimeoutError
        if line.startswith(b"{"):
            text = line[:1000].decode(errors="replace")
            raise GatewayError(f"expected a stream, got: {text}")
        data = line[5:].strip() if line.startswith(b"data:") else b""
        if data == b"[DONE]":
            return
        if data:
            try:
                event = json.loads(data)
            except ValueError:
                raise GatewayError("broken event in the stream", retry=True) from None
            if isinstance(event, dict):
                yield event


def _read_chat(events: Iterator[dict]) -> tuple[str, str, Usage | None]:
    text, reason, usage = [], None, None
    for event in events:
        if event.get("error"):
            raise GatewayError(f"error in the stream: {event['error']}", retry=True)
        choice = (event.get("choices") or [{}])[0]
        text.append((choice.get("delta") or {}).get("content") or "")
        reason = choice.get("finish_reason") or reason
        usage = event.get("usage") or choice.get("usage") or usage
    return _finish(reason), "".join(text), _usage(usage, "prompt", "completion")


def _read_responses(events: Iterator[dict]) -> tuple[str, str, Usage | None]:
    text = []
    for event in events:
        kind, response = event.get("type"), event.get("response") or {}
        if kind in ("response.output_text.delta", "response.refusal.delta"):
            text.append(event.get("delta") or "")
        elif kind in ("error", "response.failed"):
            detail = response.get("error") or event.get("error") or event.get("message")
            raise GatewayError(f"error in the stream: {detail}", retry=True)
        elif kind in ("response.completed", "response.incomplete"):
            reason = (response.get("incomplete_details") or {}).get("reason")
            finish = _finish(reason or kind.removeprefix("response."))
            usage = _usage(response.get("usage"), "input", "output")
            return finish, "".join(text), usage
    raise GatewayError("the stream ended early", retry=True)


def _finish(reason: str | None) -> str:
    if reason not in FINISH:
        early = reason in (None, "network_error")
        raise GatewayError(f"the stream ended with reason {reason!r}", retry=early)
    return FINISH[reason]


def _usage(raw: dict | None, sent: str, received: str) -> Usage | None:
    """The two formats differ only in the names `sent` and `received`."""
    if not raw:
        return None
    details = raw.get(f"{sent}_tokens_details") or {}
    return Usage(
        input_tokens=raw.get(f"{sent}_tokens") or 0,
        # The last two names are those of DeepSeek and Kimi.
        cached_tokens=details.get("cached_tokens")
        or raw.get("prompt_cache_hit_tokens")
        or raw.get("cached_tokens")
        or 0,
        cache_write_tokens=details.get("cache_write_tokens") or 0,
        output_tokens=raw.get(f"{received}_tokens") or 0,
        reasoning_tokens=(raw.get(f"{received}_tokens_details") or {}).get(
            "reasoning_tokens"
        )
        or 0,
    )
