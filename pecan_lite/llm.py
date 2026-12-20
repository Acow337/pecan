"""Chat-model clients with token accounting.

`OpenAIChat` talks to any OpenAI-compatible endpoint (DeepSeek, Qwen/DashScope, vLLM, OpenAI, ...).
The rest of the package only needs an object with the `ChatClient` interface, so tests can use the
scripted `MockChat` instead.
"""
from __future__ import annotations

import json
import re
import threading
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    native: bool = True  # False when parsed out of plain text; results then go back as a user message
    error: str | None = None  # set when the arguments are not a JSON object


@dataclass
class ChatResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0  # prompt tokens served from the provider's prompt cache
    finish_reason: str | None = None
    message: dict[str, Any] = field(default_factory=dict)  # assistant message to append to the history


class ChatClient(Protocol):
    model: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int | None = None,
    ) -> ChatResponse: ...


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


class UsageMeter:
    """Thread-safe token counts per role: planner, executor, sub, direct."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_role: dict[str, Usage] = {}

    def record(self, role: str, response: ChatResponse) -> None:
        with self._lock:
            usage = self._by_role.setdefault(role, Usage())
            usage.calls += 1
            usage.prompt_tokens += response.prompt_tokens
            usage.completion_tokens += response.completion_tokens
            usage.cached_tokens += response.cached_tokens

    def as_dict(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {role: dict(vars(u)) for role, u in self._by_role.items()}


class OpenAIChat:
    """Chat completions against an OpenAI-compatible endpoint, with native tool calling."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        timeout: float = 600.0,
        max_retries: int = 5,
        limiter: threading.Semaphore | None = None,
        keep_reasoning: bool = True,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        from openai import OpenAI  # imported here so the rest of the package works without the SDK

        self.model = model
        self.temperature = temperature
        self.keep_reasoning = keep_reasoning  # send reasoning_content back, as thinking models with tools expect
        self.extra_body = extra_body
        self._client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY", timeout=timeout, max_retries=max_retries)
        self._limiter = limiter

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        with self._limiter or nullcontext():
            resp = self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message
        content = msg.content or ""
        message: dict[str, Any] = {"role": "assistant", "content": content}
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning and self.keep_reasoning:
            message["reasoning_content"] = reasoning
        calls: list[ToolCall] = []
        if msg.tool_calls:
            message["tool_calls"] = []
            for tc in msg.tool_calls:
                call_id = tc.id or _new_id()
                raw = tc.function.arguments or "{}"
                message["tool_calls"].append(
                    {"id": call_id, "type": "function", "function": {"name": tc.function.name, "arguments": raw}}
                )
                calls.append(_native_call(call_id, tc.function.name, raw))
        elif tools:
            calls = parse_text_tool_calls(content)
        usage = resp.usage
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", None) or getattr(usage, "prompt_cache_hit_tokens", None) or 0
        return ChatResponse(
            content=content,
            tool_calls=calls,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cached_tokens=cached,
            finish_reason=choice.finish_reason,
            message=message,
        )


@dataclass
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cached_input: float | None = None

    @classmethod
    def parse(cls, text: str) -> "Price":
        parts = [float(x) for x in text.split(",")]
        if len(parts) not in (2, 3):
            raise ValueError("a price is INPUT,OUTPUT or INPUT,OUTPUT,CACHED_INPUT in $ per million tokens")
        return cls(*parts)

    def cost(self, usage: dict[str, int]) -> float:
        cached = usage.get("cached_tokens", 0)
        fresh = usage.get("prompt_tokens", 0) - cached
        cached_price = self.input if self.cached_input is None else self.cached_input
        return (fresh * self.input + cached * cached_price + usage.get("completion_tokens", 0) * self.output) / 1e6


def _new_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


def _native_call(call_id: str, name: str, raw: str) -> ToolCall:
    try:
        args = json.loads(raw) if raw.strip() else {}
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
        return ToolCall(call_id, name, args)
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        return ToolCall(call_id, name, {}, error=str(exc))


_XML_CALL = re.compile(r"<function=([\w.-]+)>(.*?)</function>", re.S)
_XML_PARAM = re.compile(r"<parameter=([\w.-]+)>(.*?)</parameter>", re.S)
_JSON_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_text_tool_calls(text: str) -> list[ToolCall]:
    """Tool calls written as text: `<function=name><parameter=k>v</parameter></function>` or
    `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` (some Qwen-style endpoints)."""
    calls = []
    for name, body in _XML_CALL.findall(text):
        args = {key: value.strip("\n") for key, value in _XML_PARAM.findall(body)}
        calls.append(ToolCall(_new_id(), name, args, native=False))
    for blob in _JSON_CALL.findall(text):
        try:
            obj = json.loads(blob)
            args = obj.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            calls.append(ToolCall(_new_id(), str(obj["name"]), args, native=False))
        except (ValueError, KeyError, TypeError) as exc:
            calls.append(ToolCall(_new_id(), "?", {}, native=False, error=f"unreadable <tool_call> block: {exc}"))
    return calls
