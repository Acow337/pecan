"""A minimal tool-calling loop shared by the planner and the executor."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .llm import ChatClient, UsageMeter
from .prompts import NUDGE, STEP_WARNING

Handler = Callable[[dict[str, Any]], str]


@dataclass
class AgentResult:
    final: dict[str, Any] | None  # arguments of the accepted terminal call; None if the agent never finished
    stop_reason: str  # finished | max_steps | no_tool_call | error: ...
    steps: int
    messages: list[dict[str, Any]] = field(default_factory=list)


def run_agent(
    client: ChatClient,
    meter: UsageMeter,
    role: str,
    system: str,
    user: str,
    tools: list[dict[str, Any]],
    handlers: dict[str, Handler],
    terminal: str,
    validate: Callable[[dict[str, Any]], str | None] | None = None,
    *,
    max_steps: int = 20,
    max_tokens: int | None = None,
    max_nudges: int = 2,
) -> AgentResult:
    """Call the model until it makes an accepted call to `terminal` or runs out of turns.

    `handlers` map tool names to functions returning the observation text; an exception becomes an
    "ERROR: ..." observation. `validate` returns a problem description to reject a terminal call,
    or None to accept it.
    """
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    nudges = 0
    for step in range(1, max_steps + 1):
        try:
            resp = client.complete(messages, tools, max_tokens=max_tokens)
        except Exception as exc:  # the API failed even after the client's retries
            return AgentResult(None, f"error: {type(exc).__name__}: {exc}", step, messages)
        meter.record(role, resp)
        messages.append(resp.message)
        if not resp.tool_calls:
            nudges += 1
            if nudges > max_nudges:
                return AgentResult(None, "no_tool_call", step, messages)
            messages.append({"role": "user", "content": NUDGE.format(terminal=terminal)})
            continue
        plain_results = []
        for call in resp.tool_calls:
            if call.error:
                obs = f"ERROR: the arguments of {call.name} are not valid JSON ({call.error})"
            elif call.name == terminal:
                problem = validate(call.arguments) if validate else None
                if problem is None:
                    return AgentResult(call.arguments, "finished", step, messages)
                obs = f"ERROR: {problem}"
            elif call.name in handlers:
                try:
                    obs = handlers[call.name](call.arguments)
                except Exception as exc:
                    obs = f"ERROR: {exc}"
            else:
                obs = f"ERROR: there is no tool named {call.name!r}"
            if call.native:
                messages.append({"role": "tool", "tool_call_id": call.id, "content": obs})
            else:
                plain_results.append(f"[{call.name} result]\n{obs}")
        if plain_results:
            messages.append({"role": "user", "content": "\n\n".join(plain_results)})
        left = max_steps - step
        if 0 < left <= 2:
            messages[-1]["content"] += STEP_WARNING.format(left=left, terminal=terminal)
    return AgentResult(None, "max_steps", max_steps, messages)
