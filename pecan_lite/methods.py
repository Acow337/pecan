"""The methods the runner compares.

- direct: the whole document in one prompt, cut in the middle when it is too long.
- solo: one agent with bash, llm_query, llm_map and finish, and no separate plan.
- pecan: a planner submits a plan, then an executor agent carries it out.
- pecan_interp: a planner submits a plan, the plan runs step by step without a model, and one
  final call answers from the log. This measures what the plan alone is worth.
"""
from __future__ import annotations

import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from . import prompts as P
from .agent import AgentResult, run_agent
from .llm import ChatClient, ChatResponse, UsageMeter
from .plan import parse_plan, render_plan, render_step
from .sandbox import Workspace
from .tools import BASH, FINISH, LLM_MAP, LLM_QUERY, SUBMIT_PLAN, CallBudget, SubModel, Toolbox, ToolSettings


@dataclass
class Config:
    sub_max_chars: int = 60_000  # characters one sub-model call may read
    records_per_chunk: int = 300  # chunk-size hint when the sub-model writes one line per record
    max_sub_calls: int = 200  # sub-model calls per question
    reduce: str = "code"  # code: aggregate with bash or python; llm: leave it to the model
    planner_max_steps: int = 12
    executor_max_steps: int = 30  # also the solo agent's limit
    agent_max_tokens: int | None = None  # per turn of the planner, executor, solo agent, finalizer and direct
    sub_max_tokens: int = 8192
    direct_max_chars: int = 400_000
    finalize_log_chars: int = 40_000
    plan_fallback: bool = True  # pecan: run the executor without a plan when planning fails
    bash_timeout: float = 60.0
    max_output: int = 4000  # characters of command output an agent sees
    map_workers: int = 8
    sandbox: bool = True
    workspace_dir: str | None = None
    keep_workspace: bool = False

    def prompt_values(self) -> dict[str, Any]:
        return {
            "max_output": self.max_output,
            "sub_max_chars": self.sub_max_chars,
            "records_per_chunk": self.records_per_chunk,
            "max_sub_calls": self.max_sub_calls,
            "max_steps": self.executor_max_steps,
            "reduce": self.reduce,
        }


@dataclass
class Models:
    planner: ChatClient
    executor: ChatClient  # also the solo agent, the finalizer and the direct baseline
    sub: ChatClient

    @classmethod
    def same(cls, main: ChatClient, sub: ChatClient | None = None) -> "Models":
        return cls(main, main, sub or main)


@dataclass
class Outcome:
    answer: str | None = None
    status: str = "no_answer"  # ok | no_answer | error
    stops: dict[str, str] = field(default_factory=dict)  # why each agent stopped
    turns: dict[str, int] = field(default_factory=dict)  # model turns per agent
    plan: dict[str, Any] | None = None
    tool_counts: dict[str, int] = field(default_factory=dict)
    sub_calls: int = 0
    truncated: bool = False
    error: str | None = None
    usage: dict[str, dict[str, int]] = field(default_factory=dict)
    seconds: float = 0.0
    workspace: str | None = None
    transcripts: dict[str, Any] = field(default_factory=dict)


Method = Callable[[str, str, Models, Config, UsageMeter, Outcome], None]


def run_method(name: str, question: str, context: str, models: Models, cfg: Config) -> Outcome:
    """Run one method on one question. Never raises: failures are recorded in the outcome."""
    out = Outcome()
    meter = UsageMeter()
    start = time.monotonic()
    try:
        METHODS[name](question, context, models, cfg, meter, out)
        out.status = "ok" if out.answer else "no_answer"
    except Exception:
        out.status = "error"
        out.error = traceback.format_exc(limit=6)
    out.usage = meter.as_dict()
    out.seconds = round(time.monotonic() - start, 2)
    return out


@contextmanager
def _session(models: Models, cfg: Config, meter: UsageMeter, context: str, out: Outcome) -> Iterator[Toolbox]:
    ws = Workspace.create(cfg.workspace_dir, sandbox=cfg.sandbox, keep=cfg.keep_workspace)
    if cfg.keep_workspace:
        out.workspace = str(ws.root)
    tools = None
    try:
        ws.write("context.txt", context)
        sub = SubModel(models.sub, meter, CallBudget(cfg.max_sub_calls), cfg.sub_max_chars, cfg.sub_max_tokens)
        tools = Toolbox(ws, sub, ToolSettings(cfg.bash_timeout, cfg.max_output, cfg.map_workers))
        yield tools
    finally:
        if tools is not None:
            out.tool_counts = dict(tools.counts)
            out.sub_calls = tools.sub.budget.used
        ws.cleanup()


_AGENT_TOOLS = [BASH, LLM_QUERY, LLM_MAP, FINISH]


def _handlers(tools: Toolbox) -> dict[str, Callable[[dict[str, Any]], str]]:
    return {"bash": tools.bash, "llm_query": tools.llm_query, "llm_map": tools.llm_map}


def _check_answer(args: dict[str, Any]) -> str | None:
    answer = args.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return "finish needs a non-empty string `answer`"
    return None


def _record(out: Outcome, role: str, res: AgentResult) -> None:
    out.stops[role] = res.stop_reason
    out.turns[role] = res.steps
    out.transcripts[role] = res.messages


def _final_answer(res: AgentResult) -> str | None:
    return res.final["answer"].strip() if res.final else None


def truncate_middle(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    head = limit // 2
    tail = limit - head
    return f"{text[:head]}\n...[{len(text) - limit} characters omitted]...\n{text[-tail:]}", True


def direct(question: str, context: str, models: Models, cfg: Config, meter: UsageMeter, out: Outcome) -> None:
    text, out.truncated = truncate_middle(context, cfg.direct_max_chars)
    messages = [
        {"role": "system", "content": P.DIRECT_SYSTEM},
        {"role": "user", "content": P.DIRECT_USER.format(context=text, question=question)},
    ]
    resp = models.executor.complete(messages, max_tokens=cfg.agent_max_tokens)
    meter.record("direct", resp)
    out.answer = resp.content.strip() or None
    out.stops["direct"] = resp.finish_reason or "stop"
    out.turns["direct"] = 1
    shown = {"role": "user", "content": f"<document: {len(text)} characters>\n\n{question}"}
    out.transcripts["direct"] = [messages[0], shown, resp.message]


def solo(question: str, context: str, models: Models, cfg: Config, meter: UsageMeter, out: Outcome) -> None:
    with _session(models, cfg, meter, context, out) as tools:
        res = run_agent(
            models.executor, meter, "solo", P.solo_system(cfg.prompt_values()), P.SOLO_USER.format(question=question),
            _AGENT_TOOLS, _handlers(tools), "finish", _check_answer,
            max_steps=cfg.executor_max_steps, max_tokens=cfg.agent_max_tokens,
        )
        _record(out, "solo", res)
        out.answer = _final_answer(res)


def _make_plan(question: str, models: Models, cfg: Config, meter: UsageMeter, tools: Toolbox, out: Outcome) -> dict | None:
    def validate(args: dict[str, Any]) -> str | None:
        _, problems = parse_plan(args)
        if problems:
            return "the plan was rejected: " + "; ".join(problems) + ". Fix it and call submit_plan again."
        return None

    res = run_agent(
        models.planner, meter, "planner", P.planner_system(cfg.prompt_values()), P.PLANNER_USER.format(question=question),
        [BASH, SUBMIT_PLAN], {"bash": tools.bash}, "submit_plan", validate,
        max_steps=cfg.planner_max_steps, max_tokens=cfg.agent_max_tokens,
    )
    _record(out, "planner", res)
    out.plan = parse_plan(res.final)[0] if res.final else None
    return out.plan


def pecan(question: str, context: str, models: Models, cfg: Config, meter: UsageMeter, out: Outcome) -> None:
    with _session(models, cfg, meter, context, out) as tools:
        plan = _make_plan(question, models, cfg, meter, tools, out)
        if plan is None and not cfg.plan_fallback:
            return
        system = P.executor_system(
            cfg.prompt_values(),
            plan=render_plan(plan) if plan else P.NO_PLAN,
            notes=(plan or {}).get("notes") or "(none)",
        )
        res = run_agent(
            models.executor, meter, "executor", system, P.EXECUTOR_USER.format(question=question),
            _AGENT_TOOLS, _handlers(tools), "finish", _check_answer,
            max_steps=cfg.executor_max_steps, max_tokens=cfg.agent_max_tokens,
        )
        _record(out, "executor", res)
        out.answer = _final_answer(res)


@dataclass
class StepResult:
    """What one plan step did."""

    step: dict[str, str]
    observation: str  # as the log shows it; "ERROR: ..." when the step raised
    error: str | None = None  # the exception's class name when the step raised
    exit_code: int | None = None  # bash steps only; None when the command timed out
    calls: int = 0  # sub-model calls the step made, as counted against the budget
    seconds: float = 0.0

    @property
    def failed(self) -> bool:
        return self.error is not None or (self.step["type"] == "bash" and self.exit_code != 0)


def run_steps(plan: dict[str, Any], tools: Toolbox, *, stop_on: tuple[type[Exception], ...] = ()) -> list[StepResult]:
    """Run the plan's steps in order, without a model. A failing step is recorded and the next one
    runs anyway, unless the step raised one of `stop_on`: then the run ends there."""
    results = []
    for step in plan["steps"]:
        before, start = tools.sub.budget.used, time.monotonic()
        error, code, stop = None, None, False
        try:
            if step["type"] == "bash":
                obs, code = tools.run_bash(step["command"])
            elif step["type"] == "llm_query":
                obs = tools.llm_query({"input_file": step["input"], "question": step["question"], "output_file": step["output"]})
            else:
                obs = tools.llm_map({"input_glob": step["input"], "question": step["question"], "output_dir": step["output"]})
        except Exception as exc:
            obs, error, stop = f"ERROR: {exc}", type(exc).__name__, isinstance(exc, stop_on)
        results.append(StepResult(step, obs, error, code, tools.sub.budget.used - before,
                                  round(time.monotonic() - start, 3)))
        if stop:
            break
    return results


def render_log(results: list[StepResult]) -> str:
    return "\n\n".join(f"## Step {i}. {render_step(r.step)}\n{r.observation}" for i, r in enumerate(results, 1))


def interpret(plan: dict[str, Any], tools: Toolbox) -> str:
    """Run the plan's steps in order, without a model. Returns the log of steps and outputs."""
    return render_log(run_steps(plan, tools))


def finalize(client: ChatClient, meter: UsageMeter, question: str, log: str, *, log_chars: int,
             max_tokens: int | None) -> tuple[str | None, ChatResponse, list[dict[str, Any]]]:
    """One call that answers the question from an execution log (its end, when the log is long)."""
    if len(log) > log_chars:
        log = "...[earlier steps cut]...\n" + log[-log_chars:]
    messages = [
        {"role": "system", "content": P.FINALIZE_SYSTEM},
        {"role": "user", "content": P.FINALIZE_USER.format(question=question, log=log)},
    ]
    resp = client.complete(messages, max_tokens=max_tokens)
    meter.record("finalizer", resp)
    return resp.content.strip() or None, resp, messages


def pecan_interp(question: str, context: str, models: Models, cfg: Config, meter: UsageMeter, out: Outcome) -> None:
    with _session(models, cfg, meter, context, out) as tools:
        plan = _make_plan(question, models, cfg, meter, tools, out)
        if plan is None:
            return
        log = interpret(plan, tools)
        out.answer, resp, messages = finalize(models.executor, meter, question, log, log_chars=cfg.finalize_log_chars,
                                              max_tokens=cfg.agent_max_tokens)
        out.stops["finalizer"] = resp.finish_reason or "stop"
        out.turns["finalizer"] = 1
        out.transcripts["finalizer"] = [*messages, resp.message]


METHODS: dict[str, Method] = {"direct": direct, "solo": solo, "pecan": pecan, "pecan_interp": pecan_interp}
