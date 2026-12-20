"""The single-turn plan environment (task T2 in TASKS.md): the whole plan is one action.

One rollout:
1. The planner gets a fixed summary of the document (`recon`), the question and a budget of sub-model
   calls, and replies once with a JSON plan (prompts.PLAN1_SYSTEM and PLAN1_USER).
2. The plan runs step by step in a fresh working directory, without a model. The frozen sub-model
   answers its llm_query and llm_map steps. The budget stops the plan before the call that would
   exceed it.
3. The finalizer (by default the same frozen model) answers the question from the log of the steps.
4. The reward is the official OOLONG score when the plan was valid and stayed within the budget, and
   0 otherwise.

For training, sample the planner's completion with your own generator and pass it to
`PlanEnv.evaluate`. `PlanEnv.rollout` also calls the planner, for evaluation and tests.

The status is the first thing that went wrong, in pipeline order:
  no_json          the reply holds no JSON object                                   reward 0
  invalid_plan     the object is not a valid plan                                   reward 0
  budget_exceeded  a step needed more calls than were left; the run stopped there   reward 0
  exec_error       a step raised, timed out or exited non-zero; the rest still ran  reward = score
  no_answer        the finalizer said nothing                                       reward = score = 0
  ok                                                                                reward = score
  error            a model endpoint failed. This says nothing about the plan: drop or retry the
                   rollout rather than train on its reward of 0.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import traceback
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from . import prompts as P
from .llm import ChatClient, ChatResponse, UsageMeter
from .methods import StepResult, finalize, render_log, run_steps
from .oolong import Item, score
from .plan import parse_plan, plan_stats
from .sandbox import Workspace, resolve_sandbox
from .tools import BudgetExceeded, CallBudget, SubModel, Toolbox, ToolSettings

SCORED = ("ok", "exec_error", "no_answer")  # the statuses whose reward is the score

# ---------------------------------------------------------------- the fixed reconnaissance

# Tried in order until the summary fits: lines shown at the start, evenly spaced and at the end, and
# the characters shown of each starting line and of the others.
_LAYOUTS = [(4, 6, 3, 400, 240), (4, 4, 2, 400, 200), (3, 3, 2, 300, 160), (2, 2, 1, 200, 120), (1, 1, 1, 160, 80)]


def line_shape(line: str) -> str:
    """A line's first word with digits written as 9, e.g. 'Date:'; '' for a blank line."""
    words = line.split(maxsplit=1)
    return re.sub(r"\d+", "9", words[0])[:30] if words else ""


def recon(text: str, limit: int = 3000) -> str:
    """A fixed summary of a document in at most `limit` characters: its size, its most common kinds of
    line and where they are, and its first, evenly spaced and last non-blank lines, numbered the way
    `grep -n`, `sed -n` and `awk NR` number them."""
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()  # a final newline ends the last line rather than starting another
    nonblank = [i for i, line in enumerate(lines) if line.strip()]
    shape = {i: line_shape(lines[i]) for i in nonblank}
    head = [f"context.txt: {len(text):,} characters, {len(lines):,} line{'s' * (len(lines) != 1)} "
            f"({len(lines) - len(nonblank):,} blank)."]
    counts = Counter(shape.values())
    if counts:
        head.append("Most common line starts (first word, digits as 9):")
    for kind, n in counts.most_common(3):
        where = [i for i in nonblank if shape[i] == kind]
        first, last = where[0] + 1, where[-1] + 1
        span = f"line {first}" if n == 1 else f"lines {first}-{last}" + (", contiguous" if last - first + 1 == n else "")
        sizes = [len(lines[i]) for i in where]
        head.append(f'- "{kind}": {n:,} line{"s" * (n != 1)} ({span}), {round(sum(sizes) / n):,} characters on '
                    f"average, at most {max(sizes):,}")
    for layout in _LAYOUTS:
        out = "\n".join(head + _sample(lines, nonblank, *layout))
        if len(out) <= limit:
            return out
    return out[:limit]


def _sample(lines: list[str], nonblank: list[int], n_head: int, n_mid: int, n_tail: int, head_width: int,
            width: int) -> list[str]:
    if not nonblank:
        return ["The document has no non-blank lines."]
    first = nonblank[:n_head]
    last = nonblank[max(n_head, len(nonblank) - n_tail):]
    middle = nonblank[n_head : len(nonblank) - n_tail]
    spaced = [middle[(k + 1) * len(middle) // (n_mid + 1)] for k in range(n_mid)] if middle else []
    rank = {i: r for r, i in enumerate(nonblank)}
    out = ["Non-blank lines (the first, evenly spaced ones, the last):"]
    prev = None
    for i in sorted({*first, *spaced, *last}):
        if prev is not None and rank[i] - rank[prev] > 1:
            out.append(f"   ... ({rank[i] - rank[prev] - 1:,} lines)")
        w = head_width if i in first else width
        line = lines[i] if len(lines[i]) <= w else f"{lines[i][:w]} ...[{len(lines[i]) - w:,} more characters]"
        out.append(f"{i + 1:>6}| {line}")
        prev = i
    return out


# ---------------------------------------------------------------- reading the plan

_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"^[ \t]*```[\w-]*[ \t]*$", re.M)


def extract_plan(text: str, max_steps: int = 20) -> tuple[dict[str, Any] | None, str, list[str]]:
    """Read the plan out of a planner's reply: drop thinking and code fences, take the last complete
    top-level JSON object (the last one with "steps", if any) and check it with plan.parse_plan.
    Returns (plan, "ok", []) or (None, "no_json" or "invalid_plan", problems)."""
    body = _THINK.sub("", text or "")
    if "</think>" in body:  # the opening tag was part of the prompt
        body = body.rsplit("</think>", 1)[1]
    if "<think>" in body:  # thinking that never ended
        body = body.split("<think>", 1)[0]
    objects = _json_objects(_FENCE.sub("", body))
    if not objects:
        return None, "no_json", ["the reply holds no JSON object"]
    with_steps = [obj for obj in objects if "steps" in obj]
    plan, problems = parse_plan((with_steps or objects)[-1])
    if plan is None:
        return None, "invalid_plan", problems
    if len(plan["steps"]) > max_steps:
        return None, "invalid_plan", [f"the plan has {len(plan['steps'])} steps; at most {max_steps} are allowed"]
    return plan, "ok", []


def _json_objects(text: str) -> list[dict[str, Any]]:
    """Every complete top-level JSON object in the text, in order."""
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    i = text.find("{")
    while i >= 0:
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        found.append(obj)
        i = text.find("{", end)
    return found


# ---------------------------------------------------------------- sharing sub-model answers


class _Pending:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.response: ChatResponse | None = None
        self.error: str | None = None


class ChatCache:
    """Answers shared across rollouts, keyed by (model, tools, messages, max_tokens). A request already
    in flight is sent once: later identical requests wait for it. Only for models that sample at
    temperature 0, where a repeated request should get the same answer; failures are not kept."""

    def __init__(self, max_entries: int = 50_000) -> None:
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._done: dict[str, ChatResponse] = {}
        self._pending: dict[str, _Pending] = {}

    def __len__(self) -> int:
        with self._lock:
            return len(self._done)

    def complete(self, client: ChatClient, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                 max_tokens: int | None) -> tuple[ChatResponse, str]:
        """(response, "hit", "joined" or "miss"). Only a miss costs tokens."""
        blob = json.dumps([client.model, tools, messages, max_tokens], sort_keys=True, ensure_ascii=False)
        key = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        with self._lock:
            done = self._done.get(key)
            pending = None if done else self._pending.get(key)
            owner = done is None and pending is None
            if owner:
                pending = self._pending[key] = _Pending()
        if done is not None:
            return _free(done), "hit"
        if not owner:
            pending.done.wait()
            if pending.response is None:
                raise RuntimeError(f"an identical request failed: {pending.error}")
            return _free(pending.response), "joined"
        try:
            resp = client.complete(messages, tools, max_tokens=max_tokens)
            pending.response = resp
            with self._lock:
                self._done[key] = resp
                while len(self._done) > self.max_entries:
                    self._done.pop(next(iter(self._done)))
            return resp, "miss"
        except BaseException as exc:
            pending.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            with self._lock:
                self._pending.pop(key, None)
            pending.done.set()


def _free(resp: ChatResponse) -> ChatResponse:
    return replace(resp, prompt_tokens=0, completion_tokens=0, cached_tokens=0)


def deterministic(client: ChatClient) -> bool:
    """True when the client samples at temperature 0 (clients without the setting, like the mocks,
    count as deterministic)."""
    return getattr(client, "temperature", 0.0) == 0


class CachedChat:
    """A ChatClient for one rollout: sends requests through a shared ChatCache (or straight to the
    client when there is none) and counts what happened to them."""

    def __init__(self, client: ChatClient, cache: ChatCache | None = None) -> None:
        if cache is not None and not deterministic(client):
            raise ValueError(f"{client.model}: caching needs a client that samples at temperature 0")
        self.client = client
        self.cache = cache
        self.model = client.model
        self.counts: Counter = Counter()  # hit, joined, miss, error
        self._lock = threading.Lock()

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, *,
                 max_tokens: int | None = None) -> ChatResponse:
        try:
            if self.cache is None:
                resp, how = self.client.complete(messages, tools, max_tokens=max_tokens), "miss"
            else:
                resp, how = self.cache.complete(self.client, messages, tools, max_tokens)
        except Exception:
            with self._lock:
                self.counts["error"] += 1
            raise
        with self._lock:
            self.counts[how] += 1
        return resp


# ---------------------------------------------------------------- rollouts


@dataclass
class EnvConfig:
    sub_max_chars: int = 60_000  # characters one sub-model call may read
    records_per_chunk: int = 300  # the prompt's chunk size when the sub-model writes one line per record
    sub_max_tokens: int = 8192
    planner_max_tokens: int | None = None  # rollout() only
    finalizer_max_tokens: int | None = None
    finalize_log_chars: int = 40_000
    plan_max_steps: int = 20
    recon_chars: int = 3000
    bash_timeout: float = 60.0
    max_output: int = 4000  # characters of each step's output kept in the log
    map_workers: int = 8
    sandbox: bool = True
    workspace_dir: str | None = None
    keep_workspace: bool = False
    cache: bool = True  # share sub-model and finalizer answers across rollouts; needs temperature 0

    def prompt_values(self) -> dict[str, Any]:
        return {"max_output": self.max_output, "sub_max_chars": self.sub_max_chars,
                "records_per_chunk": self.records_per_chunk}


@dataclass
class Rollout:
    status: str
    reward: float = 0.0
    score: float = 0.0  # official OOLONG score of the answer
    score_lenient: float = 0.0
    budget: int = 0
    answer: str | None = None
    completion: str = ""  # the planner's reply
    plan: dict[str, Any] | None = None
    problems: list[str] = field(default_factory=list)  # why the plan was rejected
    plan_stats: dict[str, Any] = field(default_factory=dict)
    sub_calls: int = 0  # counted against the budget, answers from the cache included
    sub_calls_physical: int = 0  # sub-model requests that reached the endpoint
    cache_hits: int = 0  # sub-model and finalizer requests answered from the cache or joined in flight
    llm_rounds: int = 0  # see llm_rounds
    usage: dict[str, dict[str, int]] = field(default_factory=dict)  # per role; tokens actually spent
    seconds: float = 0.0
    steps: list[dict[str, Any]] = field(default_factory=list)  # per step: type, calls, error, exit code, seconds
    log: str = ""  # the steps and their outputs, before the finalizer's cut
    error: str | None = None
    workspace: str | None = None

    def record(self, *, keep_log: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if not keep_log:
            data.pop("log")
        return data


def llm_rounds(steps: list[StepResult], *, planner: int = 1, finalizer: bool = True) -> int:
    """Model calls on the critical path, made one after another: the planner's turns, each step that
    called the sub-model (the calls of one llm_map run in parallel, so they count once) and the
    finalizer. This is the latency of a plan in model rounds, whatever the hardware."""
    return planner + sum(1 for r in steps if r.calls) + int(finalizer)


class PlanEnv:
    """Runs and scores plans. Rollouts may run in parallel threads and share the cache."""

    def __init__(self, sub: ChatClient, finalizer: ChatClient | None = None, config: EnvConfig | None = None,
                 cache: ChatCache | None = None) -> None:
        self.sub = sub
        self.finalizer = finalizer or sub
        self.cfg = config or EnvConfig()
        resolve_sandbox(self.cfg.sandbox)  # fail here, not in every rollout, when commands cannot be sandboxed
        self.cache = cache if cache is not None else ChatCache() if self.cfg.cache else None
        if self.cache is not None:
            for client in (self.sub, self.finalizer):
                if not deterministic(client):
                    raise ValueError(f"{client.model}: caching needs temperature 0; set EnvConfig(cache=False)")
        self.system = P.plan1_system(self.cfg.prompt_values())

    def messages(self, item: Item, budget: int) -> list[dict[str, str]]:
        """The planner's prompt."""
        user = P.PLAN1_USER.format(recon=recon(item.context, self.cfg.recon_chars), question=item.question,
                                   budget=budget)
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user}]

    def rollout(self, item: Item, budget: int, planner: ChatClient) -> Rollout:
        """Ask the planner for a plan, then evaluate it."""
        start = time.monotonic()
        meter = UsageMeter()
        try:
            resp = planner.complete(self.messages(item, budget), max_tokens=self.cfg.planner_max_tokens)
        except Exception:
            return Rollout("error", budget=budget, error=traceback.format_exc(limit=4),
                           seconds=round(time.monotonic() - start, 2))
        meter.record("planner", resp)
        result = self.evaluate(item, budget, resp.content, meter=meter)
        result.seconds = round(time.monotonic() - start, 2)
        return result

    def evaluate(self, item: Item, budget: int, completion: str, *, meter: UsageMeter | None = None) -> Rollout:
        """Run the plan in a planner's reply and score it. Whatever the plan or the models do, the
        outcome is a Rollout, not an exception."""
        if not isinstance(budget, int) or budget < 0:
            raise ValueError(f"the budget must be a whole number of calls, not {budget!r}")
        start = time.monotonic()
        meter = meter or UsageMeter()
        out = Rollout("ok", budget=budget, completion=completion)
        plan, status, problems = extract_plan(completion, self.cfg.plan_max_steps)
        if plan is None:
            out.status, out.problems, out.llm_rounds = status, problems, 1
        else:
            out.plan, out.plan_stats = plan, plan_stats(plan)
            sub, fin = CachedChat(self.sub, self.cache), CachedChat(self.finalizer, self.cache)
            try:
                self._execute(item, budget, plan, sub, fin, meter, out)
            except Exception:
                out.status, out.error = "error", traceback.format_exc(limit=6)
            failed = sub.counts["error"] + fin.counts["error"]
            if failed and out.status != "error":
                out.status, out.error = "error", f"{failed} model call(s) failed; see the log"
            out.sub_calls_physical = sub.counts["miss"]
            out.cache_hits = sum(c.counts["hit"] + c.counts["joined"] for c in (sub, fin))
        out.reward = out.score if out.status in SCORED else 0.0
        out.usage = meter.as_dict()
        out.seconds = round(time.monotonic() - start, 2)
        return out

    def _execute(self, item: Item, budget: int, plan: dict[str, Any], sub: CachedChat, fin: CachedChat,
                 meter: UsageMeter, out: Rollout) -> None:
        cfg = self.cfg
        calls = CallBudget(budget)
        ws = Workspace.create(cfg.workspace_dir, sandbox=cfg.sandbox, keep=cfg.keep_workspace)
        if cfg.keep_workspace:
            out.workspace = str(ws.root)
        try:
            ws.write("context.txt", item.context)
            tools = Toolbox(ws, SubModel(sub, meter, calls, cfg.sub_max_chars, cfg.sub_max_tokens),
                            ToolSettings(cfg.bash_timeout, cfg.max_output, cfg.map_workers))
            results = run_steps(plan, tools, stop_on=(BudgetExceeded,))
        finally:
            ws.cleanup()
        out.sub_calls = calls.used
        out.steps = [{"type": r.step["type"], "calls": r.calls, "error": r.error, "exit_code": r.exit_code,
                      "seconds": r.seconds} for r in results]
        out.log = render_log(results)
        if results[-1].error == BudgetExceeded.__name__:
            out.status, out.llm_rounds = "budget_exceeded", llm_rounds(results, finalizer=False)
            return
        out.answer, _, _ = finalize(fin, meter, item.question, out.log, log_chars=cfg.finalize_log_chars,
                                    max_tokens=cfg.finalizer_max_tokens)
        out.llm_rounds = llm_rounds(results)
        scores = score(out.answer, item)
        out.score, out.score_lenient = scores["score"], scores["score_lenient"]
        out.status = "exec_error" if any(r.failed for r in results) else "ok" if out.answer else "no_answer"
