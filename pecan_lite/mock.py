"""Test doubles that make no network calls and cost nothing.

- `ScriptedChat` replays fixed responses, for unit tests of the agent loop.
- `HeuristicChat` is a rule-based stand-in that plays every role (planner, executor, solo agent,
  sub-model, finalizer, direct, and the single-turn planner of env.PlanEnv). On documents from
  `synthetic_items` its sub-model labels records exactly, so every method should score 1.0. On real
  OOLONG data it still runs the whole pipeline, but its answers are meaningless. Above temperature 0
  its single-turn plans vary like samples and sometimes go wrong (see `plan_reply`); its other roles
  answer the same at any temperature.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import threading
from collections import Counter
from typing import Any, Callable

from . import prompts as P
from .llm import ChatResponse, ToolCall, _new_id
from .oolong import Item

KEYWORDS = {
    "alpha": ("apple", "anchor", "acorn"),
    "beta": ("butter", "bridge", "button"),
    "gamma": ("garden", "guitar", "galaxy"),
}
_FILLER = "the a of to and in is on for with as at by from this that over under near very".split()
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
INSPECT = "wc -c context.txt && grep -c '^Date:' context.txt && head -n 1 context.txt"


def tool_response(name: str, **arguments: Any) -> ChatResponse:
    call_id = _new_id()
    call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return ChatResponse(
        content="",
        tool_calls=[ToolCall(call_id, name, arguments)],
        message={"role": "assistant", "content": "", "tool_calls": [call]},
    )


def text_response(text: str) -> ChatResponse:
    return ChatResponse(content=text, message={"role": "assistant", "content": text})


class ScriptedChat:
    """Replays responses in order; an entry may also be a function of the messages."""

    model = "mock-scripted"

    def __init__(self, script: list[ChatResponse | Callable[[list[dict]], ChatResponse]]) -> None:
        self.script = list(script)
        self.seen: list[list[dict[str, Any]]] = []

    def complete(self, messages, tools=None, *, max_tokens=None) -> ChatResponse:
        self.seen.append([dict(m) for m in messages])
        if not self.script:
            raise RuntimeError("the script has no more responses")
        entry = self.script.pop(0)
        return entry(messages) if callable(entry) else entry


# ---------------------------------------------------------------- synthetic data


def synthetic_document(n_records: int, rng: random.Random) -> tuple[str, Counter]:
    rules = "; ".join(f"{label} if it mentions {', '.join(words)}" for label, words in KEYWORDS.items())
    header = (
        f"The following lines contain {n_records} short messages, one per line. Each line has a date, a user ID "
        f"and a message. Each message has one of these labels: {', '.join(KEYWORDS)}. A message is {rules}."
    )
    counts: Counter = Counter()
    lines = [header]
    for _ in range(n_records):
        label = rng.choices(list(KEYWORDS), weights=(5, 3, 2))[0]
        counts[label] += 1
        words = rng.sample(_FILLER, 6) + [rng.choice(KEYWORDS[label])]
        rng.shuffle(words)
        when = f"{rng.choice(_MONTHS)} {rng.randint(1, 28):02d}, {rng.randint(2022, 2024)}"
        lines.append(f"Date: {when} || User: {rng.randint(10000, 99999)} || Instance: {' '.join(words)}")
    lines.append(header)
    return "\n".join(lines), counts


def synthetic_items(n_docs: int = 2, n_records: int = 120, seed: int = 0) -> list[Item]:
    """Two OOLONG-style questions per document: the most common label, and the count of one label."""
    rng = random.Random(seed)
    labels = list(KEYWORDS)
    items = []
    for d in range(n_docs):
        while True:  # the most common label must be unique
            doc, counts = synthetic_document(n_records, rng)
            ranked = counts.most_common()
            if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
                break
        shared = dict(dataset="synthetic", context_len=len(doc) // 4, window_id=str(d), task_group="counting", context=doc)
        items.append(Item(
            id=f"syn{d}-most", task="TASK_TYPE.MOST_FREQ", answer_type="ANSWER_TYPE.LABEL",
            question=(
                "In the above data, which of the labels is the most common? Give your final answer in the form "
                f"'Label: answer' where answer is one of the labels: {', '.join(labels)}."
            ),
            answer=repr([ranked[0][0]]), **shared,
        ))
        target = labels[(d + 1) % len(labels)]
        items.append(Item(
            id=f"syn{d}-count", task="TASK_TYPE.NUMERIC_ONE_CLASS", answer_type="ANSWER_TYPE.NUMERIC",
            question=(
                f"In the above data, how many data points should be classified as label '{target}'? "
                "Give your final answer in the form 'Answer: number'."
            ),
            answer=repr([counts[target]]), **shared,
        ))
    return items


# ---------------------------------------------------------------- the rule-based model


def classify(line: str) -> str:
    words = set(re.findall(r"[a-z]+", line.lower()))
    return next((label for label, keys in KEYWORDS.items() if words & set(keys)), "unknown")


def counts_in(text: str) -> dict[str, int]:
    """Counts as printed by `uniq -c`, e.g. '     37 beta'."""
    return {m.group(2): int(m.group(1)) for m in re.finditer(r"^\s*(\d+)\s+(\S[^\n]*?)\s*$", text, re.M)}


def answer_from_counts(question: str, counts: dict[str, int]) -> str:
    counts = {k: v for k, v in counts.items() if k in KEYWORDS}
    asked = re.search(r"label '([^']+)'", question)
    if "how many" in question and asked:
        return f"Answer: {counts.get(asked.group(1), 0)}"
    if not counts:
        return "Label: unknown"
    pick = min if "least common" in question else max
    return f"Label: {pick(counts, key=counts.get)}"


def standard_steps(chunk_lines: int = 40) -> list[dict[str, str]]:
    return [
        {
            "type": "bash",
            "command": f"mkdir -p chunks && grep '^Date:' context.txt > records.txt && split -l {chunk_lines} records.txt chunks/part_ && ls chunks | wc -l",
            "purpose": "split the records into chunks",
        },
        {
            "type": "llm_map",
            "input": "chunks/part_*",
            "question": f"For each line, output its position (1, 2, ...), a tab, and its label ({', '.join(KEYWORDS)}). One line per input line, nothing else.",
            "output": "labels",
            "purpose": "label every record",
        },
        {
            "type": "bash",
            "command": "cat labels/* | cut -f2 | sort | uniq -c | sort -rn > counts.txt && cat counts.txt",
            "purpose": "count the labels",
        },
    ]


def keyword_steps() -> list[dict[str, str]]:
    """Count the labels with awk alone, by the keywords that define them: no sub-model calls, and right
    on synthetic documents only."""
    tests = "; else ".join(f'if (l ~ /{"|".join(words)}/) c["{label}"]++' for label, words in KEYWORDS.items())
    return [{
        "type": "bash",
        "command": f"awk '/^Date:/ {{l = tolower($0); {tests}}} END {{for (k in c) print c[k], k}}' context.txt | sort -rn",
        "purpose": "count the labels by their keywords",
    }]


MISTAKES = ("over_budget", "prose", "unknown_step", "records_left_out")


def plan_reply(records: int, budget: int, rng: random.Random | None = None, *, max_chunk: int = 300,
               mistake: str | None = None) -> str:
    """The rule-based planner's reply to prompts.PLAN1_USER for a document of `records` records.

    It labels every record with the sub-model, in chunks of at most `max_chunk` records, using as many
    calls as the budget allows, or a random number of them when given an rng; when the budget cannot
    cover the records, it counts by keywords instead. `mistake`, one of MISTAKES, spoils the plan the
    way sampled plans go wrong: chunks too small for the budget, prose instead of JSON, an unknown step
    type, or a fifth of the records left out. The first and last change nothing when the plan counts
    by keywords, and the first nothing when even one record per chunk fits the budget."""
    if mistake is not None and mistake not in MISTAKES:
        raise ValueError(f"unknown mistake {mistake!r}; choose from {', '.join(MISTAKES)}")
    chunked = 0 < records and math.ceil(records / max_chunk) <= budget
    steps = keyword_steps()
    if chunked:
        calls = min(budget if rng is None else rng.randint(math.ceil(records / max_chunk), budget), records)
        steps = standard_steps(math.ceil(records / calls))
    if mistake == "prose":
        return "Split the records into chunks, label every record with the sub-model, then count the labels."
    if mistake == "unknown_step":
        steps = [{"type": "python", "code": "print(open('context.txt').read().count('Date:'))"}]
    elif mistake == "over_budget" and chunked and records > budget:
        # chunks of at most (records - 1) / budget records make more than `budget` of them
        spread = budget + (rng.randint(0, budget) if rng is not None else 0)
        steps = standard_steps(max(1, (records - 1) // spread))
    elif mistake == "records_left_out" and chunked:
        steps[0]["command"] = steps[0]["command"].replace(
            "grep '^Date:' context.txt", f"grep '^Date:' context.txt | head -n {records * 4 // 5}")
    return f"```json\n{json.dumps({'steps': steps}, indent=1)}\n```"


_RENDERED = re.compile(
    r"^\d+\. (?:bash: (?P<command>.+)|(?P<kind>llm_query|llm_map): \w+=(?P<input>\S+) \w+=(?P<output>\S+)\n"
    r"\s+question: (?P<question>.+))$",
    re.M,
)


def steps_from_rendered(text: str) -> list[dict[str, str]]:
    """Read back a plan written by plan.render_plan."""
    steps = []
    for m in _RENDERED.finditer(text):
        if m.group("command"):
            steps.append({"type": "bash", "command": m.group("command")})
        else:
            steps.append({k: m.group(k) for k in ("input", "output", "question")} | {"type": m.group("kind")})
    return steps


def step_call(step: dict[str, str]) -> ChatResponse:
    if step["type"] == "bash":
        return tool_response("bash", command=step["command"])
    if step["type"] == "llm_query":
        return tool_response("llm_query", input_file=step["input"], question=step["question"], output_file=step["output"])
    return tool_response("llm_map", input_glob=step["input"], question=step["question"], output_dir=step["output"])


def _question(messages: list[dict[str, Any]]) -> str:
    content = str(messages[1]["content"]) if len(messages) > 1 else ""
    if content.startswith("Question: "):
        return re.split(r"\n\n(?:Inspect context\.txt|Execution log:)", content[len("Question: ") :])[0]
    return content.rsplit("\n\n", 1)[-1]  # direct: the question follows the document


class HeuristicChat:
    """A rule-based stand-in for a model (see the module docstring). Thread-safe. At temperature 0 it
    always answers the same; above 0 its single-turn plans vary (see `plan_reply`)."""

    model = "mock-heuristic"

    def __init__(self, temperature: float = 0.0, seed: int | str = 0) -> None:
        self.temperature = temperature
        self.seed = seed
        self._lock = threading.Lock()
        self._draws: Counter = Counter()

    def complete(self, messages, tools=None, *, max_tokens=None) -> ChatResponse:
        system = str(messages[0]["content"])
        observations = [str(m["content"]) for m in messages if m["role"] == "tool"]
        question = _question(messages)
        if system.startswith("You are the planner"):
            if not observations:
                resp = tool_response("bash", command=INSPECT)
            else:
                notes = "Records are the lines that start with 'Date:'; the first and last lines are a header."
                resp = tool_response("submit_plan", notes=notes, steps=standard_steps())
        elif system.startswith("You plan how to answer a question about a long document"):
            resp = text_response(self._plan1(system, str(messages[1]["content"]), messages))
        elif system.startswith("You are the executor"):
            resp = self._follow(steps_from_rendered(system.split("\nPlan:\n", 1)[-1]), observations, question)
        elif system.startswith("You answer a question about a long document"):
            resp = self._follow([{"type": "bash", "command": INSPECT}, *standard_steps()], observations, question)
        elif system == P.SUB_SYSTEM:
            m = re.search(r"<text>\n(.*)\n</text>", str(messages[1]["content"]), re.S)
            lines = [line for line in (m.group(1) if m else "").splitlines() if line.strip()]
            resp = text_response("\n".join(f"{i}\t{classify(line)}" for i, line in enumerate(lines, 1)))
        elif system == P.FINALIZE_SYSTEM:
            last_step = str(messages[1]["content"]).split("## Step")[-1]
            resp = text_response(answer_from_counts(question, counts_in(last_step)))
        elif system == P.DIRECT_SYSTEM:
            records = [line for line in str(messages[1]["content"]).splitlines() if line.startswith("Date:")]
            resp = text_response(answer_from_counts(question, Counter(map(classify, records))))
        else:
            raise ValueError("HeuristicChat does not recognise this system prompt")
        resp.prompt_tokens = sum(len(str(m.get("content") or "")) for m in messages) // 4
        resp.completion_tokens = len(resp.content) // 4 + 20 * len(resp.tool_calls) + 1
        return resp

    def _plan1(self, system: str, user: str, messages: list[dict[str, Any]]) -> str:
        records = re.search(r'^- "Date:": ([\d,]+) lines', user, re.M)  # from env.recon
        budget = re.search(r"Budget: at most (\d+) sub-model calls", user)
        chunk = re.search(r"keep chunks to at most (\d+) records", system)
        rng = self._rng(messages)
        # sampled plans go wrong more often the hotter the sampling
        mistake = rng.choice(MISTAKES) if rng is not None and rng.random() < min(0.8, 0.4 * self.temperature) else None
        return plan_reply(int(records.group(1).replace(",", "")) if records else 0, int(budget.group(1)) if budget else 0,
                          rng, max_chunk=int(chunk.group(1)) if chunk else 300, mistake=mistake)

    def _rng(self, messages: list[dict[str, Any]]) -> random.Random | None:
        """None at temperature 0. Above it, the n-th request with the same messages gets the n-th of a
        fixed series of generators, so a group of samples comes out the same whatever the order of
        the threads that ask for them."""
        if not self.temperature:
            return None
        key = hashlib.sha256(json.dumps(messages, sort_keys=True, default=str).encode()).hexdigest()
        with self._lock:
            n = self._draws[key]
            self._draws[key] += 1
        return random.Random(f"{self.seed}/{key}/{n}")

    @staticmethod
    def _follow(steps: list[dict[str, str]], observations: list[str], question: str) -> ChatResponse:
        if len(observations) < len(steps):
            return step_call(steps[len(observations)])
        counts = counts_in(observations[-1]) if observations else {}
        return tool_response("finish", answer=answer_from_counts(question, counts))
