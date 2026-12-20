"""Prompts. They are task-agnostic on purpose: no examples from any benchmark.

Templates are filled by `planner_system`, `executor_system` and `solo_system`; `{guide}` and
`{reduce_rule}` are spliced in first, then the numeric settings.
"""
from __future__ import annotations

import hashlib
from typing import Any

GUIDE = """\
1. Learn the size and structure of context.txt: characters, lines, how records are delimited, and any header or footer text that is not data.
2. Separate what needs semantic reading (a sub-model) from what text tools can do exactly, such as counting a field that is written out in the text.
3. When a sub-model must read more than {sub_max_chars} characters, split the data into chunk files that keep records whole (for example with `split -l`). A sub-model also has to write its answer, so if it must output one line per record, keep chunks to about {records_per_chunk} records.
4. {reduce_rule}
5. Use at most {max_sub_calls} sub-model calls in total; one llm_map over N files costs N calls.
6. End by computing and printing small, checkable evidence for the answer, such as a table of counts."""

REDUCE_RULES = {
    "code": (
        "When the answer depends on counting, ranking or comparing many records, have the sub-model output one "
        "structured line per record (for example `<line number>\\t<label>`) and compute the aggregate with bash or "
        "python3. Do not ask a sub-model to count or compare across records."
    ),
    "llm": "Decide how the sub-model answers will be combined into the final answer.",
}

_BASH = (
    "- `bash`: run a shell command in the working directory (wc, head, tail, grep, sed, awk, cut, sort, uniq, split, "
    "python3). Output beyond {max_output} characters is cut, so check sizes first (`wc -c`, `grep -c`) and never print "
    "large files."
)

_AGENT_TOOLS = (
    _BASH
    + """
- `llm_query(input_file, question, output_file)`: a sub-model answers the question using only that file (at most {sub_max_chars} characters) and writes the answer to output_file.
- `llm_map(input_glob, question, output_dir)`: the same for every file matching the glob, in parallel; answers go to `<output_dir>/<input file name>`.
- `finish(answer)`: submit the final answer. This ends the task."""
)

PLANNER_SYSTEM = (
    """\
You are the planner in a two-stage system that answers a question about a long document.

The document is the file `context.txt` in your working directory. It can be far too long to read at once. Inspect it cheaply, then submit an execution plan with `submit_plan`. You do not answer the question yourself, and you cannot call language models while planning.

Tools:
"""
    + _BASH
    + """
- `submit_plan`: submit the plan. This ends planning.

An executor will run your plan in the same working directory. Each step is one of:
- `bash`: a shell command.
- `llm_query`: a sub-model answers `question` using only the file `input` (at most {sub_max_chars} characters) and writes its answer to the file `output`.
- `llm_map`: the same `question` is asked about every file matching the glob `input` (each at most {sub_max_chars} characters), in parallel; each answer is written to `<output>/<input file name>`.

How to plan:
{guide}

Write real file names, complete commands and the exact questions for the sub-model. Keep the plan short."""
)

PLANNER_USER = "Question: {question}\n\nInspect context.txt, then submit your plan with submit_plan."

EXECUTOR_SYSTEM = (
    """\
You are the executor in a two-stage system that answers a question about a long document. The document is the file `context.txt` in your working directory. A planner has inspected it and written the plan below. Carry out the plan and answer the question.

Tools:
"""
    + _AGENT_TOOLS
    + """

Rules:
- Follow the plan in order. If a step fails (wrong file name, chunk too large, malformed sub-model output), fix it and continue in the spirit of the plan.
- After each sub-model step, check that the outputs exist, are non-empty and have the expected format (`ls`, `wc -l`, `head`).
- Use only evidence derived from context.txt.
- Give the final answer exactly in the format the question asks for.
- Budget: at most {max_steps} model turns and {max_sub_calls} sub-model calls in total.

Planner notes: {notes}

Plan:
{plan}"""
)

EXECUTOR_USER = "Question: {question}"

NO_PLAN = "(The planner did not produce a plan. Inspect context.txt yourself, then answer.)"

SOLO_SYSTEM = (
    """\
You answer a question about a long document. The document is the file `context.txt` in your working directory. It can be far too long to read at once.

Tools:
"""
    + _AGENT_TOOLS
    + """

How to work:
{guide}
7. Check sub-model outputs (`ls`, `wc -l`, `head`) before relying on them.
8. Give the final answer exactly in the format the question asks for.

Budget: at most {max_steps} model turns and {max_sub_calls} sub-model calls in total."""
)

SOLO_USER = "Question: {question}"

SUB_SYSTEM = (
    "You answer questions about the text you are given, using only that text. Be exact and concise. When the "
    "question asks for a specific output format, such as one line per record, output exactly that and nothing else."
)

SUB_USER = "<text>\n{text}\n</text>\n\n{question}"

FINALIZE_SYSTEM = (
    "You are the finalizer in a two-stage system that answers a question about a long document. An execution plan "
    "was run over the document, and you get the log of its steps and outputs. Answer the question from this "
    "evidence, exactly in the format the question asks for."
)

FINALIZE_USER = "Question: {question}\n\nExecution log:\n{log}"

# The single-turn planner of env.py. The budget is in the user message, so that the system prompt is the
# same for every rollout; the summary comes before the question, so that questions about the same
# document share a prompt prefix.
PLAN1_SYSTEM = """\
You plan how to answer a question about a long document that you cannot read yourself. The document is the file `context.txt` in an otherwise empty working directory. You get a fixed summary of it, the question and a budget, and you reply with a plan. An interpreter runs the steps of the plan in order in that directory, without a model; then a finalizer model reads the log of every step (the step, its purpose and its output) and answers the question.

Steps:
- {{"type": "bash", "command": "..."}}: a shell command (grep, sed, awk, cut, sort, uniq, wc, head, tail, split, paste, python3). The log keeps at most {max_output} characters of its output.
- {{"type": "llm_query", "input": "<file>", "question": "...", "output": "<file>"}}: a sub-model answers the question using only the input file, which may hold at most {sub_max_chars} characters, and its answer is written to the output file. This costs 1 call.
- {{"type": "llm_map", "input": "<glob>", "question": "...", "output": "<directory>"}}: the same for every file matching the glob, in parallel; each answer is written to <directory>/<input file name>. This costs 1 call per file.
Any step may also have a "purpose": a few words for the finalizer.

How to plan:
1. Use bash for everything that can be read exactly from the text, such as fields that are written out. Use the sub-model only for what needs reading and judgement.
2. The sub-model sees only its input file and your question. Say in the question what the text is, what to decide (listing every possible answer) and the exact output format.
3. To cover many records, split them into chunk files that keep records whole, each at most {sub_max_chars} characters. When the sub-model writes one line per record, keep chunks to at most {records_per_chunk} records, have it write `<line number>\\t<answer>`, and count, rank and compare with bash or python3. Never ask the sub-model to count across records.
4. The whole plan is fixed before anything runs, so write commands that work whatever the data turn out to be.
5. End with a step that prints compact evidence for the answer, such as a table of counts.
6. The budget is the number of sub-model calls the whole plan may make. A plan that needs more is stopped before the call that would exceed it, and scores 0. Read only what the question needs (filter records with bash first) and size chunks so that the calls fit: N records in chunks of k records cost ceil(N/k) calls.

Reply with one JSON object, {{"steps": [...]}}, and nothing after it."""

PLAN1_USER = "Summary of context.txt:\n{recon}\n\nQuestion: {question}\n\nBudget: at most {budget} sub-model calls."

DIRECT_SYSTEM = "Answer the question about the document, exactly in the format the question asks for."

DIRECT_USER = "{context}\n\n{question}"

NUDGE = "Call one of the tools. When you are done, call `{terminal}`."

STEP_WARNING = "\n\n[Only {left} model turn(s) left: call `{terminal}` soon.]"


def _render(template: str, values: dict[str, Any], **extra: Any) -> str:
    text = template.replace("{guide}", GUIDE).replace("{reduce_rule}", REDUCE_RULES[values["reduce"]])
    return text.format(**values, **extra)


def planner_system(values: dict[str, Any]) -> str:
    return _render(PLANNER_SYSTEM, values)


def executor_system(values: dict[str, Any], plan: str, notes: str) -> str:
    return _render(EXECUTOR_SYSTEM, values, plan=plan, notes=notes)


def solo_system(values: dict[str, Any]) -> str:
    return _render(SOLO_SYSTEM, values)


def plan1_system(values: dict[str, Any]) -> str:
    return PLAN1_SYSTEM.format(**values)


def prompt_hash() -> str:
    """Fingerprint of every prompt template, recorded with each run."""
    texts = [f"{k}={v}" for k, v in sorted(globals().items()) if k.isupper() and isinstance(v, str)]
    texts += [f"REDUCE_RULES.{k}={v}" for k, v in sorted(REDUCE_RULES.items())]
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]
