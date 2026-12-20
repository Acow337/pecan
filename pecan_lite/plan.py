"""The plan object: parsing, static checks and rendering.

A plan is {"notes": str, "steps": [step, ...]} where each step is one of
  {"type": "bash", "command": ...}
  {"type": "llm_query", "input": file, "question": ..., "output": file}
  {"type": "llm_map", "input": glob, "question": ..., "output": directory}
with an optional "purpose". Being plain data, it can be checked before any model call, cached,
compared across runs, and later used as an action space for training.
"""
from __future__ import annotations

import json
from typing import Any

REQUIRED = {
    "bash": ("command",),
    "llm_query": ("input", "question", "output"),
    "llm_map": ("input", "question", "output"),
}


def parse_plan(args: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """Check the arguments of a submit_plan call. Returns (plan, []) or (None, problems)."""
    steps = args.get("steps")
    if isinstance(steps, str):
        try:
            steps = json.loads(steps)
        except json.JSONDecodeError:
            return None, ["`steps` must be a JSON array of step objects"]
    if not isinstance(steps, list) or not steps:
        return None, ["the plan has no steps"]
    problems: list[str] = []
    clean: list[dict[str, str]] = []
    for i, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            problems.append(f"step {i} is not an object")
            continue
        kind = step.get("type")
        if kind not in REQUIRED:
            problems.append(f"step {i}: type must be bash, llm_query or llm_map")
            continue
        missing = [key for key in REQUIRED[kind] if not str(step.get(key) or "").strip()]
        if missing:
            problems.append(f"step {i} ({kind}) is missing {', '.join(missing)}")
            continue
        fields = (*REQUIRED[kind], "purpose")
        clean.append({"type": kind, **{k: str(step[k]).strip() for k in fields if str(step.get(k) or "").strip()}})
    if problems:
        return None, problems
    return {"notes": str(args.get("notes") or "").strip(), "steps": clean}, []


def plan_stats(plan: dict[str, Any]) -> dict[str, Any]:
    kinds = [step["type"] for step in plan["steps"]]
    return {
        "steps": len(kinds),
        "bash": kinds.count("bash"),
        "llm_query": kinds.count("llm_query"),
        "llm_map": kinds.count("llm_map"),
        "uses_sub_model": any(kind != "bash" for kind in kinds),
    }


def render_step(step: dict[str, str]) -> str:
    if step["type"] == "bash":
        text = f"bash: {step['command']}"
    else:
        names = ("input_file", "output_file") if step["type"] == "llm_query" else ("input_glob", "output_dir")
        text = f"{step['type']}: {names[0]}={step['input']} {names[1]}={step['output']}\n   question: {step['question']}"
    if step.get("purpose"):
        text += f"\n   purpose: {step['purpose']}"
    return text


def render_plan(plan: dict[str, Any]) -> str:
    return "\n".join(f"{i}. {render_step(step)}" for i, step in enumerate(plan["steps"], 1))
