"""Tools the agents can call, and the sub-model behind llm_query and llm_map."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from . import prompts as P
from .llm import ChatClient, UsageMeter
from .sandbox import Workspace, format_output


def _spec(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties) if required is None else required,
            },
        },
    }


def _text(description: str) -> dict[str, str]:
    return {"type": "string", "description": description}


BASH = _spec("bash", "Run a shell command in the working directory and return its output.", {"command": _text("The command to run.")})

LLM_QUERY = _spec(
    "llm_query",
    "Ask a sub-model a question about one file. The answer is written to output_file.",
    {
        "input_file": _text("File to read, relative to the working directory."),
        "question": _text("The exact question or instruction for the sub-model."),
        "output_file": _text("File to write the answer to."),
    },
)

LLM_MAP = _spec(
    "llm_map",
    "Ask a sub-model the same question about every file matching a glob, in parallel. "
    "Each answer is written to <output_dir>/<input file name>.",
    {
        "input_glob": _text("Glob of input files, relative to the working directory, e.g. chunks/part_*."),
        "question": _text("The exact question or instruction for the sub-model."),
        "output_dir": _text("Directory for the answers."),
    },
)

FINISH = _spec("finish", "Submit the final answer. This ends the task.", {"answer": _text("The final answer, in the format the question asks for.")})

SUBMIT_PLAN = _spec(
    "submit_plan",
    "Submit the execution plan. This ends planning.",
    {
        "notes": _text("Facts about context.txt the executor needs: size, record format, text that is not data."),
        "steps": {
            "type": "array",
            "description": "The steps, in order.",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["bash", "llm_query", "llm_map"]},
                    "command": _text("bash: the command."),
                    "input": _text("llm_query: the input file. llm_map: the glob of input files."),
                    "question": _text("llm_query and llm_map: the exact question for the sub-model."),
                    "output": _text("llm_query: the output file. llm_map: the output directory."),
                    "purpose": _text("Why this step is needed, in a few words."),
                },
                "required": ["type"],
            },
        },
    },
    required=["steps"],
)


class BudgetExceeded(RuntimeError):
    pass


class CallBudget:
    """Caps the number of sub-model calls for one question."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0
        self._lock = threading.Lock()

    def reserve(self, n: int) -> None:
        with self._lock:
            if self.used + n > self.limit:
                left = self.limit - self.used
                raise BudgetExceeded(f"this needs {n} sub-model calls but only {left} of {self.limit} are left")
            self.used += n


class SubModel:
    def __init__(self, client: ChatClient, meter: UsageMeter, budget: CallBudget, max_chars: int, max_tokens: int) -> None:
        self.client = client
        self.meter = meter
        self.budget = budget
        self.max_chars = max_chars
        self.max_tokens = max_tokens

    def ask(self, text: str, question: str) -> str:
        messages = [
            {"role": "system", "content": P.SUB_SYSTEM},
            {"role": "user", "content": P.SUB_USER.format(text=text, question=question)},
        ]
        resp = self.client.complete(messages, max_tokens=self.max_tokens)
        self.meter.record("sub", resp)
        return resp.content.strip()


@dataclass
class ToolSettings:
    bash_timeout: float = 60.0
    max_output: int = 4000
    map_workers: int = 8


class Toolbox:
    """Tool implementations bound to one working directory. Each returns the observation text."""

    def __init__(self, ws: Workspace, sub: SubModel, settings: ToolSettings) -> None:
        self.ws = ws
        self.sub = sub
        self.settings = settings
        self.counts = {"bash": 0, "llm_query": 0, "llm_map": 0}
        self._lock = threading.Lock()

    def _tick(self, name: str) -> None:
        with self._lock:
            self.counts[name] += 1

    def bash(self, args: dict[str, Any]) -> str:
        return self.run_bash(_arg(args, "command"))[0]

    def run_bash(self, command: str) -> tuple[str, int | None]:
        """The observation, and the exit code (None when the command timed out)."""
        self._tick("bash")
        out, code = self.ws.bash(command, timeout=self.settings.bash_timeout)
        return format_output(out, code, self.settings.max_output), code

    def llm_query(self, args: dict[str, Any]) -> str:
        self._tick("llm_query")
        src = self.ws.path(_arg(args, "input_file"))
        dst = self.ws.path(_arg(args, "output_file"))
        question = _arg(args, "question")
        text = self._read(src)
        self.sub.budget.reserve(1)
        answer = self.sub.ask(text, question)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(_as_file(answer), encoding="utf-8")
        return f"Wrote {len(answer)} characters to {args['output_file']}.\n{_preview(answer)}"

    def llm_map(self, args: dict[str, Any]) -> str:
        self._tick("llm_map")
        pattern = _arg(args, "input_glob")
        parts = PurePosixPath(pattern)
        if parts.is_absolute() or ".." in parts.parts:
            raise ValueError("input_glob must be a relative path inside the working directory")
        question = _arg(args, "question")
        out_dir = self.ws.path(_arg(args, "output_dir"))
        files = sorted(p for p in self.ws.root.glob(pattern) if p.is_file() and out_dir not in p.parents)
        if not files:
            raise ValueError(f"no files match {pattern!r} (files inside the output directory are not inputs)")
        if len({p.name for p in files}) < len(files):
            raise ValueError(f"the files matching {pattern!r} must have distinct names, since answers are named after them")
        texts, problems = [], []
        for p in files:
            try:
                texts.append(self._read(p))
            except ValueError as exc:
                problems.append(str(exc))
        if problems:
            raise ValueError(f"{len(problems)} of {len(files)} files cannot be sent: " + "; ".join(problems[:3]))
        self.sub.budget.reserve(len(files))
        out_dir.mkdir(parents=True, exist_ok=True)

        def ask(i: int) -> tuple[str, str | None]:
            try:
                return self.sub.ask(texts[i], question), None
            except Exception as exc:
                return "", f"{files[i].name}: {type(exc).__name__}: {exc}"

        workers = max(1, min(self.settings.map_workers, len(files)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(ask, range(len(files))))
        for p, (answer, _) in zip(files, results):
            (out_dir / p.name).write_text(_as_file(answer), encoding="utf-8")
        failed = [err for _, err in results if err]
        rel = out_dir.relative_to(self.ws.root)
        total = sum(len(answer) for answer, _ in results)
        lines = [f"Wrote {len(files)} answers to {rel}/ ({total} characters in total)."]
        if failed:
            lines.append(f"{len(failed)} calls failed and left empty files: " + "; ".join(failed[:3]))
        lines.append(f"First answer ({rel}/{files[0].name}):\n{_preview(results[0][0])}")
        return "\n".join(lines)

    def _read(self, path: Path) -> str:
        if not path.is_file():
            raise ValueError(f"{path.name} does not exist")
        text = path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            raise ValueError(f"{path.name} is empty")
        if len(text) > self.sub.max_chars:
            raise ValueError(
                f"{path.name} has {len(text)} characters; one sub-model call takes at most {self.sub.max_chars}, "
                "so split it first"
            )
        return text


def _arg(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing argument {key!r}")
    return value


def _as_file(text: str) -> str:
    """End non-empty text with a newline, so that `cat a b` keeps the last line of a apart from b."""
    return text if not text or text.endswith("\n") else text + "\n"


def _preview(text: str, limit: int = 600) -> str:
    return text if len(text) <= limit else f"{text[:limit]}\n...[{len(text) - limit} more characters]"
