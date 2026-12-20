"""OOLONG-synth: offline loading, stratified sampling and scoring.

Two scorers:
- `score_official` ports the benchmark's own scorer (github.com/abertsch72/oolong,
  src/eval/eval_helpers.py: synth_attempt_answer_parse and synth_process_response). It is strict: the
  text after the last colon must match exactly, case included, and only the first of several tied gold
  answers counts. Use it to compare with published numbers.
- `score_lenient` follows the metric this repository used before (skyrl-agent/eval_em.py, score_item),
  extended to every label set and answer type: case-insensitive, and it finds the label, phrase, number
  or date inside the answer.
Both give NUMERIC answers 0.75 ** |error|.
"""
from __future__ import annotations

import ast
import os
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any, Iterable

DATASET = "oolongbench/oolong-synth"
META_COLUMNS = ["id", "dataset", "context_len", "context_window_id", "task_group", "task", "answer_type", "question", "answer"]
PHRASES = ("more common", "less common", "same frequency")
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
_MONTH_RE = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


@dataclass
class Item:
    id: str
    dataset: str
    context_len: int  # tokens, as the benchmark defines it
    window_id: str
    task_group: str
    task: str
    answer_type: str  # e.g. ANSWER_TYPE.LABEL
    question: str
    answer: str  # raw gold answer, e.g. "['spam']", "[4]" or "[datetime.date(2023, 10, 21)]"
    context: str = ""

    def meta(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("context")
        return data


# ---------------------------------------------------------------- loading


def load_split(split: str = "validation"):
    """Load a split from the local Hugging Face cache, without network access."""
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset

    return load_dataset(DATASET, split=split)


def parse_length(text: str) -> int:
    """'8k' -> 8192, '1m' -> 1048576, '4096' -> 4096."""
    t = text.strip().lower()
    scale = {"k": 1024, "m": 1024 * 1024}.get(t[-1:], 1)
    return int(float(t[:-1] if scale > 1 else t) * scale)


def short_type(answer_type: str) -> str:
    return answer_type.rsplit(".", 1)[-1]


def select(
    rows: Iterable[dict[str, Any]],
    *,
    datasets: set[str] | None = None,
    lengths: set[int] | None = None,
    answer_types: set[str] | None = None,
    task_groups: set[str] | None = None,
    ids: set[str] | None = None,
    per_cell: int | None = None,
    seed: int = 0,
) -> list[int]:
    """Indices of a stratified sample: up to `per_cell` questions from each (dataset, context_len)
    cell, taken in turn from the cell's context windows. Deterministic for a given seed."""
    cells: dict[tuple, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        if datasets and row["dataset"] not in datasets:
            continue
        if lengths and row["context_len"] not in lengths:
            continue
        if answer_types and short_type(row["answer_type"]) not in answer_types:
            continue
        if task_groups and row["task_group"] not in task_groups:
            continue
        if ids and str(row["id"]) not in ids:
            continue
        cells[(row["dataset"], row["context_len"])][str(row["context_window_id"])].append(i)
    rng = random.Random(seed)
    chosen: list[int] = []
    for key in sorted(cells):
        windows = cells[key]
        order = sorted(windows)
        rng.shuffle(order)
        queues = [list(windows[w]) for w in order]
        for queue in queues:
            rng.shuffle(queue)
        limit = per_cell or sum(map(len, queues))
        picked: list[int] = []
        while len(picked) < limit and any(queues):
            for queue in queues:
                if queue and len(picked) < limit:
                    picked.append(queue.pop())
        chosen.extend(picked)
    return sorted(chosen)


def load_items(split: str = "validation", *, with_context: bool = True, **filters: Any) -> list[Item]:
    ds = load_split(split)
    meta = ds.select_columns(META_COLUMNS)
    indices = select(meta, **filters)
    if with_context:
        rows = ds.select(indices).select_columns(META_COLUMNS + ["context_window_text"])
    else:
        rows = meta.select(indices)
    return [
        Item(
            id=str(row["id"]),
            dataset=row["dataset"],
            context_len=int(row["context_len"]),
            window_id=str(row["context_window_id"]),
            task_group=row["task_group"],
            task=row["task"],
            answer_type=row["answer_type"],
            question=row["question"],
            answer=row["answer"],
            context=row.get("context_window_text", "") if with_context else "",
        )
        for row in rows
    ]


# ---------------------------------------------------------------- scoring


def score(response: str | None, item: Item) -> dict[str, float]:
    return {
        "score": score_official(response, item.answer, item.answer_type),
        "score_lenient": score_lenient(response, item.answer, item.answer_type, item.question),
    }


def gold_answers(raw: str) -> list[Any]:
    """Every gold answer (several when tied); dates become datetime.date."""
    if "datetime" in raw:
        return [date(int(y), int(m), int(d)) for y, m, d in re.findall(r"datetime\.date\((\d+),\s*(\d+),\s*(\d+)\)", raw)]
    value = ast.literal_eval(raw)
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _official_parse(answer: str) -> str:
    if ":" not in answer:
        if len(answer) < 20:
            return answer
        parts = answer.split()
        return parts[-1] if parts else ""
    candidate = answer.split(":")[-1].strip().replace("*", "").replace("[", "").replace("]", "")
    if len(candidate) >= 20:
        for phrase in PHRASES:
            if phrase in candidate:
                return phrase
    return candidate


def score_official(response: str | None, raw_gold: str, answer_type: str) -> float:
    """The benchmark's scorer, ported line by line (see the module docstring)."""
    if not response:
        return 0.0
    if "datetime" not in raw_gold:
        gold: Any = ast.literal_eval(raw_gold)[0]
    else:
        gold = datetime.strptime(raw_gold, "[datetime.date(%Y, %m, %d)]")
    pred = _official_parse(response)
    if str(pred) == str(gold):
        return 1.0
    if pred in PHRASES:
        return 1.0 if pred in str(gold) else 0.0
    if answer_type == "ANSWER_TYPE.NUMERIC":
        try:
            return 0.75 ** abs(int(gold) - int(pred))
        except (TypeError, ValueError):
            return 0.0
    if answer_type == "ANSWER_TYPE.DATE":
        from dateutil import parser  # outside the try: without python-dateutil every date would score 0

        try:
            return float(parser.parse(pred) == gold)
        except Exception:
            return 0.0
    return 0.0


def label_set(question: str) -> list[str]:
    """The labels a LABEL question lists ('... one of the labels: a, b, c.')."""
    m = re.search(r"one of the labels:\s*(.+?)\.?\s*$", question, re.S)
    return [x.strip() for x in m.group(1).split(",") if x.strip()] if m else []


def comparison_phrases(question: str) -> list[str]:
    """The phrases a COMPARISON question allows ("... where [X] is 'more common than', ...")."""
    m = re.search(r"where \[X\] is (.*)$", question, re.S)
    found = re.findall(r"'([^']+)'", m.group(1)) if m else []
    return found or ["more common than", "less common than", "same frequency as"]


def _after_answer(text: str) -> str:
    """As in eval_em.py: the text after the first 'answer:', lowercased; otherwise all of it."""
    m = re.search(r"answer:\s*(.*)", text, re.I | re.S)
    tail = (m.group(1) if m else text).strip().lower()
    return tail or text.strip().lower()


def _after_last_prefix(text: str) -> str:
    found = list(re.finditer(r"(?:answer|date)\s*:", text, re.I))
    return (text[found[-1].end() :] if found else text).strip()


def _number(text: str) -> float | None:
    m = re.search(rf"\[\s*({_NUM})\s*\]", text) or re.search(f"({_NUM})", text)
    return float(m.group(1)) if m else None


def _month(name: str) -> int:
    return next(i for i, full in enumerate(_MONTHS, 1) if full.startswith(name.lower()[:3]))


def _date(text: str) -> date | None:
    patterns = [
        (r"(\d{1,2})/(\d{1,2})/(\d{4})", lambda g: date(int(g[2]), int(g[0]), int(g[1]))),
        (r"(\d{4})-(\d{1,2})-(\d{1,2})", lambda g: date(int(g[0]), int(g[1]), int(g[2]))),
        (_MONTH_RE + r"\.?\s+(\d{1,2}),?\s+(\d{4})", lambda g: date(int(g[2]), _month(g[0]), int(g[1]))),
    ]
    found = []
    for pattern, build in patterns:
        m = re.search(pattern, text, re.I)
        if m:
            try:
                found.append((m.start(), build(m.groups())))
            except ValueError:
                pass
    return min(found)[1] if found else None


def _month_year(text: str) -> tuple[int, int] | None:
    m = re.search(_MONTH_RE + r"\.?,?\s+(\d{4})", text, re.I)
    if m:
        return int(m.group(2)), _month(m.group(1))
    m = re.search(r"\b(\d{1,2})/(\d{4})\b", text)
    return (int(m.group(2)), int(m.group(1))) if m else None


def score_lenient(response: str | None, raw_gold: str, answer_type: str, question: str = "") -> float:
    """The repository's earlier metric (skyrl-agent/eval_em.py, score_item), extended to every label set
    and answer type. On the logs behind the old README it gives the same score as score_item for every
    question. Case-insensitive; uses the first gold answer, like the official scorer."""
    if not response:
        return 0.0
    golds = gold_answers(raw_gold)
    gold = golds[0]
    tail = _after_answer(response)
    kind = short_type(answer_type)
    if kind == "LABEL":
        # longest first, so that 'informal' is not read as 'formal'
        labels = sorted({*label_set(question), *(str(g) for g in golds)}, key=len, reverse=True)
        found = next((label for label in labels if label.lower() in tail), None)
        return float(found is not None and found.lower() == str(gold).lower())
    if kind == "COMPARISON":
        found = next((p for p in comparison_phrases(question) if p.lower() in tail), None)
        return float(found is not None and found.lower() == str(gold).lower())
    if kind == "DATE":
        return float(_date(_after_last_prefix(response)) == gold)
    if kind == "MONTH_YEAR":
        pred = _month_year(_after_last_prefix(response))
        return float(pred is not None and pred == _month_year(str(gold)))
    pred = _number(tail)  # NUMERIC, USER
    try:
        target = float(gold)
    except (TypeError, ValueError):
        return float(tail == str(gold).strip().lower())
    if pred is None:
        return 0.0
    return 0.75 ** abs(pred - target) if kind == "NUMERIC" else float(pred == target)
