"""Training tasks from OOLONG-synth's validation split (task T1 in TASKS.md).

Every validation window comes twice: as the model sees it (`context_window_text`), and with each
record's gold label appended (`context_window_text_with_labels`). From the labelled copy this module:

- parses each window into records (date, user, instance text, label);
- answers OOLONG's own questions from those records (`verify`), which checks the parser and the
  question semantics against the official gold answers;
- asks new questions with exact gold answers, in OOLONG's own wording so that the official scorer
  applies unchanged. It does so on OOLONG's windows and on new windows of any length assembled from
  the same records.

Only the validation split (trec_coarse, spam) is used. The test split stays held out for evaluation.

Semantics established by `verify`, which agrees with every validation question up to 128K except two
data errors (KNOWN_GOLD_ERRORS):
- A LABEL question without a subset lists every label of the dataset; a label absent from the data
  counts as 0, so it can be the least common. With a subset, it lists only the labels present in the
  subset. Either way the order is random, and tied gold answers follow that order.
- "before D, as compared to after D" compares the label's share of each period, not its count.
- "months" are calendar months of a given year.

New windows follow the statistics of OOLONG's own (measured on its validation windows up to 128K):
record order is random; labels and dates do not depend on the user; dates are uniform over
Feb 2022 - Jun 2025; about a fifth of the records belong to users who have only that one record, and
the rest to users with about eight records each; label shares vary from window to window but stay
fairly balanced; an instance is repeated only once the pool of its label is used up.

    python -m pecan_lite.synth verify --max-len 32k
    python -m pecan_lite.synth show --dataset trec_coarse --length 4k --seed 0
    python -m pecan_lite.synth make --lengths 4k,8k,16k,32k --windows 20 --questions 10 --out runs/synth
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Sequence

from .oolong import Item, gold_answers, load_split, parse_length, short_type

DATASETS = ("trec_coarse", "spam")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
_ABBR = tuple(m[:3] for m in MONTHS)
FIRST_DAY, LAST_DAY = date(2022, 2, 15), date(2025, 6, 21)  # the span of dates in OOLONG's windows

# Official gold answers that the window's own records cannot produce. Both windows are the spam 4K
# pair; no other reading of "date" (month and day, month and year) gives both numbers either.
KNOWN_GOLD_ERRORS = {
    "112010021": "spam 4K window: 59 of its dates occur exactly once among its 61 records; gold says 49",
    "112010044": "spam 4K window: 55 of its dates occur exactly once among its 61 records; gold says 47",
}


def format_date(d: date) -> str:
    """date(2025, 6, 4) -> 'Jun 04, 2025', as the records write dates."""
    return f"{_ABBR[d.month - 1]} {d.day:02d}, {d.year}"


def parse_date(text: str) -> date:
    m = re.fullmatch(r"([A-Z][a-z]{2}) (\d{2}), (\d{4})", text.strip())
    if not m or m.group(1) not in _ABBR:
        raise ValueError(f"not a date like 'Jun 04, 2025': {text!r}")
    return date(int(m.group(3)), _ABBR.index(m.group(1)) + 1, int(m.group(2)))


# ---------------------------------------------------------------- windows


@dataclass(frozen=True)
class Record:
    date: date
    user: str  # as written, e.g. '76063'
    instance: str  # as written, trailing spaces included
    label: str

    def line(self) -> str:
        return f"Date: {format_date(self.date)} || User: {self.user} || Instance: {self.instance}"


@dataclass
class Window:
    dataset: str
    labels: tuple[str, ...]  # every label of the dataset
    head: str  # text before the first record line, ending with a line break
    tail: str  # text after the last record line, starting with a line break
    records: list[Record]
    context_len: int = 0  # nominal length in tokens
    window_id: str = ""

    def text(self) -> str:
        """The context as the model sees it, without labels."""
        return self.head + "\n".join(r.line() for r in self.records) + self.tail


_LABELLED = re.compile(r"Date: ([A-Z][a-z]{2} \d{2}, \d{4}) \|\| User: (\d+) \|\| Instance: (.*) \|\| Label: (.+)")


def parse_window(labelled: str, plain: str, *, dataset: str, labels: Sequence[str] = (), context_len: int = 0,
                 window_id: str = "") -> Window:
    """Read a window from its labelled and plain copies, checking that the two agree line by line."""
    lab_lines, lines = labelled.split("\n"), plain.split("\n")
    if len(lab_lines) != len(lines):
        raise ValueError(f"{window_id}: the labelled and plain copies have different line counts")
    rows = [i for i, line in enumerate(lines) if line.startswith("Date: ")]
    if not rows:
        raise ValueError(f"{window_id}: no record lines")
    first, last = rows[0], rows[-1]
    if len(rows) != last - first + 1:
        raise ValueError(f"{window_id}: the record lines are not contiguous")
    records = []
    for i in rows:
        m = _LABELLED.fullmatch(lab_lines[i])
        if not m:
            raise ValueError(f"{window_id}: line {i + 1} is not a labelled record: {lab_lines[i][:80]!r}")
        record = Record(parse_date(m.group(1)), m.group(2), m.group(3), m.group(4).strip())
        if record.line() != lines[i]:
            raise ValueError(f"{window_id}: line {i + 1} differs between the labelled and plain copies")
        records.append(record)
    head = "".join(line + "\n" for line in lines[:first])
    tail = "".join("\n" + line for line in lines[last + 1 :])
    found = tuple(sorted({r.label for r in records}))
    return Window(dataset, tuple(labels) or found, head, tail, records, context_len, window_id)


def load_oolong(split: str = "validation", *, max_len: int = 32768,
                datasets: Iterable[str] = DATASETS) -> tuple[dict[str, Window], list[Item]]:
    """OOLONG's windows (keyed by '<dataset>/<context_len>/<window>') and questions, up to max_len
    tokens. Each window is checked: rebuilding it from its records gives back the original text, and
    the header's record count matches."""
    wanted = set(datasets)
    ds = load_split(split)
    meta = ds.select_columns(["id", "dataset", "context_len", "context_window_id", "task_group", "task",
                              "answer_type", "question", "answer"])
    first_row: dict[str, int] = {}
    items: list[Item] = []
    labels: dict[str, set[str]] = defaultdict(set)
    for i, row in enumerate(meta):
        if row["dataset"] not in wanted or row["context_len"] > max_len:
            continue
        key = f"{row['dataset']}/{row['context_len']}/{row['context_window_id']}"
        first_row.setdefault(key, i)
        items.append(Item(
            id=str(row["id"]), dataset=row["dataset"], context_len=int(row["context_len"]), window_id=key,
            task_group=row["task_group"], task=row["task"], answer_type=row["answer_type"],
            question=row["question"], answer=row["answer"],
        ))
        if row["question"].startswith("In the above data, which of the labels"):
            labels[row["dataset"]].update(_listed_labels(row["question"]))
    windows: dict[str, Window] = {}
    for key, i in sorted(first_row.items()):
        row = ds[i]
        dataset, length, _ = key.split("/")
        w = parse_window(row["context_window_text_with_labels"], row["context_window_text"], dataset=dataset,
                         context_len=int(length), window_id=key)
        if w.text() != row["context_window_text"]:
            raise ValueError(f"{key}: rebuilding the window from its records does not give back the original")
        stated = re.search(r"contain (\d+) ", w.head)
        if not stated or int(stated.group(1)) != len(w.records):
            raise ValueError(f"{key}: the header does not state the number of records")
        labels[dataset].update(r.label for r in w.records)
        windows[key] = w
    for w in windows.values():
        w.labels = tuple(sorted(labels[w.dataset]))
    return windows, items


# ---------------------------------------------------------------- questions


@dataclass(frozen=True)
class Question:
    """A question in structured form. `render` writes it in OOLONG's words, `answers` computes it.

    kind and args:
      label_rank (rank,)            rank: 'most', 'least' or 'second most'; `labels` = the labels listed
      label_count (label,)          label_compare (a, b)           before_after (label, date)
      date_rank (rank,)             dates_n_times (n,)             user_rank (rank,)  rank: 'most', 'second most'
      user_label_most (label,)      user_pair (label, user, user)  months_top (label,)
      months_more (a, b)            first_month_more (a, b)        pairs_users (a, b)  (not an OOLONG type)
    subset: () or ('user', id) or ('month', 1-12) or ('range', first date, last date); only the label_* kinds
    take one.
    """

    kind: str
    subset: tuple = ()
    labels: tuple[str, ...] = ()
    args: tuple = ()


_RANK_TASK = {"most": "MOST_FREQ", "least": "LEAST_FREQ", "second most": "SECOND_MOST_FREQ"}
_SUBSET_GROUP = {"user": "user", "month": "timeline", "range": "timeline"}


def describe(q: Question) -> tuple[str, str, str]:
    """(task_group, task, answer_type) as OOLONG names them."""
    group = _SUBSET_GROUP[q.subset[0]] if q.subset else "counting"
    rank = _RANK_TASK.get(q.args[0], "") if q.args and isinstance(q.args[0], str) else ""
    table = {
        "label_rank": (group, rank, "LABEL"),
        "label_count": (group, "NUMERIC_ONE_CLASS", "NUMERIC"),
        "label_compare": (group, "RELATIVE_FREQ", "COMPARISON"),
        "before_after": ("timeline", "RELATIVE_FREQ", "COMPARISON"),
        "date_rank": ("timeline", rank, "DATE"),
        "dates_n_times": ("timeline", "REPRESENTED_N_TIMES", "NUMERIC"),
        "user_rank": ("user", rank, "USER"),
        "user_label_most": ("user", "MOST_FREQ", "USER"),
        "user_pair": ("user", "RELATIVE_FREQ", "USER"),
        "months_top": ("timeline", "MOST_FREQ", "NUMERIC"),
        "months_more": ("timeline", "RELATIVE_FREQ", "NUMERIC"),
        "first_month_more": ("timeline", "RELATIVE_FREQ", "MONTH_YEAR"),
        "pairs_users": ("pairs", "PAIRS", "NUMERIC"),
    }
    group, task, kind = table[q.kind]
    prefix = "SYNTH" if q.kind == "pairs_users" else "TASK_TYPE"
    return group, f"{prefix}.{task}", f"ANSWER_TYPE.{kind}"


def _prefix(subset: tuple) -> str:
    if not subset:
        return "In the above data, "
    start = "For the following question, only consider the subset of instances that "
    if subset[0] == "user":
        return start + f"are associated with user IDs {subset[1]}. Among instances associated with these users, "
    if subset[0] == "month":
        name = MONTHS[subset[1] - 1]
        return start + f"occur in {name} of any year. Among instances occuring in {name}, "
    if subset[0] == "range":
        return (start + f"occur between {format_date(subset[1])} and {format_date(subset[2])}, inclusive. "
                "Among instances occuring in this date range, ")
    raise ValueError(f"unknown subset {subset!r}")


_USER_FORM = "Give your final answer in the form 'User: [X]', where [X] is the user ID."
_DATE_FORM = "Give your final answer in the form 'Date: [X]', where [X] is the date in the format MM/DD/YYYY."
_OFTEN = {"most": "most often", "second most": "the second most often"}


def render(q: Question) -> str:
    """The question in OOLONG's exact wording (typos included)."""
    k, a = q.kind, q.args
    if q.subset and not k.startswith("label_"):
        raise ValueError(f"{k} questions take no subset")
    if k == "label_rank":
        return (_prefix(q.subset) + f"which of the labels is the {a[0]} common? Give your final answer in the form "
                f"'Label: answer' where answer is one of the labels: {', '.join(q.labels)}.")
    if k == "label_count":
        return (_prefix(q.subset) + f"how many data points should be classified as label '{a[0]}'? "
                "Give your final answer in the form 'Answer: number'.")
    if k == "label_compare":
        return (_prefix(q.subset) + f"is label '{a[0]}' more common, less common, or the same frequency as label "
                f"'{a[1]}'? Give your final answer in the form 'Answer: {a[0]} is [X] {a[1]}', where [X] is "
                "'more common than', 'less common than', or 'same frequency as'.")
    if k == "before_after":
        d = a[1].isoformat()
        return (f"In the above data, was label '{a[0]}' more common, less common, or the same frequency before {d}, "
                f"as compared to after {d}? Give your final answer in the form 'Answer: {a[0]} is [X] before {d}', "
                "where [X] is 'more common', 'less common', or 'the same frequency'.")
    if k == "date_rank":
        return f"In the above data, which date is represented {_OFTEN[a[0]]}? " + _DATE_FORM
    if k == "dates_n_times":
        return (f"In the above data, how many dates are represented exactly {a[0]} times? Give your final answer in "
                f"the form 'Answer: [X]', where [X] is the number of dates represented exactly {a[0]} times.")
    if k == "user_rank":
        return f"In the above data, which user is represented {_OFTEN[a[0]]}? " + _USER_FORM
    if k == "user_label_most":
        return f"In the above data, which user has the most instances with the label {a[0]}? " + _USER_FORM
    if k == "user_pair":
        return (f"In the above data, which user has more instances with the label {a[0]}: User {a[1]} or "
                f"User {a[2]}? " + _USER_FORM)
    if k == "months_top":
        return (f"For how many months is the label '{a[0]}' the single most frequently occuring label? Disregard "
                "months where there is a tie for the most common label.  Give your final answer in the form "
                f"'Answer: [X]', where [X] is the number of months where '{a[0]}' is the most common label.")
    if k == "months_more":
        return (f"For how many months does the label '{a[0]}' occur more frequently than the label '{a[1]}'? "
                "Disregard months where there is a tie.  Give your final answer in the form 'Answer: [X]', where "
                f"[X] is the number of months where '{a[0]}' occurs more often than '{a[1]}.'")
    if k == "first_month_more":
        return (f"In which month did the label '{a[0]} first occur more often than the label '{a[1]}'? Give your "
                "final answer in the form 'Answer: [month] [year]', where [month] is the name of the month and "
                f"[year] is the four-digit year where '{a[0]}' first occured more often than '{a[1]}.'")
    if k == "pairs_users":
        return (f"In the above data, how many users have at least one instance with the label '{a[0]}' and at least "
                f"one instance with the label '{a[1]}'? Give your final answer in the form 'Answer: number'.")
    raise ValueError(f"unknown kind {k!r}")


_D = r"[A-Z][a-z]{2} \d{2}, \d{4}"
_SUBSET = re.compile(
    r"For the following question, only consider the subset of instances that (?:"
    r"are associated with user IDs (?P<user>\d+)\. Among instances associated with these users"
    r"|occur in (?P<month>[A-Z][a-z]+) of any year\. Among instances occuring in (?P=month)"
    rf"|occur between (?P<d1>{_D}) and (?P<d2>{_D}), inclusive\. Among instances occuring in this date range"
    r"), (?P<body>.*)",
    re.S,
)
_LABEL_BODIES = [
    ("label_rank", re.compile(r"which of the labels is the (most|least|second most) common\?")),
    ("label_count", re.compile(r"how many data points should be classified as label '(.*?)'\?")),
    ("label_compare", re.compile(r"is label '(.*?)' more common, less common, or the same frequency as label '(.*?)'\?")),
]
_OTHER_BODIES = [
    ("before_after", re.compile(r"In the above data, was label '(.*?)' more common, less common, or the same "
                                r"frequency before (\d{4}-\d{2}-\d{2}), as compared to after \2\?")),
    ("date_rank", re.compile(r"In the above data, which date is represented (most|the second most) often\?")),
    ("dates_n_times", re.compile(r"In the above data, how many dates are represented exactly (\d+) times\?")),
    ("user_rank", re.compile(r"In the above data, which user is represented (most|the second most) often\?")),
    ("user_label_most", re.compile(r"In the above data, which user has the most instances with the label (.*?)\? Give")),
    ("user_pair", re.compile(r"In the above data, which user has more instances with the label (.*?): User (\d+) or "
                             r"User (\d+)\?")),
    ("pairs_users", re.compile(r"In the above data, how many users have at least one instance with the label '(.*?)' "
                               r"and at least one instance with the label '(.*?)'\?")),
    ("months_top", re.compile(r"For how many months is the label '(.*?)' the single most frequently occuring label\?")),
    ("months_more", re.compile(r"For how many months does the label '(.*?)' occur more frequently than the label "
                               r"'(.*?)'\?")),
    ("first_month_more", re.compile(r"In which month did the label '(.*?) first occur more often than the label "
                                    r"'(.*?)'\?")),
]


def _listed_labels(question: str) -> list[str]:
    m = re.search(r"one of the labels: (.*)\.$", question, re.S)
    return [x.strip() for x in m.group(1).split(", ")] if m else []


def parse_question(text: str) -> Question:
    """The structured form of a question written in OOLONG's words. Raises ValueError otherwise."""
    subset: tuple = ()
    body = None
    m = _SUBSET.fullmatch(text)
    if m:
        body = m.group("body")
        if m.group("user"):
            subset = ("user", m.group("user"))
        elif m.group("month"):
            subset = ("month", MONTHS.index(m.group("month")) + 1)
        else:
            subset = ("range", parse_date(m.group("d1")), parse_date(m.group("d2")))
    elif text.startswith("In the above data, "):
        body = text[len("In the above data, "):]
    if body is not None:
        for kind, pattern in _LABEL_BODIES:
            hit = pattern.match(body)
            if hit:
                if kind == "label_rank":
                    return Question(kind, subset, tuple(_listed_labels(body)), (hit.group(1),))
                return Question(kind, subset, (), hit.groups())
    if not subset:
        for kind, pattern in _OTHER_BODIES:
            hit = pattern.match(text)
            if not hit:
                continue
            g = hit.groups()
            if kind == "before_after":
                return Question(kind, (), (), (g[0], date.fromisoformat(g[1])))
            if kind in ("date_rank", "user_rank"):
                return Question(kind, (), (), ("most" if g[0] == "most" else "second most",))
            if kind == "dates_n_times":
                return Question(kind, (), (), (int(g[0]),))
            return Question(kind, (), (), g)
    raise ValueError(f"not an OOLONG question this module knows: {text[:100]!r}")


def _subset(records: list[Record], subset: tuple) -> list[Record]:
    if not subset:
        return records
    if subset[0] == "user":
        return [r for r in records if r.user == subset[1]]
    if subset[0] == "month":
        return [r for r in records if r.date.month == subset[1]]
    return [r for r in records if subset[1] <= r.date <= subset[2]]


def _top(counts: dict, second: bool = False) -> list:
    """Keys with the highest (or second-highest) count, in the dict's order."""
    values = sorted(set(counts.values()), reverse=True)
    rank = 1 if second else 0
    return [k for k, v in counts.items() if v == values[rank]] if len(values) > rank else []


def _compare(a: Any, b: Any, than: bool = True) -> str:
    if a == b:
        return "same frequency as" if than else "the same frequency"
    word = "more common" if a > b else "less common"
    return f"{word} than" if than else word


def answers(q: Question, w: Window) -> list:
    """Every correct answer, in OOLONG's order (several when tied; none for a first month that never comes)."""
    recs, k, a = w.records, q.kind, q.args
    if k.startswith("label_"):
        counts = Counter(r.label for r in _subset(recs, q.subset))
        if k == "label_count":
            return [counts.get(a[0], 0)]
        if k == "label_compare":
            return [_compare(counts.get(a[0], 0), counts.get(a[1], 0))]
        listed = {label: counts.get(label, 0) for label in q.labels}
        if a[0] == "least":
            low = min(listed.values(), default=0)
            return [label for label, n in listed.items() if n == low]
        return _top(listed, second=a[0] == "second most")
    if k == "before_after":
        def share(rs: list[Record]) -> Fraction:
            return Fraction(sum(r.label == a[0] for r in rs), len(rs)) if rs else Fraction(0)

        return [_compare(share([r for r in recs if r.date < a[1]]), share([r for r in recs if r.date > a[1]]), than=False)]
    if k == "date_rank":
        return _top(dict(Counter(r.date for r in recs)), second=a[0] != "most")
    if k == "dates_n_times":
        return [sum(1 for n in Counter(r.date for r in recs).values() if n == a[0])]
    if k == "user_rank":
        return [int(u) for u in _top(dict(Counter(r.user for r in recs)), second=a[0] != "most")]
    if k == "user_label_most":
        return [int(u) for u in _top(dict(Counter(r.user for r in recs if r.label == a[0])))]
    if k == "user_pair":
        n1 = sum(r.user == a[1] and r.label == a[0] for r in recs)
        n2 = sum(r.user == a[2] and r.label == a[0] for r in recs)
        return [int(a[1])] if n1 > n2 else [int(a[2])] if n2 > n1 else [int(a[1]), int(a[2])]
    if k == "pairs_users":
        seen: dict[str, set[str]] = defaultdict(set)
        for r in recs:
            seen[r.user].add(r.label)
        return [sum(1 for labels in seen.values() if a[0] in labels and a[1] in labels)]
    by_month: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for r in recs:
        by_month[(r.date.year, r.date.month)][r.label] += 1
    if k == "months_top":
        return [sum(1 for c in by_month.values() if _top(dict(c)) == [a[0]])]
    if k == "months_more":
        return [sum(1 for c in by_month.values() if c[a[0]] > c[a[1]])]
    if k == "first_month_more":
        for year, month in sorted(by_month):
            c = by_month[(year, month)]
            if c[a[0]] > c[a[1]]:
                return [f"{MONTHS[month - 1]} {year}"]
        return []
    raise ValueError(f"unknown kind {k!r}")


def gold_text(values: list, answer_type: str) -> str:
    """Gold answers written as OOLONG stores them, e.g. "['spam']", "[4]" or "[datetime.date(2023, 5, 1)]"."""
    if short_type(answer_type) == "DATE":
        return "[" + ", ".join(f"datetime.date({d.year}, {d.month}, {d.day})" for d in values) + "]"
    return repr(list(values))


def format_answer(question: str, value: Any) -> str:
    """The answer written in the form the question asks for, e.g. 'Answer: ham is less common than spam'
    or 'Date: 05/12/2022'."""
    text = value.strftime("%m/%d/%Y") if isinstance(value, date) else str(value)
    m = re.search(r"in the form '([^']*)'", question)
    if not m:
        return f"Answer: {text}"
    form = m.group(1)
    for slot in ("[month] [year]", "[X]", "number", "answer"):
        if slot in form:
            return form.replace(slot, text, 1)
    return f"Answer: {text}"


# ---------------------------------------------------------------- checking against OOLONG


@dataclass
class Report:
    checked: int = 0
    by_type: Counter = field(default_factory=Counter)  # (task_group/task/answer_type, outcome) -> questions
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    known_errors: list[dict[str, Any]] = field(default_factory=list)
    unparsed: list[str] = field(default_factory=list)  # ids
    wording: list[str] = field(default_factory=list)  # ids whose question `render` does not reproduce

    @property
    def ok(self) -> bool:
        return not (self.mismatches or self.unparsed or self.wording)


def verify(windows: dict[str, Window], items: Iterable[Item]) -> Report:
    """Answer OOLONG's own questions from the parsed records and compare with the official gold."""
    report = Report()
    for item in items:
        report.checked += 1
        kind = f"{item.task_group}/{short_type(item.task)}/{short_type(item.answer_type)}"
        try:
            q = parse_question(item.question)
        except ValueError:
            report.unparsed.append(item.id)
            report.by_type[(kind, "unparsed")] += 1
            continue
        if render(q) != item.question:
            report.wording.append(item.id)
        got = [str(v) for v in answers(q, windows[item.window_id])]
        want = [str(v) for v in gold_answers(item.answer)]
        if got == want:
            report.by_type[(kind, "ok")] += 1
            continue
        case = {"id": item.id, "window": item.window_id, "question": item.question, "gold": want, "computed": got}
        if item.id in KNOWN_GOLD_ERRORS:
            report.known_errors.append(case | {"note": KNOWN_GOLD_ERRORS[item.id]})
            report.by_type[(kind, "known data error")] += 1
        else:
            report.mismatches.append(case)
            report.by_type[(kind, "MISMATCH")] += 1
    return report


# ---------------------------------------------------------------- new windows and questions


_N, _L = "\x00N\x00", "\x00L\x00"  # markers for the record count and the label list in header templates


@dataclass
class Pool:
    """What new windows of one dataset are built from."""

    dataset: str
    labels: tuple[str, ...]
    instances: dict[str, list[str]]  # label -> distinct instance texts
    head: str  # header and footer templates with _N and _L markers
    tail: str
    sizes: dict[int, int]  # context_len -> records in OOLONG's windows of that length


def _template(w: Window) -> tuple[str, str]:
    n = str(len(w.records))

    def generalise(text: str) -> str:
        text = text.replace(f"contain {n} ", f"contain {_N} ").replace(f"all {n} examples", f"all {_N} examples")
        quoted = re.search(r"'[^']+'(?:, '[^']+')+", text)
        if quoted and {x.strip("'") for x in quoted.group(0).split(", ")} == set(w.labels):
            text = text[: quoted.start()] + _L + text[quoted.end():]
        return text

    head, tail = generalise(w.head), generalise(w.tail)
    if head.count(_N) != 2 or tail.count(_N) != 2:
        raise ValueError(f"{w.window_id}: unexpected header wording")
    return head, tail


def make_pools(windows: Iterable[Window]) -> dict[str, Pool]:
    by_dataset: dict[str, list[Window]] = defaultdict(list)
    for w in sorted(windows, key=lambda w: (w.dataset, w.context_len, w.window_id)):
        by_dataset[w.dataset].append(w)
    pools = {}
    for dataset, ws in by_dataset.items():
        instances: dict[str, list[str]] = defaultdict(list)
        seen: set[tuple[str, str]] = set()
        sizes: dict[int, list[int]] = defaultdict(list)
        for w in ws:
            sizes[w.context_len].append(len(w.records))
            for r in w.records:
                if (r.instance, r.label) not in seen:
                    seen.add((r.instance, r.label))
                    instances[r.label].append(r.instance)
        head, tail = _template(ws[0])
        pools[dataset] = Pool(dataset, ws[0].labels, dict(instances), head, tail,
                              {length: round(sum(n) / len(n)) for length, n in sorted(sizes.items())})
    return pools


def records_for(pool: Pool, tokens: int) -> int:
    """How many records a window of this many tokens holds: OOLONG's own count at its lengths,
    interpolated in between and proportional beyond."""
    points = sorted(pool.sizes.items())
    if tokens <= points[0][0]:
        return max(2, round(points[0][1] * tokens / points[0][0]))
    for (t0, n0), (t1, n1) in zip(points, points[1:]):
        if tokens <= t1:
            return round(n0 + (n1 - n0) * (tokens - t0) / (t1 - t0))
    t, n = points[-1]
    return round(n * tokens / t)


def _poisson(rng: random.Random, mean: float) -> int:
    limit, k, p = math.exp(-mean), 0, rng.random()
    while p > limit:
        k += 1
        p *= rng.random()
    return k


def _users(n: int, rng: random.Random) -> list[str]:
    """User IDs for n records, as OOLONG spreads them: 17-25% of the records belong to users with that
    single record, the rest to users with Poisson(6.5-9.5) records each (at least 2)."""
    singles = round(n * rng.uniform(0.17, 0.25))
    mean = rng.uniform(6.5, 9.5)
    sizes: list[int] = []
    while sum(sizes) < n - singles:
        sizes.append(max(2, _poisson(rng, mean)))
    if sizes:
        sizes[-1] -= sum(sizes) - (n - singles)  # still at least 1
    ids = [str(u) for u in rng.sample(range(10000, 100000), len(sizes) + singles)]
    owners = [user for user, k in zip(ids, sizes + [1] * singles) for _ in range(k)]
    rng.shuffle(owners)
    return owners


def _draw(available: list[str], k: int, rng: random.Random) -> list[str]:
    """k instances, none repeated before every instance has been used."""
    out: list[str] = []
    while len(out) < k:
        batch = available[:]
        rng.shuffle(batch)
        out += batch[: k - len(out)]
    return out


def build_window(pool: Pool, tokens: int, rng: random.Random, window_id: str = "") -> Window:
    """A new window with the statistics of OOLONG's (see the module docstring). Label shares come from
    a symmetric Dirichlet whose concentration is drawn from 4-20, which covers OOLONG's range."""
    n = records_for(pool, tokens)
    labels = list(pool.labels)
    alpha = math.exp(rng.uniform(math.log(4), math.log(20)))
    shares = [rng.gammavariate(alpha, 1.0) for _ in labels]
    need = Counter(rng.choices(labels, weights=shares, k=n))
    span = (LAST_DAY - FIRST_DAY).days
    records = []
    for label in labels:
        if not need[label]:
            continue
        available = pool.instances.get(label) or []
        if not available:
            raise ValueError(f"no {label!r} instances in the {pool.dataset} pool")
        for text in _draw(available, need[label], rng):
            records.append(Record(FIRST_DAY + timedelta(days=rng.randrange(span + 1)), "", text, label))
    rng.shuffle(records)
    records = [Record(r.date, user, r.instance, r.label) for r, user in zip(records, _users(n, rng))]
    shown = labels[:]
    rng.shuffle(shown)

    def fill(template: str) -> str:
        return template.replace(_N, str(n)).replace(_L, ", ".join(f"'{label}'" for label in shown))

    return Window(pool.dataset, pool.labels, fill(pool.head), fill(pool.tail), records, tokens, window_id)


# kind, subset (None, 'user', 'month' or 'range'), weight
MIX: list[tuple[str, str | None, int]] = [
    ("label_rank", None, 6), ("label_count", None, 8), ("label_compare", None, 9),
    ("label_rank", "user", 3), ("label_count", "user", 3), ("label_compare", "user", 3),
    ("label_rank", "month", 2), ("label_count", "month", 2), ("label_compare", "month", 2),
    ("label_rank", "range", 2), ("label_count", "range", 2), ("label_compare", "range", 2),
    ("before_after", None, 3), ("date_rank", None, 1), ("dates_n_times", None, 2),
    ("user_rank", None, 4), ("user_label_most", None, 3), ("user_pair", None, 3),
    ("months_top", None, 1), ("months_more", None, 1), ("first_month_more", None, 1),
    ("pairs_users", None, 5),
]


def _draft(kind: str, subset_kind: str | None, w: Window, rng: random.Random) -> Question | None:
    """A random question of this kind about the window, or None when the window cannot support one."""
    recs = w.records
    subset: tuple = ()
    if subset_kind == "user":
        users = sorted(u for u, n in Counter(r.user for r in recs).items() if n >= 2)
        if not users:
            return None
        subset = ("user", rng.choice(users))
    elif subset_kind == "month":
        months = sorted(m for m, n in Counter(r.date.month for r in recs).items() if n >= 2)
        if not months:
            return None
        subset = ("month", rng.choice(months))
    elif subset_kind == "range":
        days = sorted({r.date for r in recs})
        if len(days) < 2:
            return None
        if rng.random() < 0.3:  # a calendar year
            year = rng.choice(sorted({d.year for d in days}))
            subset = ("range", date(year, 1, 1), date(year, 12, 31))
        else:  # between two dates that occur, as OOLONG picks them
            first, last = sorted(rng.sample(days, 2))
            subset = ("range", first, last)
    present = sorted({r.label for r in _subset(recs, subset)})
    if kind.startswith("label_"):
        choices = list(w.labels) if not subset else present  # as OOLONG lists them
        if kind == "label_count":
            return Question(kind, subset, (), (rng.choice(choices),)) if choices else None
        if len(choices) < 2:
            return None
        if kind == "label_compare":
            return Question(kind, subset, (), tuple(rng.sample(choices, 2)))
        rng.shuffle(choices)
        ranks = ["most", "least", "second most"] if len(choices) >= 3 else ["most", "least"]
        return Question(kind, subset, tuple(choices), (rng.choice(ranks),))
    if kind in ("date_rank", "user_rank"):
        return Question(kind, (), (), (rng.choice(["most", "second most"]),))
    if kind == "dates_n_times":
        return Question(kind, (), (), (rng.choice(sorted(set(Counter(r.date for r in recs).values()))),))
    if not present:
        return None
    if kind in ("user_label_most", "months_top"):
        return Question(kind, (), (), (rng.choice(present),))
    if kind == "before_after":
        days = sorted({r.date for r in recs})
        taken = set(days)
        cuts = [days[0] + timedelta(i) for i in range(1, (days[-1] - days[0]).days)]
        cuts = [d for d in cuts if d not in taken]  # no record on the cut day, so < and <= agree
        rng.shuffle(cuts)
        for cut in cuts[:20]:
            before = sum(r.date < cut for r in recs)
            if before >= 2 and len(recs) - before >= 2:
                return Question(kind, (), (), (rng.choice(present), cut))
        return None
    if kind == "user_pair":
        label = rng.choice(present)
        with_label = sorted({r.user for r in recs if r.label == label})
        everyone = sorted({r.user for r in recs})
        if len(everyone) < 2:
            return None
        first = rng.choice(with_label)
        second = rng.choice([u for u in everyone if u != first])
        pair = (first, second) if rng.random() < 0.5 else (second, first)
        return Question(kind, (), (), (label, *pair))
    if len(present) < 2:
        return None
    return Question(kind, (), (), tuple(rng.sample(present, 2)))  # months_more, first_month_more, pairs_users


def _acceptable(q: Question, w: Window, values: list) -> bool:
    if len(values) != 1:  # one gold answer, since the official scorer only reads the first
        return False
    if q.args and q.args[0] == "second most":  # the top must be unique too, or "second" is ambiguous
        return len(answers(Question(q.kind, q.subset, q.labels, ("most",)), w)) == 1
    return True


def ask(w: Window, n: int, rng: random.Random, prefix: str = "") -> list[Item]:
    """Up to n distinct questions about the window, each with exactly one correct answer. Item ids are
    '<prefix>#<i>', the prefix defaulting to the window id."""
    prefix = prefix or w.window_id
    context = w.text()
    options = [(kind, subset) for kind, subset, _ in MIX]
    weights = [weight for *_, weight in MIX]
    items: list[Item] = []
    seen: set[str] = set()
    for _ in range(30 * n):
        if len(items) >= n:
            break
        q = _draft(*rng.choices(options, weights=weights)[0], w, rng)
        if q is None:
            continue
        text = render(q)
        values = answers(q, w)
        if text in seen or not _acceptable(q, w, values):
            continue
        seen.add(text)
        group, task, answer_type = describe(q)
        items.append(Item(
            id=f"{prefix}#{len(items)}", dataset=f"synth/{w.dataset}", context_len=w.context_len,
            window_id=w.window_id, task_group=group, task=task, answer_type=answer_type, question=text,
            answer=gold_text(values, answer_type), context=context,
        ))
    return items


def generate(lengths: Iterable[int], *, windows_per_length: int = 10, questions_per_window: int = 10, seed: int = 0,
             datasets: Iterable[str] = DATASETS, pool_max_len: int = 131072, existing_max_len: int = 0,
             loaded: tuple[dict[str, Window], list[Item]] | None = None) -> tuple[list[Window], list[Item]]:
    """New windows and their questions. Each window depends only on (seed, dataset, length, index) and
    the pool, so adding lengths or datasets leaves the other windows unchanged. With existing_max_len,
    OOLONG's own windows up to that length get new questions too."""
    datasets = tuple(datasets)
    windows, _ = loaded or load_oolong("validation", max_len=max(pool_max_len, existing_max_len), datasets=datasets)
    pools = make_pools(w for w in windows.values() if w.context_len <= pool_max_len)
    made: list[Window] = []
    items: list[Item] = []
    for dataset in datasets:
        for tokens in lengths:
            for k in range(windows_per_length):
                wid = f"syn{seed}/{dataset}/{tokens}/{k}"
                rng = random.Random(wid)
                w = build_window(pools[dataset], tokens, rng, wid)
                made.append(w)
                items += ask(w, questions_per_window, rng)
    for key, w in sorted(windows.items()):
        if w.dataset in datasets and w.context_len <= existing_max_len:
            made.append(w)
            items += ask(w, questions_per_window, random.Random(f"syn{seed}/{key}"), prefix=f"syn{seed}/{key}")
    return made, items


def save(out: Path, windows: list[Window], items: list[Item], manifest: dict[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "windows.jsonl").open("w", encoding="utf-8") as f:
        for w in windows:
            f.write(json.dumps({"window_id": w.window_id, "dataset": w.dataset, "context_len": w.context_len,
                                "records": len(w.records), "text": w.text()}, ensure_ascii=False) + "\n")
    with (out / "questions.jsonl").open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.meta(), ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


def load_saved(out: str | Path) -> list[Item]:
    """Items written by `make`, with their contexts."""
    out = Path(out)
    texts = {}
    with (out / "windows.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts[row["window_id"]] = row["text"]
    items = []
    with (out / "questions.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            items.append(Item(**row, context=texts[row["window_id"]]))
    return items


# ---------------------------------------------------------------- command line


def _print_report(report: Report) -> None:
    print(f"{report.checked} questions checked")
    width = max((len(kind) for kind, _ in report.by_type), default=10)
    for (kind, outcome), n in sorted(report.by_type.items()):
        print(f"  {kind:<{width}}  {outcome:<16} {n}")
    for case in report.known_errors:
        print(f"known data error {case['id']}: {case['note']}")
    for case in report.mismatches:
        print(f"MISMATCH {case['id']} ({case['window']}): gold {case['gold']}, computed {case['computed']}\n"
              f"  {case['question'][:200]}")
    if report.unparsed:
        print(f"unparsed: {', '.join(report.unparsed[:20])}")
    if report.wording:
        print(f"wording not reproduced: {', '.join(report.wording[:20])}")
    print("OK: every answer matches except known data errors" if report.ok else "FAILED")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m pecan_lite.synth", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("verify", help="answer OOLONG's validation questions from the records and compare with the gold")
    v.add_argument("--max-len", type=parse_length, default=32768, help="longest windows to check (default: 32k)")
    s = sub.add_parser("show", help="print one new window's opening lines and its questions")
    s.add_argument("--dataset", default="trec_coarse", choices=DATASETS)
    s.add_argument("--length", type=parse_length, default=4096)
    s.add_argument("--questions", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("make", help="write new windows and questions to a directory")
    m.add_argument("--lengths", required=True, help="e.g. 4k,8k,16k,32k")
    m.add_argument("--windows", type=int, default=10, help="windows per dataset and length (default: 10)")
    m.add_argument("--questions", type=int, default=10, help="questions per window (default: 10)")
    m.add_argument("--datasets", default=",".join(DATASETS))
    m.add_argument("--existing-max-len", type=parse_length, default=0,
                   help="also ask new questions about OOLONG's own windows up to this length")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", required=True)
    args = p.parse_args(argv)

    if args.command == "verify":
        windows, items = load_oolong("validation", max_len=args.max_len)
        report = verify(windows, items)
        _print_report(report)
        return 0 if report.ok else 1
    if args.command == "show":
        made, items = generate([args.length], windows_per_length=1, questions_per_window=args.questions,
                               seed=args.seed, datasets=[args.dataset])
        w = made[0]
        lines = w.text().split("\n")
        print("\n".join(lines[:8]) + f"\n... ({len(w.records)} records, {len(w.text())} characters)\n")
        for item in items:
            print(f"[{short_type(item.answer_type)}] {item.question}\n    gold: {item.answer}")
        return 0
    lengths = [parse_length(x) for x in args.lengths.split(",") if x.strip()]
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    start = time.monotonic()
    made, items = generate(lengths, windows_per_length=args.windows, questions_per_window=args.questions,
                           seed=args.seed, datasets=datasets, existing_max_len=args.existing_max_len)
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "windows": len(made),
                "questions": len(items), "answer_types": dict(Counter(short_type(i.answer_type) for i in items))}
    save(Path(args.out), made, items, manifest)
    print(f"{len(made)} windows, {len(items)} questions -> {args.out} ({time.monotonic() - start:.1f}s)")
    print("answer types: " + ", ".join(f"{k} {v}" for k, v in Counter(short_type(i.answer_type) for i in items).most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
